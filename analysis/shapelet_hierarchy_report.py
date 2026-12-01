"""Fixed held-out distance replay and per-tier coverage reports."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from analysis.segment_event_uda_report import read, write
from analysis.shapelet_prior import sampling
from analysis.shapelet_prior_catalog import WindowMatcher, mask_logits
from analysis.shapelet_prior_core import points_mask
from utils.combination_shapelet import HIERARCHY_ROUTES, panel_loader
from utils.segment_combinations import CombinationProbe
from utils.segment_structure import structure_forward
from utils.segment_training import sample_to_device
from utils.shapelet_hierarchy import _keep_mask, class_distances
from utils.source_segment_refinement import calendar_batch, dtw, project


TASKS = ('AT1_DK1', 'FR2_DK1')
ARMS = dict(zip('ABCD', HIERARCHY_ROUTES))


def fixed_cases(prior_root, accepted, panel, splits, config):
    allowed = {p['id']: p for group in accepted.values() for patterns in group.values() for p in patterns}
    people = set(panel['target_validation']) & set(splits[config.target]['val'])
    counts = Counter()
    chosen = defaultdict(list)
    with (Path(prior_root)/'selector_source'/'parcel_scores.csv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            pattern = allowed.get(row['pattern'])
            if (pattern is None or row['domain'] != 'target' or row['policy'] != 'budget_local'
                    or row['view'] not in ('full', 'uda30_fixed_cuts') or row['status'] != 'same_class_wins'
                    or float(row['overall_margin']) <= 0 or (pattern['parts'] == 2 and row['qualified'] != 'True')):
                continue
            parcel = int(row['parcel'])
            group = row['crop'], row['size'], row['view']
            if parcel not in people or counts[group] >= 8 or any(
                    old['size'] == row['size'] and old['view'] == row['view'] for old, _ in chosen[parcel]):
                continue
            counts[group] += 1
            chosen[parcel].append((row, pattern))
    return dict(chosen)


def fixed_distance(frozen, before, after, proto, reference, windows):
    """Keep the initial DTW path fixed for the projected training distance."""
    projected, complete = 0., 0.
    for (a, b), shape, original in zip(windows, proto, reference):
        _, path = dtw(frozen[a:b], shape, return_path=True)
        i, j = path.T
        projected += float(((before[a:b][i]-shape[j])**2).mean())
        complete += dtw(after[a:b], original)
    return projected / len(windows), complete / len(windows)


def _margins(model, features, dates, valid, index, masks, label):
    probe = CombinationProbe(model, features, dates, valid)
    scores = mask_logits(probe, index, masks, valid[index])
    return scores[:, label] - np.delete(scores, label, axis=1).max(1)


@torch.no_grad()
def class_panel(hierarchy, model, selector, splits):
    cfg = hierarchy.config
    ids = set(hierarchy.prior['target_validation']) & set(splits[cfg.target]['val'])
    loader = panel_loader(cfg, {cfg.target: {'val': ids}}, cfg.target, 'val', 16)
    rows = []
    for sample in loader:
        inputs = sample_to_device(sample, cfg.device)
        parcels = sample['parcel_index'].tolist()
        labels = sample['label'].to(cfg.device)
        cuts = hierarchy.anchors(inputs, hierarchy.spatial(inputs))
        views = [('full', inputs)]
        if inputs[2].size(1) > cfg.seq_length:
            views.append(('uda30_fixed_cuts', sampling(inputs, parcels, cfg.seed+1009,
                                                       cfg.seq_length, cfg.num_pixels)))
        for name, (pixels, mask, dates, extra) in views:
            valid = mask.bool().any(-1)
            seg = calendar_batch(dates, valid, cuts)
            _, _, info = structure_forward(hierarchy.reference, selector, pixels, mask, dates, extra,
                variant='inshape', domain='source', segments_override=seg, full_loss=False,
                deterministic=True, combination_uda=cfg.combination_uda)
            keep = _keep_mask(info)
            current = model.spatial_encoder(pixels, mask, extra)
            adjusted = model.adapt_features(current, dates, valid, domain='target')
            distances = {}
            for stage, features in (('before', current), ('after', adjusted)):
                latent = hierarchy.reference.temporal_encoder(features, dates,
                    return_attention_scores=True, valid_time=keep)[0]
                same, rival = class_distances(latent, hierarchy.centres, labels)
                distances[f'same_{stage}'] = same.tolist()
                distances[f'rival_{stage}'] = rival.tolist()
            for i, (parcel, y) in enumerate(zip(parcels, labels.tolist())):
                rows.append(dict(parcel=parcel, crop=cfg.classes[y], view=name,
                    class_usable=bool(hierarchy.supported[y]), **{k: v[i] for k, v in distances.items()}))
    write(Path(cfg.fold_dir)/'hierarchy_fixed_classes.csv', rows)


@torch.no_grad()
def heldout(hierarchy, model, selector, splits):
    cfg = hierarchy.config
    model.eval()
    selector.eval()
    class_panel(hierarchy, model, selector, splits)
    cases = fixed_cases(cfg.hierarchy_prior, hierarchy.positive, hierarchy.prior, splits, cfg)
    bank = hierarchy.bank
    out = Path(cfg.fold_dir)
    if not cases:
        write(out/'hierarchy_fixed_pairs.csv', [])
        print('HIERARCHY_FIXED|pairs=0', flush=True)
        return
    candidates = read(Path(cfg.hierarchy_prior)/'selector_source'/'prototype_catalog.json')['global_prototypes']
    medoids = {p['id']: p for p in candidates}
    target = panel_loader(cfg, {cfg.target: {'val': set(cases)}}, cfg.target, 'val', len(cases))
    query_rows = []
    needed = set()
    for sample in target:
        inputs = sample_to_device(sample, cfg.device)
        ids = sample['parcel_index'].tolist()
        reps = {int(row['replicate']) for parcel in ids for row, _ in cases[parcel]}
        for replica in sorted(reps):
            view = (sampling(inputs, ids, cfg.seed+1009*replica, cfg.seq_length, cfg.num_pixels)
                    if replica else inputs)
            pixels, mask, dates, extra = view
            valid = mask.bool().any(-1)
            frozen = hierarchy.spatial(view)
            current = model.spatial_encoder(pixels, mask, extra)
            adjusted = model.adapt_features(current, dates, valid, domain='target')
            for i, parcel in enumerate(ids):
                for row, pattern in cases[parcel]:
                    if int(row['replicate']) != replica:
                        continue
                    label = cfg.classes.index(row['crop'])
                    rival = cfg.classes.index(row['rival'])
                    ok = valid[i]
                    days = dates[i, ok].cpu().numpy()
                    times = [tuple(map(int, part.split(':'))) for part in row['windows'].split('|')]
                    windows = tuple((int(np.searchsorted(days, a)), int(np.searchsorted(days, b, side='right')))
                                    for a, b in times)
                    if any(b-a < 3 or days[a] != left or days[b-1] != right
                           for (a, b), (left, right) in zip(windows, times)):
                        raise ValueError(f'Fixed prior windows could not be replayed for parcel {parcel}')
                    reference = project(frozen[i, ok].cpu().numpy(), bank['projection'])
                    query = WindowMatcher(days + hierarchy.prior['shift'], reference, bank)
                    _, _, _, rival_keys = query.rivals([rival], windows, details=True)
                    if not rival_keys:
                        continue
                    p_ids = [p for p, _ in pattern['keys']]
                    r_ids = [p for p, _ in rival_keys]
                    needed.update(p_ids+r_ids)
                    chosen = [points_mask(windows, len(days))]
                    margin_before = _margins(model, current, dates, valid, i, chosen, label)[0]
                    margin_after = _margins(model, adjusted, dates, valid, i, chosen, label)[0]
                    query_rows.append((dict(parcel=parcel, crop=row['crop'], rival=row['rival'], size=row['size'],
                        view=row['view'], replica=replica, pattern=pattern['id'], windows=row['windows'],
                        margin_before=float(margin_before), margin_after=float(margin_after)),
                        p_ids, r_ids, windows, reference,
                        current[i, ok].cpu().numpy(), adjusted[i, ok].cpu().numpy()))
    raw = {}
    by_parcel = defaultdict(list)
    for ref in needed:
        by_parcel[medoids[ref]['medoid_parcel']].append(ref)
    if needed:
        safe = set(by_parcel) & set(hierarchy.prior['source_training']) & set(splits[cfg.source]['train'])
        if safe != set(by_parcel):
            raise ValueError('A fixed probe medoid falls outside the source fit panel')
        source = panel_loader(cfg, {cfg.source: {'train': safe}}, cfg.source, 'train', len(safe))
        for sample in source:
            inputs = sample_to_device(sample, cfg.device)
            values = hierarchy.spatial(inputs).cpu().numpy()
            for i, parcel in enumerate(sample['parcel_index'].tolist()):
                day = inputs[2][i].cpu().numpy()
                for ref in by_parcel[parcel]:
                    p = medoids[ref]
                    left, right = p['medoid_bounds']
                    size = len(p['shape'])
                    windows = [values[i, a:a+size] for a in np.flatnonzero(day == left)
                               if a+size <= len(day) and day[a+size-1] == right]
                    if windows:
                        raw[ref] = min(windows, key=lambda w: float(
                            ((project(w, bank['projection'])-np.asarray(p['shape']))**2).mean()))
    rows = []
    for row, p_ids, r_ids, windows, reference, before, after in query_rows:
        if not set(p_ids+r_ids) <= raw.keys():
            continue
        for arm, features in (('before', before), ('after', after)):
            projected = project(features, bank['projection'])
            for kind, refs in (('same', p_ids), ('rival', r_ids)):
                average, full = fixed_distance(reference, projected, features,
                    [np.asarray(medoids[ref]['shape']) for ref in refs], [raw[ref] for ref in refs], windows)
                row[f'{kind}_8d_{arm}'] = average
                row[f'{kind}_full_{arm}'] = full
        rows.append(row)
    write(out/'hierarchy_fixed_pairs.csv', rows)
    print(f'HIERARCHY_FIXED|pairs={len(rows)}|candidates={sum(map(len, cases.values()))}', flush=True)


def summarize(root):
    performance, by_class, coverage, fixed, class_fixed = [], [], [], [], []
    for task in TASKS:
        fingerprint = None
        anchors = None
        class_anchors = None
        for arm, route in ARMS.items():
            trial = root/task/arm
            cfg = read(trial/'resolved_config.json')
            fold = trial/'fold_0'
            checked = read(fold/'tested_checkpoint.json')
            if (cfg['combination_uda'] != route or checked['role'] != 'student'
                    or checked['completed_epochs'] != 20):
                raise ValueError(f'Unexpected checkpoint or route at {trial}')
            protocol = (checked['structure_initial_sha256'], cfg['classes'],
                        read(trial/'evaluation_split_indices.json'))
            if fingerprint is None:
                fingerprint = protocol
            if protocol != fingerprint:
                raise ValueError(f'The four arms need identical starting checkpoint and test split: {trial}')
            metrics = read(fold/f'test_{cfg["target"].replace("/", "_")}.json')
            keep = metrics['keep']['classification_report']
            full = metrics['full']['classification_report']
            scored = [crop for crop in cfg['classes'] if keep[crop]['support'] > 0]
            performance.append(dict(task=task, arm=arm, scored_classes=len(scored),
                keep_f1=float(np.mean([keep[crop]['f1-score'] for crop in scored])),
                full_f1=float(np.mean([full[crop]['f1-score'] for crop in scored])),
                logged_keep_f1=metrics['keep']['macro_f1'], logged_full_f1=metrics['full']['macro_f1'],
                keep_accuracy=metrics['keep']['accuracy']))
            for i, crop in enumerate(cfg['classes']):
                for j, other in enumerate(cfg['classes']):
                    by_class.append(dict(task=task, arm=arm, crop=crop, predicted=other,
                        target_support=keep[crop]['support'], keep_f1=keep[crop]['f1-score'],
                        full_f1=full[crop]['f1-score'], keep_count=metrics['keep']['confusion_matrix'][i][j],
                        full_count=metrics['full']['confusion_matrix'][i][j]))
            for line in (fold/'hierarchy_coverage.jsonl').read_text(encoding='utf-8').splitlines():
                record = json.loads(line)
                for crop, counts in record['classes'].items():
                    coverage.append(dict(task=task, arm=arm, epoch=record['epoch'], active=record['active'],
                                         crop=crop, **counts))
            with (fold/'hierarchy_fixed_pairs.csv').open(encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            keys = sorted(tuple(r[k] for k in ('parcel', 'pattern', 'view', 'replica', 'windows')) for r in rows)
            if anchors is None:
                anchors = keys
            if keys != anchors:
                raise ValueError(f'Fixed pairs differ between arms at {trial}')
            fixed.extend(dict(task=task, arm=arm, **r) for r in rows)
            with (fold/'hierarchy_fixed_classes.csv').open(encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            keys = sorted((r['parcel'], r['crop'], r['view']) for r in rows)
            if class_anchors is None:
                class_anchors = keys
            if keys != class_anchors:
                raise ValueError(f'Fixed class panel differs between arms at {trial}')
            class_fixed.extend(dict(task=task, arm=arm, **r) for r in rows)
    write(root/'summary.csv', performance)
    write(root/'by_class.csv', by_class)
    write(root/'tier_coverage.csv', coverage)
    write(root/'fixed_pairs.csv', fixed)
    write(root/'fixed_class_distances.csv', class_fixed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    summarize(parser.parse_args().root)
