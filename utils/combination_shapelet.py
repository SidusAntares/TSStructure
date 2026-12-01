"""Class-conditional combinations of shared source Shapelets."""
from collections import Counter, defaultdict
from itertools import combinations, product
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from utils.global_shapelets import cluster_global_shapelets
from utils.source_segment_refinement import SETTINGS, dtw, project, serializable


MATCH_SLACK = 21
GAP_SLACK = 28
ALIGN_WEIGHT = .10
RANK_WEIGHT = .10
HIERARCHY_ROUTES = ('shapelet_hierarchy_base', 'shapelet_hierarchy_class',
                    'shapelet_hierarchy_single', 'shapelet_hierarchy_multi')
WHOLE_ROUTES = ('shapelet_whole_control', 'shapelet_whole_align')
SHAPELET_ROUTES = ('shapelet_base', 'shapelet_align', 'shapelet_rank', 'shapelet_true',
                   'shapelet_true_align', *HIERARCHY_ROUTES, *WHOLE_ROUTES)
ALIGN_ROUTES = ('shapelet_align', 'shapelet_rank', 'shapelet_true_align')
TRUE_ROUTES = ('shapelet_true', 'shapelet_true_align')


class Match(NamedTuple):
    cost: float
    parts: tuple


def joined_windows(segments, kept):
    """Candidate unions of up to three consecutive retained PELT segments."""
    cuts = np.r_[0, np.flatnonzero(np.diff(segments)) + 1, len(segments)]
    windows = []
    for i, segment in enumerate(segments[cuts[:-1]]):
        for j in range(i, min(i + 3, len(cuts) - 1)):
            if not kept[segments[cuts[j]]]:
                break
            windows.append((int(cuts[i]), int(cuts[j + 1])))
    return windows


def find_match(dates, features, windows, bank, label, *, joint=True, retained=None, cache=None, counts=None):
    options = {}
    prototypes = bank['prototypes'].get(label, {})
    cache = {} if cache is None else cache
    for key, prototype in prototypes.items():
        left, right = np.asarray(prototype['bounds'])
        low, _, high = prototype['duration']
        candidates = []
        for start, stop in windows:
            a, b = dates[start], dates[stop - 1]
            if (stop-start < 3 or not left[0]-MATCH_SLACK <= a <= left[-1]+MATCH_SLACK
                    or not right[0]-MATCH_SLACK <= b <= right[-1]+MATCH_SLACK
                    or not low-MATCH_SLACK <= b-a <= high+MATCH_SLACK):
                continue
            if counts is not None:
                counts['calendar_windows'] += 1
            identity = (key[0], start, stop)
            if identity not in cache:
                cache[identity] = dtw(features[start:stop], prototype['shape'])
            distance = cache[identity]
            if distance <= SETTINGS['dtw_limit']:
                candidates.append((distance, start, stop, key))
        options[key] = sorted(candidates)[:4]
    best, best_order = None, None
    for keys, frequency, gaps in bank['patterns'].get(label, ()):
        for parts in product(*(options[key] for key in keys)):
            if joint and any(a[2] > b[1] or abs(dates[b[1]]-dates[a[1]]-gap) > GAP_SLACK
                             for a, b, gap in zip(parts, parts[1:], gaps)):
                continue
            used = len({i for _, start, stop, _ in parts for i in range(start, stop)})
            cost = float(np.mean([part[0] for part in parts]))
            if retained:
                cost += .20 * (1. - used/retained)
            order = (cost, -frequency, -len(parts), parts)
            if best_order is None or order < best_order:
                best, best_order = Match(cost, parts), order
    return best


def preference_loss(scores, margins, costs):
    """Order reliable alternatives with comparable classification margins."""
    margins, costs = margins.detach(), costs.detach()
    eligible = margins > 0
    prefer = (eligible[:, :, None] & eligible[:, None, :] & costs[:, :, None].isfinite()
              & ((margins[:, :, None] - margins[:, None, :]).abs() <= .25)
              & (costs[:, :, None] + .02 < costs[:, None, :]))
    n = int(prefer.sum())
    return F.softplus(-(scores[:, :, None]-scores[:, None, :])[prefer]).sum() / max(n, 1), n


def panel_loader(config, splits, domain, part, limit):
    from dataset import GroupByShapesBatchSampler, create_evaluation_loaders
    from torch.utils.data import DataLoader, Subset
    # Use the original evaluation transform on full observations.
    ids = splits[domain][part]
    panel_splits = {domain: dict(val=ids, test=ids)}
    loader, _ = create_evaluation_loaders(domain, panel_splits, config, sample_pixels_val=False)
    dataset = loader.dataset
    labels = np.asarray(dataset.get_labels())
    rng = np.random.default_rng(config.seed)
    indices = sorted(int(i) for y in np.unique(labels)
                     for i in rng.permutation(np.flatnonzero(labels == y))[:limit])
    subset = Subset(dataset, indices)
    return DataLoader(subset, num_workers=config.num_workers,
                      batch_sampler=GroupByShapesBatchSampler(subset, min(config.batch_size, 16)),
                      generator=torch.Generator().manual_seed(config.seed))


@torch.no_grad()
def fit_bank(model, selector, config, loader):
    from utils.segment_structure import structure_forward
    from utils.segment_training import sample_to_device
    panel = []
    for sample in loader:
        pixels, mask, dates, extra = sample_to_device(sample, config.device)
        _, _, info = structure_forward(model, selector, pixels, mask, dates, extra, variant='inshape',
            penalty=config.pelt_penalty, min_size=config.pelt_min_size, penalty_mode=config.pelt_penalty_mode,
            domain='source', full_loss=False)
        for i, (parcel, y) in enumerate(zip(sample['parcel_index'].tolist(), sample['label'].tolist())):
            valid = info['valid_time'][i]
            panel.append((parcel, y, dates[i, valid].cpu().numpy(), info['features'][i, valid].cpu().numpy(),
                          info['segments'][i, valid].cpu().numpy(), info['gate'][i, 0].cpu().numpy()))
    if not panel:
        raise ValueError('Empty source training panel for combination Shapelets')
    values = np.concatenate([row[3][::4] for row in panel])
    mean = values.mean(0)
    _, singular, basis = np.linalg.svd(values-mean, full_matrices=False)
    width = SETTINGS['projection_dim']
    bank = dict(mean=mean, basis=basis[:width],
                scale=np.maximum(singular[:width]/np.sqrt(len(values)), .01))
    records, eligible, parcel_segments = defaultdict(list), defaultdict(dict), defaultdict(list)
    for parcel, y, dates, features, segments, kept in panel:
        eligible[y][parcel] = dates
        projected = project(features, bank)
        for k in np.flatnonzero(kept):
            idx = np.flatnonzero(segments == k)
            if len(idx) < 3:
                continue
            start, stop = idx[0], idx[-1]
            records[y].append(dict(parcel=parcel, segment=int(k), shape=projected[idx],
                                   dates=dates[idx], features=features[idx],
                                   bounds=[float(dates[start]), float(dates[stop])]))
            parcel_segments[y, parcel].append((int(k), float(dates[start])))
    assignments = {}
    library, modes = cluster_global_shapelets(records, eligible, [], SETTINGS, config.seed,
                                               assignments=assignments)
    templates = defaultdict(lambda: defaultdict(dict))
    for (y, parcel), segments in parcel_segments.items():
        chosen = [(assignments[y, parcel, k], day) for k, day in segments if (y, parcel, k) in assignments]
        for count in range(1, min(3, len(chosen)) + 1):
            for group in combinations(chosen, count):
                keys, days = zip(*group)
                templates[y][keys].setdefault(parcel, np.diff(days))
    bank.update(global_prototypes=library, prototypes={}, patterns={})
    for y, candidates in modes.items():
        bank['prototypes'][y] = {(p['id'], p['mode']): p for p in candidates}
        patterns = [(keys, len(parcels)/len(eligible[y]),
                     tuple(map(float, np.median(list(parcels.values()), axis=0))))
                    for keys, parcels in templates[y].items() if len(parcels) >= SETTINGS['min_support_count']
                    and (len(keys) == 1 or len(parcels)/len(eligible[y]) >= SETTINGS['min_support'])]
        bank['patterns'][y] = sorted((p for p in patterns if len(p[0]) == 1), key=lambda p: p[0])
        bank['patterns'][y] += sorted((p for p in patterns if len(p[0]) > 1),
                                      key=lambda p: (-p[1], p[0]))[:12]
    return bank


def bank_summary(bank, *, curves=False):
    prototypes = [{key: val for key, val in p.items() if curves or key != 'features'}
                  for p in bank['global_prototypes']]
    return serializable(dict(global_prototypes=prototypes,
        patterns={y: [dict(parts=keys, frequency=frequency, gaps=gaps) for keys, frequency, gaps in patterns]
                  for y, patterns in bank['patterns'].items()}))


class ShapeletCombinationUDA:
    def __init__(self, config, splits):
        self.config = config
        self.loader = panel_loader(config, splits, config.source, 'train', 128)
        self.stats = defaultdict(Counter)

    def begin_epoch(self, epoch, model, selector):
        if epoch % 5:
            return
        self.bank = fit_bank(model, selector, self.config, self.loader)
        summary = bank_summary(self.bank)
        path = Path(self.config.fold_dir)/f'combination_shapelets_epoch{epoch:02}.json'
        path.write_text(json.dumps(summary), encoding='utf-8')
        print(f'COMBINATION_SHAPELET_BANK|epoch={epoch}|global={len(summary["global_prototypes"])}'
              f'|classes={len(summary["patterns"])}', flush=True)

    def end_epoch(self, epoch):
        path = Path(self.config.fold_dir)/'combination_alignment.jsonl'
        record = dict(epoch=epoch, classes=dict(self.stats))
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print('COMBINATION_ALIGNMENT|' + json.dumps(record), flush=True)
        self.stats.clear()

    def loss(self, student, teacher, info, inputs, labels, rivals, shift, rank):
        from utils.segment_combinations import CombinationProbe
        from utils.segment_necessity import _margin
        from utils.shapelet_adapter_uda import path_mse
        n = min(8, len(labels))
        pixels, mask, dates, extra = (x[:n] if x is not None else None for x in inputs)
        valid = info['valid_time'][:n]
        extra_info = info['combination']
        proposals = extra_info['proposals'][:n]
        enabled = extra_info['unique'][:n]
        segments = info['segments'][:n]
        selected = extra_info['chosen'][:n]
        membership = segments[:, None, None] == torch.arange(proposals.size(-1), device=dates.device)[None, None, :, None]
        point_masks = (membership & proposals[..., None]).any(2)
        with torch.no_grad():
            raw = teacher.spatial_encoder(pixels, mask, extra)
            features = teacher.adapt_features(raw, dates, valid, domain='target')
            if rank:
                probe_logits = CombinationProbe(teacher, features, dates, valid).logits(point_masks, enabled)
                margins = _margin(probe_logits.flatten(0, 1),
                                  labels[:n].repeat_interleave(proposals.size(1))).view_as(enabled)
            queries = project(features.cpu().numpy(), self.bank)
        costs = features.new_full(enabled.shape, torch.inf)
        accepted = []
        for i, (label, rival, chosen) in enumerate(zip(labels[:n].tolist(), rivals[:n].tolist(), selected.tolist())):
            day = (dates[i, valid[i]]+shift).cpu().numpy()
            shape = queries[i, valid[i].cpu().numpy()]
            ids = segments[i, valid[i]].cpu().numpy()
            stats = self.stats[label]
            stats['searched'] += 1
            cache = {}
            for j in enabled[i].nonzero(as_tuple=True)[0].tolist() if rank else (chosen,):
                windows = joined_windows(ids, proposals[i, j].cpu().numpy())
                retained = int(point_masks[i, j].sum())
                counts = Counter() if j == chosen else None
                positive = find_match(day, shape, windows, self.bank, label, retained=retained,
                                      cache=cache, counts=counts)
                negative = find_match(day, shape, windows, self.bank, rival, retained=retained, cache=cache)
                if j == chosen:
                    stats['temporal_candidates'] += bool(counts['calendar_windows'])
                    stats['matched'] += positive is not None
                if positive is None or (negative is not None and positive.cost + .02 >= negative.cost):
                    continue
                costs[i, j] = positive.cost
                if j == chosen:
                    stats['credible'] += 1
                    stats['multi'] += len(positive.parts) > 1
                    accepted.append((i, label, shape, positive))
        losses = []
        if accepted:
            # Only the target feature transform receives the local alignment gradient.
            adapted = student.adapt_features(info['raw_features'][:n].detach(), dates, valid, domain='target')
            transform = adapted.new_tensor(self.bank['basis']) / adapted.new_tensor(self.bank['scale'])[:, None]
            projected = (adapted - adapted.new_tensor(self.bank['mean'])) @ transform.T
            for i, label, shape, match in accepted:
                parts = []
                for _, start, stop, key in match.parts:
                    reference = self.bank['prototypes'][label][key]['shape']
                    _, path = dtw(shape[start:stop], reference, return_path=True)
                    parts.append(path_mse(projected[i, valid[i]][start:stop], adapted.new_tensor(reference), path))
                loss = torch.stack(parts).mean()
                losses.append(loss)
                self.stats[label]['active'] += int(float(loss.detach()) > 0)
                self.stats[label]['distance_sum'] += float(loss.detach())
        alignment = torch.stack(losses).mean() if losses else features.new_zeros(())
        ranking, pairs = preference_loss(extra_info['live_scores'][:n], margins, costs) if rank else (0., 0)
        return ALIGN_WEIGHT * alignment + RANK_WEIGHT * ranking, pairs
