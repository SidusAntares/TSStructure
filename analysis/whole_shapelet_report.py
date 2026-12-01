"""Summarize whole-combination UDA and replay a fixed target validation panel."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path

import torch

from analysis.segment_event_uda_report import read, write
from analysis.shapelet_prior import sampling
from utils.combination_shapelet import WHOLE_ROUTES, panel_loader
from utils.segment_training import sample_to_device
from utils.whole_shapelet_uda import class_scores, encode, match_combinations, paired_admission


TASKS = ('AT1_DK1', 'FR2_DK1')
ARMS = dict(zip(('control', 'align'), WHOLE_ROUTES))


@torch.no_grad()
def heldout(runtime, model, final_teacher_shift):
    cfg = runtime.config
    ids = set(runtime.prior['target_validation']) & set(runtime.splits[cfg.target]['val'])
    if not ids:
        raise ValueError('No held-out target parcels for the whole-combination report')
    loader = panel_loader(cfg, {cfg.target: {'val': ids}}, cfg.target, 'val', 64)
    rows = []
    encoder = runtime.reference.temporal_encoder
    model.eval()
    runtime.ema_teacher.eval()
    for sample in loader:
        inputs = sample_to_device(sample, cfg.device)
        pixels, mask, dates, extra = inputs
        parcels = sample['parcel_index'].tolist()
        labels = sample['label'].to(cfg.device)
        raw, kept = runtime._full_keep(inputs)
        shifted = dates + runtime.shift
        probs = runtime.ema_teacher(pixels, mask, dates+final_teacher_shift, extra).softmax(1)
        raw_date_match = match_combinations(encode(encoder, raw, dates, kept), runtime.bank)
        votes = []
        for replica in (1, 2):
            short = (sampling(inputs, parcels, cfg.seed+1009*replica, cfg.seq_length, cfg.num_pixels)
                     if dates.size(1) > cfg.seq_length else inputs)
            full, partial, _, visible, _ = runtime._match(inputs, short, raw, kept)
            admitted, conflict = paired_admission(full, partial, probs, runtime.radius, runtime.margin,
                                                  cfg.pseudo_threshold)
            votes.append((partial.label, admitted & visible, visible))
        current = model.spatial_encoder(pixels, mask, extra)
        changed = model.adapt_features(current, shifted, mask.bool().any(-1), domain='target')
        geometry = {}
        for key, features in (('before', current), ('after', changed)):
            distance = class_scores(encode(encoder, features, shifted, kept), runtime.bank)
            same = distance.gather(1, labels[:, None]).squeeze(1)
            competitor = distance.scatter(1, labels[:, None], torch.inf).amin(1)
            geometry.update({f'same_{key}': same.tolist(), f'gap_{key}': (competitor-same).tolist()})
        gap = full.gap.tolist()
        distances = full.distance.tolist()
        pseudo = probs.argmax(1).tolist()
        unshifted = raw_date_match.label.tolist()
        first, accepted, visible = (x.tolist() for x in votes[0])
        second, accepted_twice, visible_twice = (x.tolist() for x in votes[1])
        names = cfg.classes
        for i, (parcel, truth, guess) in enumerate(zip(parcels, labels.tolist(), full.label.tolist())):
            rows.append(dict(parcel=parcel, crop=names[truth], teacher=names[pseudo[i]], match=names[guess],
                raw_calendar_match=names[unshifted[i]], short1=names[first[i]], short2=names[second[i]],
                visible1=visible[i], visible2=visible_twice[i], accepted=accepted[i],
                accepted_both=accepted[i] and accepted_twice[i], high_teacher_conflict=bool(conflict[i]),
                radius_distance=distances[i], competitor_gap=gap[i], fixed_shift=runtime.shift,
                **{key: value[i] for key, value in geometry.items()}))
    write(Path(cfg.fold_dir)/'whole_validation.csv', rows)
    print(f'WHOLE_COMBINATION_VALIDATION|parcels={len(rows)}', flush=True)


def summarize(root, arms=None):
    arms = ARMS if arms is None else arms
    totals, classes, coverage, panels, match_classes = [], [], [], [], []
    for task in TASKS:
        fingerprint = None
        for arm, route in arms.items():
            trial = root/task/arm
            fold = trial/'fold_0'
            cfg = read(trial/'resolved_config.json')
            if cfg.get('whole_rank_experiment') and cfg['whole_rank_experiment'] != arm:
                raise ValueError(f'Ranking arm differs from its result folder at {trial}')
            tested = read(fold/'tested_checkpoint.json')
            with (fold/'whole_validation.csv').open(encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            protocol = (tested['structure_initial_sha256'], cfg['classes'],
                        read(trial/'evaluation_split_indices.json'), read(fold/'whole_prototypes.json'),
                        sorted((r['parcel'], r['crop'], r['fixed_shift']) for r in rows))
            if fingerprint is None:
                fingerprint = protocol
            if protocol != fingerprint or cfg['combination_uda'] != route or tested['role'] != 'student' or tested['completed_epochs'] != 20:
                raise ValueError(f'Two arms require identical source witnesses, starting checkpoint and test protocol: {trial}')
            metrics = read(fold/f'test_{cfg["target"].replace("/", "_")}.json')
            keep, full = (metrics[key]['classification_report'] for key in ('keep', 'full'))
            scored = [name for name in cfg['classes'] if keep[name]['support']]
            totals.append(dict(task=task, arm=arm, classes=len(scored), keep_accuracy=metrics['keep']['accuracy'],
                keep_f1=sum(keep[y]['f1-score'] for y in scored)/len(scored),
                full_f1=sum(full[y]['f1-score'] for y in scored)/len(scored)))
            for i, crop in enumerate(cfg['classes']):
                for j, predicted in enumerate(cfg['classes']):
                    classes.append(dict(task=task, arm=arm, crop=crop, predicted=predicted,
                        target_support=keep[crop]['support'], keep_f1=keep[crop]['f1-score'],
                        full_f1=full[crop]['f1-score'], keep_count=metrics['keep']['confusion_matrix'][i][j],
                        full_count=metrics['full']['confusion_matrix'][i][j]))
            for line in (fold/'whole_coverage.jsonl').read_text(encoding='utf-8').splitlines():
                record = json.loads(line)
                for crop, counts in record['classes'].items():
                    coverage.append(dict(task=task, arm=arm, crop=crop, epoch=record['epoch'],
                        active=record['active'], fixed_shift=record['fixed_shift'], **counts))
            grouped = defaultdict(list)
            for row in rows:
                grouped[row['crop']].append(row)
                panels.append(dict(task=task, arm=arm, **row))
            for crop in cfg['classes']:
                group = grouped[crop]
                accepted = [r for r in group if r['accepted'] == 'True']
                disagreement = [r for r in group if r['high_teacher_conflict'] == 'True']
                teacher_meadow = [r for r in group if r['teacher'] == 'meadow']
                match_classes.append(dict(task=task, arm=arm, crop=crop, sampled=len(group),
                    match_correct=sum(r['match'] == crop for r in group),
                    raw_calendar_correct=sum(r['raw_calendar_match'] == crop for r in group),
                    accepted=len(accepted), accepted_correct=sum(r['match'] == crop for r in accepted),
                    stable_both=sum(r['accepted_both'] == 'True' for r in group),
                    high_conflict=len(disagreement), conflict_match_correct=sum(r['match'] == crop for r in disagreement),
                    conflict_teacher_correct=sum(r['teacher'] == crop for r in disagreement),
                    teacher_meadow=len(teacher_meadow),
                    teacher_meadow_recovered=sum(r['match'] == crop for r in teacher_meadow)))
    write(root/'summary.csv', totals)
    write(root/'by_class.csv', classes)
    write(root/'alignment_coverage.csv', coverage)
    write(root/'validation_by_class.csv', match_classes)
    write(root/'validation_parcels.csv', panels)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    summarize(parser.parse_args().root)
