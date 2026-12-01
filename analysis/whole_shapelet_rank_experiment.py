"""Prepare source ranking replay and audit the available whole-combination proposals."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import torch

from analysis.combination_shapelet import load_model
from analysis.segment_event_uda_report import read, write
from analysis.shapelet_prior import sampling
from analysis.whole_shapelet_report import TASKS, summarize as summarize_uda
from utils.combination_shapelet import WHOLE_ROUTES, panel_loader
from utils.segment_training import prepare, sample_to_device, write_resolved
from utils.whole_shapelet_rank import (SOURCE_EPOCHS, RankingReplay, candidate_counts,
                                      candidate_evidence, candidate_pairs, select_with_rank)
from utils.whole_shapelet_uda import WholeShapeletUDA


ARMS = ('baseline', 'source', 'uda', 'both')
COUNTS = ('seen', 'paired_observation_available', 'any_correct', 'top1_correct', 'any_safe_correct',
          'top1_safe_correct', 'candidate_available', 'top1_available', 'ranking_miss')


def short_view(cfg, batch, inputs, replica):
    if inputs[2].size(1) <= cfg.seq_length:
        return inputs
    return sampling(inputs, batch['parcel_index'].tolist(), cfg.seed+1009*replica, cfg.seq_length, cfg.num_pixels)


@torch.no_grad()
def audit(runtime, selector, output, domains):
    cfg = runtime.config
    parcels = []
    for domain, ids in domains:
        is_source = domain == cfg.source
        loader = panel_loader(cfg, {domain: {'val': ids}}, domain, 'val', 64)
        if not len(loader):
            raise ValueError(f'No held-out rows available for {domain}')
        for sample in loader:
            full = sample_to_device(sample, cfg.device)
            raw = runtime.spatial(full)
            labels = sample['label'].to(cfg.device)
            for replica in (1, 2):
                short = short_view(cfg, sample, full, replica)
                evidence = candidate_evidence(runtime, selector, full, short, labels, raw=raw,
                    shift=0 if is_source else runtime.shift,
                    parcels=sample['parcel_index'].to(cfg.device) if is_source else None)
                _, chosen = select_with_rank(selector, evidence)
                stable = evidence['correct']
                safe = stable & evidence['safe']
                viable = evidence['qualifies'] & evidence['safe']
                flags = candidate_counts(viable, chosen)
                flags.update(seen=torch.ones_like(chosen, dtype=torch.bool),
                             paired_observation_available=evidence['valid_geometry'].any(1), any_correct=stable.any(1),
                             top1_correct=stable.gather(1, chosen[:, None]).squeeze(1), any_safe_correct=safe.any(1),
                             top1_safe_correct=safe.gather(1, chosen[:, None]).squeeze(1))
                values = {key: col.tolist() for key, col in flags.items()}
                for i, (parcel, label) in enumerate(zip(sample['parcel_index'].tolist(), labels.tolist())):
                    parcels.append(dict(domain='source' if is_source else 'target', crop=cfg.classes[label],
                        parcel=parcel, replica=replica, **{key: column[i] for key, column in values.items()}))
    write(output, parcels)


@torch.no_grad()
def make_replay(runtime, selector):
    cfg = runtime.config
    fine = read(Path(cfg.structure_checkpoint).parent.parent/'split_indices.json')[cfg.source]
    ids = set(runtime.splits[cfg.source]['train']) & set(fine['train'])
    loader = panel_loader(cfg, {cfg.source: {'train': ids}}, cfg.source, 'train', 256)
    if not len(loader):
        raise ValueError('No jointly available source training parcels for ranking')
    rows, by_class = [], defaultdict(lambda: dict(seen=0, supervised=0, pairs=0))
    for batch in loader:
        full = sample_to_device(batch, cfg.device)
        short = short_view(cfg, batch, full, 1)
        labels = batch['label'].to(cfg.device)
        evidence = candidate_evidence(runtime, selector, full, short, labels,
                                      parcels=batch['parcel_index'].to(cfg.device))
        pairs = candidate_pairs(evidence['gap'], evidence['distance'], evidence['coverage'],
                                evidence['safe'], evidence['safe'])
        rows.append(dict(labels=labels.cpu(), pairs=pairs.cpu(), descriptors=evidence['descriptors'].cpu()))
        for label, count in zip(labels.tolist(), pairs.sum((1, 2)).tolist()):
            record = by_class[cfg.classes[label]]
            record['seen'] += 1
            record['supervised'] += count > 0
            record['pairs'] += count
    return rows, [dict(crop=k, **v) for k, v in sorted(by_class.items())]


def val_domains(runtime, *, source=True):
    cfg = runtime.config
    domains = [(cfg.target, set(runtime.splits[cfg.target]['val']))]
    if source:
        fine = read(Path(cfg.structure_checkpoint).parent.parent/'split_indices.json')[cfg.source]
        heldout = set(runtime.splits[cfg.source]['val']) - set(fine['train'])
        domains.insert(0, (cfg.source, heldout))
    return domains


def prepare_rank_experiment(config):
    cfg, splits = prepare(config)
    write_resolved(cfg)
    model, selector = load_model(cfg, Path(cfg.structure_checkpoint))
    selector.eval().requires_grad_(False)
    runtime = WholeShapeletUDA(cfg, splits)
    runtime.attach(model)
    runtime.begin_epoch(0, selector)
    runtime.shift = cfg.whole_rank_initial_shift
    output = Path(cfg.output_dir)
    domains = val_domains(runtime)
    audit(runtime, selector, output/'candidates_before.csv', domains)
    print('WHOLE_RANK|stage=frozen_audit_complete', flush=True)
    replay, coverage = make_replay(runtime, selector)
    write(output/'source_rank_coverage.csv', coverage)
    data = RankingReplay(replay, cfg.device, cfg.seed)
    selector.rank.requires_grad_(True)
    optimizer = torch.optim.Adam(selector.rank.parameters(), lr=cfg.selector_lr)
    steps = (len(data.pairs)+127)//128
    for epoch in range(SOURCE_EPOCHS):
        if not steps:
            print('WHOLE_RANK|stage=source|eligible_parcels=0', flush=True)
            break
        loss_sum = 0.
        for _ in range(steps):
            loss = data.sample(selector)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
        print(f'WHOLE_RANK|stage=source|epoch={epoch+1}|pairs_loss={loss_sum/steps:.6f}', flush=True)
    audit(runtime, selector, output/'candidates_after_source.csv', domains)
    packet = dict(fingerprint=runtime.rank_fingerprint(), shift=runtime.shift, replay=replay,
                  rank={key: value.detach().cpu() for key, value in selector.rank.state_dict().items()},
                  bank=tuple(x.cpu() for x in runtime.bank), bank_parcels=tuple(x.cpu() for x in runtime.bank_parcels),
                  radius=runtime.radius.cpu(), margin=runtime.margin.cpu())
    for name in ('whole_prototypes.json', 'whole_calibration.json'):
        packet[name] = (Path(cfg.fold_dir)/name).read_text(encoding='utf-8')
    temporary = output/'ranking.tmp'
    torch.save(packet, temporary)
    temporary.replace(output/'ranking.pt')


def summarize_candidates(root, *, prepared_only=False):
    audits, source_counts = [], []
    for task in TASKS:
        prep = root/task/'prepare'
        with (prep/'source_rank_coverage.csv').open(encoding='utf-8') as stream:
            source_counts.extend(dict(task=task, **r) for r in csv.DictReader(stream))
        paths = {'before': prep/'candidates_before.csv', 'after_source': prep/'candidates_after_source.csv'}
        if not prepared_only:
            paths.update({arm: root/task/arm/'fold_0/candidates_after_uda.csv' for arm in ARMS})
        fingerprints = {}
        for stage, path in paths.items():
            with path.open(encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            groups = defaultdict(list)
            for row in rows:
                groups[row['domain'], row['crop']].append(row)
            for (domain, crop), group in sorted(groups.items()):
                identity = sorted((r['parcel'], r['replica']) for r in group)
                previous = fingerprints.setdefault((domain, crop), identity)
                if identity != previous:
                    raise ValueError(f'Candidate audit lost paired rows for {task}, {stage}, {crop}')
                audits.append(dict(task=task, stage=stage, domain=domain, crop=crop, unique_parcels=len(
                    {r['parcel'] for r in group}), **{key: sum(r[key] == 'True' for r in group) for key in COUNTS}))
    filename = 'candidate_audit_pre_uda_by_class.csv' if prepared_only else 'candidate_audit_by_class.csv'
    write(root/filename, audits)
    write(root/'source_rank_coverage.csv', source_counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--prepared-only', action='store_true')
    args = parser.parse_args()
    summarize_candidates(args.root, prepared_only=args.prepared_only)
    if not args.prepared_only:
        summarize_uda(args.root, arms={arm: WHOLE_ROUTES[1] for arm in ARMS})
