"""Offline, label-aware audit of source Shapelet combinations and candidate selection."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch

from analysis.combination_shapelet import load_model, view, write_json
from analysis.segment_event_uda_report import read, write
from analysis.shapelet_prior_catalog import WindowMatcher, build_catalog, mask_logits
from analysis.shapelet_prior_core import (budget_alternatives, interval_masks, opportunity,
                                          points_mask, rival_result)
from utils.combination_shapelet import panel_loader
from utils.segment_combinations import CombinationProbe, forward as combination_forward
from utils.segment_training import prepare, sample_to_device
from utils.source_segment_refinement import SETTINGS, calendar_batch, calendar_cuts, project


TASKS = ('FR1_FR2', 'FR2_DK1', 'DK1_AT1', 'AT1_DK1')
CATALOGS = ('selector_source', 'margin_source')
POLICIES = ('selector_atomic', 'selector_union', 'proposal_union', 'budget_atomic',
            'budget_union', 'budget_local')
HARD_RIVALS = {'spring_barley': ('meadow', 'spring_oat'), 'spring_oat': ('spring_barley',),
               'winter_oat': ('winter_wheat',), 'winter_triticale': ('winter_wheat',)}
STATUS = ('no_pattern_in_catalog', 'no_opportunity', 'no_same_match', 'no_comparable_rival',
          'tie', 'rival_wins', 'same_class_wins')
COMPARISONS = (('selector_atomic', 'selector_union'), ('selector_union', 'proposal_union'),
               ('proposal_union', 'budget_union'), ('budget_atomic', 'budget_union'),
               ('budget_union', 'budget_local'))
PARCEL_FIELDS = ('domain crop parcel view replicate observations selector_points selector_segments selector_regions '
                 'candidate_count proposal_count '
                 'max_points full_prediction policy size available_patterns selector_hard_margin status opportunity same_cost rival_cost '
                 'rival_distance_gap rival rival_kind pattern parts matched_points windows overall_margin '
                 'matched_coverage span_days max_gap_days local_boundaries hard_margin gain_over_single '
                 'gain_over_budget qualified').split()


def sampling(inputs, parcels, seed, times, pixels):
    """Use the UDA time/pixel sample sizes and keep the two PELT replays paired."""
    x, m, dates, extra = inputs
    date_rows, pixel_rows = [], []
    for parcel in parcels:
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(parcel)]))
        date_rows.append(np.sort(rng.choice(dates.size(1), times, replace=False)))
        p = rng.choice(x.size(-1), min(pixels, x.size(-1)), replace=False)
        if x.size(-1) <= pixels:
            p = np.arange(x.size(-1))
        pixel_rows.append(np.pad(p, (0, pixels-len(p)), constant_values=0))
    day = torch.as_tensor(np.asarray(date_rows), dtype=torch.long, device=dates.device)
    pixel = torch.as_tensor(np.asarray(pixel_rows), dtype=torch.long, device=dates.device)
    rows = torch.arange(len(parcels), device=dates.device)[:, None]
    sample = x[rows, day].gather(-1, pixel[:, None, None].expand(-1, times, x.size(2), -1))
    mask = m[rows, day].gather(-1, pixel[:, None].expand(-1, times, -1))
    if x.size(-1) < pixels:
        mask[..., x.size(-1):] = 0
    return sample, mask, dates[rows, day], extra


def restrict(windows, mask):
    return tuple(w for w in windows if mask[slice(*w)].all())


def candidate_pools(dates, segments, proposals, selected):
    atoms, unions, local = interval_masks(dates, segments)
    pools = dict(selector_atomic=(restrict(atoms, selected),),
                 selector_union=(restrict(unions, selected),),
                 proposal_union=tuple(sorted({restrict(unions, p) for p in proposals})),
                 budget_atomic=(tuple(atoms),), budget_union=(tuple(unions),), budget_local=(tuple(local),))
    return pools, unions


def best_in_proposals(matcher, label, pattern, pools, budget):
    # Evaluate each proposal as a separate mask. Combining their windows would give a fictitious proposal.
    return min((result for windows in pools if windows
                if (result := matcher.match(label, pattern, windows, budget)) is not None), default=None)


def score_masks(probe, sample, masks, valid, label, rivals):
    logits = mask_logits(probe, sample, masks, valid)
    hard = logits[:, list(rivals)].max(1)
    overall = np.delete(logits, label, axis=1).max(1)
    return dict(zip((x.tobytes() for x in masks), zip(logits[:, label]-overall, logits[:, label]-hard)))


def add_evidence(counts, row):
    counts['records'] += 1
    counts['opportunities'] += row['opportunity']
    counts['matches'] += row['same_cost'] is not None
    counts['matches_with_opportunity'] += bool(row['opportunity'] and row['same_cost'] is not None)
    counts[row['status']] += 1
    for key in ('same_cost', 'rival_cost', 'rival_distance_gap', 'overall_margin',
                'hard_margin', 'gain_over_single', 'gain_over_budget', 'matched_coverage',
                'span_days', 'max_gap_days', 'local_boundaries'):
        value = row.get(key)
        if value is not None:
            counts[key+'_n'] += 1
            counts[key+'_sum'] += value
            if key.startswith('gain'):
                counts[key+'_positive'] += value > 1e-6
    counts['qualified'] += row.get('qualified', False)
    if row.get('rival_kind'):
        counts['rival_'+row['rival_kind']] += 1
    if row.get('parts'):
        counts['matched_parts_'+str(row['parts'])] += 1


class PatternCounts(Counter):
    """Keep repeated UDA views separate from unique supporting parcels."""
    def __init__(self):
        super().__init__()
        self.seen = defaultdict(set)

    def record(self, parcel, row):
        add_evidence(self, row)
        checks = dict(opportunity=row['opportunity'], matched=row['same_cost'] is not None,
                      comparable=row['status'] in ('same_class_wins', 'tie', 'rival_wins'),
                      qualified=row.get('qualified', False))
        for kind, passes in checks.items():
            if passes and parcel not in self.seen[kind]:
                self.seen[kind].add(parcel)
                self[f'unique_{kind}_parcels'] += 1


def metric_row(counts):
    values = {key: counts[key] for key in (*STATUS, 'qualified', 'matches', 'matches_with_opportunity',
                                          'opportunities', 'records')}
    values.update(counts)
    for key, count in counts.items():
        if key.endswith('_n'):
            values[key[:-2]+'_mean'] = counts[key[:-2]+'_sum']/count
    comparable = sum(counts[name] for name in ('same_class_wins', 'rival_wins', 'tie'))
    values['comparable'] = comparable
    values['win_rate_given_comparable'] = counts['same_class_wins']/comparable if comparable else None
    return values


def diagnose_parcel(catalog, config, probe, i, valid, day, features, ids, options, full, label,
                    parcel, view_name, replicate, domain, shift, evidence):
    selected = options['proposals'][i, options['chosen'][i]].cpu().numpy()[ids]
    proposals = options['proposals'][i, options['unique'][i]].cpu().numpy()[:, ids]
    budget = min(len(day), int(selected.sum() + max(2, .10*len(day))))
    pools, unions = candidate_pools(day, ids, proposals, selected)
    rivals = [int(k) for k in np.argsort(-full) if k != label][:2]
    rivals += [config.classes.index(crop) for crop in HARD_RIVALS.get(config.classes[label], ())
               if crop in config.classes and config.classes.index(crop) not in rivals]
    rival_labels = tuple(rivals)
    calendar = day + shift
    boundaries = set(np.r_[0, np.flatnonzero(np.diff(ids))+1, len(ids)])
    matcher = WindowMatcher(calendar, project(features, catalog['projection']), catalog)
    base = dict(domain=domain, crop=config.classes[label], parcel=parcel, view=view_name, replicate=replicate,
                observations=len(day), selector_points=int(selected.sum()), candidate_count=int(ids.max()+1),
                selector_segments=len(np.unique(ids[selected])),
                selector_regions=int(np.count_nonzero(selected & ~np.r_[False, selected[:-1]])),
                proposal_count=len(proposals), max_points=budget, full_prediction=config.classes[int(full.argmax())])
    masks = {selected.tobytes(): selected}
    comparisons = {}
    pending = []
    pattern_count = Counter()
    for pattern in catalog['evaluated'].get(label, ()):
        pattern_count['multi' if pattern['parts'] > 1 else 'single'] += 1
        has_opportunity = opportunity(calendar, pattern['bounds'])
        for policy, pool in pools.items():
            limit = int(selected.sum()) if policy.startswith('selector') else budget
            match = best_in_proposals(matcher, label, pattern, pool, limit)
            pending.append((policy, pattern, has_opportunity, match))
            if match is None:
                continue
            _, windows = match
            if windows not in comparisons:
                chosen = points_mask(windows, len(day))
                singles = [points_mask([w], len(day)) for w in windows]
                alternatives = budget_alternatives(unions, chosen, proposals, day)
                for mask in (chosen, *singles, *alternatives):
                    masks.setdefault(mask.tobytes(), mask)
                comparisons[windows] = (chosen, singles, alternatives, matcher.rivals(rival_labels, windows))
    logits = score_masks(probe, i, list(masks.values()), valid, label, rival_labels)
    best = {}
    expected = {}
    for policy, pattern, has_opportunity, match in pending:
        different = 'multi' if pattern['parts'] > 1 else 'single'
        group = (policy, different)
        expected[group] = expected.get(group, False) or has_opportunity
        if match is None:
            row = dict(status='no_same_match' if has_opportunity else 'no_opportunity',
                       opportunity=has_opportunity, same_cost=None)
        else:
            cost, windows = match
            chosen, singles, alternatives, (rival_cost, rival_id, rival_kind) = comparisons[windows]
            margin, hard = logits[chosen.tobytes()]
            single = max(logits[m.tobytes()][1] for m in singles)
            substitute = max((logits[m.tobytes()][1] for m in alternatives), default=None)
            status = rival_result(cost, rival_cost)
            gain_single = float(hard-single) if pattern['parts'] > 1 else None
            gain_budget = float(hard-substitute) if substitute is not None else None
            row = dict(status=status, opportunity=has_opportunity, same_cost=cost, rival_cost=rival_cost,
                       rival_distance_gap=float(rival_cost-cost) if rival_cost is not None else None,
                       rival=config.classes[rival_id] if rival_id is not None else None, rival_kind=rival_kind,
                       pattern=pattern['id'], parts=pattern['parts'], matched_points=int(chosen.sum()),
                       windows='|'.join(f'{day[a]}:{day[b-1]}' for a, b in windows),
                       matched_coverage=float(chosen.mean()),
                       span_days=int(day[windows[-1][1]-1]-day[windows[0][0]]),
                       max_gap_days=max((int(day[b[0]]-day[a[1]-1])
                                         for a, b in zip(windows, windows[1:])), default=0),
                       local_boundaries=len({edge for w in windows for edge in w} - boundaries),
                       overall_margin=float(margin), hard_margin=float(hard),
                       gain_over_single=gain_single, gain_over_budget=gain_budget,
                       qualified=(status == 'same_class_wins' and margin > 0 and
                                  gain_single is not None and gain_single > 0 and
                                  gain_budget is not None and gain_budget > 0))
            # Retain the closest true-class hypothesis, independent of the rival outcome or class logits.
            key = (cost, -pattern['support'], pattern['id'])
            if group not in best or key < best[group][0]:
                best[group] = (key, row)
        evidence[(domain, view_name, policy, pattern['id'])].record(parcel, row)
    _, anchor = logits[selected.tobytes()]
    for policy in POLICIES:
        for size in ('single', 'multi'):
            group = (policy, size)
            row = best.get(group, (None, {}))[1].copy()
            row['opportunity'] = expected.get(group, False)
            row.setdefault('status', 'no_pattern_in_catalog' if not pattern_count[size] else
                           ('no_same_match' if row['opportunity'] else 'no_opportunity'))
            row.setdefault('same_cost', None)
            yield dict(base, policy=policy, size=size, available_patterns=pattern_count[size],
                       selector_hard_margin=float(anchor), **row)


def audit_batch(model, selector, config, catalog, sample, domain, shift, repeats, evidence, writer):
    inputs = sample_to_device(sample, config.device)
    parcels = sample['parcel_index'].tolist()
    labels = sample['label'].tolist()
    _, _, complete = view(model, selector, inputs, config, domain)
    cuts = [calendar_cuts(t[v].cpu().numpy(), s[v].cpu().numpy())
            for t, s, v in zip(inputs[2], complete['segments'], complete['valid_time'])]

    def evaluate(name, replica, feature_info, dates):
        features, valid = feature_info['features'], feature_info['valid_time']
        # All policies are scored on the same target calendar seen by the frozen classifier.
        probe = CombinationProbe(model, features, dates + shift, valid)
        whole = probe.logits(valid[:, None], valid.any(1)[:, None])[:, 0].cpu().numpy()
        arrays = (x.cpu().numpy() for x in (dates, features, feature_info['segments'], valid))
        for i, (d, f, s, v) in enumerate(zip(*arrays)):
            for row in diagnose_parcel(catalog, config, probe, i, valid[i], d[v], f[v], s[v],
                    feature_info['combination'], whole[i], labels[i], parcels[i], name, replica, domain,
                    shift, evidence):
                writer(row)

    evaluate('full', 0, complete, inputs[2])
    if inputs[2].size(1) <= config.seq_length:
        return len(parcels)
    for replica in range(1, repeats+1):
        short = sampling(inputs, parcels, config.seed + 1009*replica, config.seq_length, config.num_pixels)
        _, _, current = view(model, selector, short, config, domain)
        evaluate('uda30_recompute', replica, current, short[2])
        labels_on_full_cuts = calendar_batch(short[2], current['valid_time'], cuts)
        _, _, mapped = combination_forward(model, selector, current['features'], short[2], labels_on_full_cuts)
        evaluate('uda30_fixed_cuts', replica, mapped, short[2])
    return 0


class StudyScores:
    def __init__(self, writer):
        self.writer = writer
        self.summary = defaultdict(Counter)
        self.deltas = defaultdict(Counter)
        self.stability = defaultdict(Counter)
        self.coverage_panel = defaultdict(set)
        self.full, self.short, self.current = {}, {}, {}

    def record(self, row):
        self.writer.writerow(row)
        d, view, crop, policy, size, p, replica = (row[k] for k in
            ('domain', 'view', 'crop', 'policy', 'size', 'parcel', 'replicate'))
        summary_key = d, view, crop, policy, size
        self.coverage_panel[summary_key].add(p)
        add_evidence(self.summary[summary_key], row)
        simple = (row['same_cost'] is not None, row['status'] == 'same_class_wins',
                  bool(row.get('qualified')), row.get('pattern'))
        identity = d, p, policy, size
        if view == 'full':
            self.full[identity] = simple
        else:
            full = self.full[identity]
            stability = self.stability[d, view, crop, policy, size]
            stability['pairs'] += 1
            stability['full_matches'] += full[0]
            stability['short_matches'] += simple[0]
            stability['full_match_survives'] += full[0] and simple[0]
            stability['same_pattern_survives'] += bool(full[3] and full[3] == simple[3])
            stability['full_qualified_survives'] += full[2] and simple[2]
            short_key = identity + (replica,)
            if view == 'uda30_recompute':
                self.short[short_key] = simple
            else:
                prev = self.short.pop(short_key)
                stability['wins_gained_vs_recompute'] += simple[1] and not prev[1]
                stability['wins_lost_vs_recompute'] += prev[1] and not simple[1]
        group = d, p, view, replica, size
        current = self.current.setdefault(group, {})
        current[policy] = simple
        if len(current) == len(POLICIES):
            for a, b in COMPARISONS:
                pair = self.deltas[d, view, crop, size, a, b]
                pair['pairs'] += 1
                for i, metric in enumerate(('match', 'win', 'qualified')):
                    pair[f'{metric}_gained'] += current[b][i] and not current[a][i]
                    pair[f'{metric}_lost'] += current[a][i] and not current[b][i]
            del self.current[group]

    def export(self, out):
        names = ('domain', 'view', 'crop', 'policy', 'size')
        write(out/'policy_by_class.csv', [
            dict(zip(names, k), unique_parcels=len(self.coverage_panel[k]), **metric_row(v))
            for k, v in sorted(self.summary.items())])
        write(out/'paired_policy_deltas.csv', [
            dict(zip(('domain', 'view', 'crop', 'size', 'before', 'after'), k), **v)
            for k, v in sorted(self.deltas.items())])
        write(out/'short_view_stability.csv', [
            dict(zip(names, k), **v) for k, v in sorted(self.stability.items())])


def panel_ids(loader):
    dataset = loader.dataset
    return dataset.dataset.get_parcel_indices()[dataset.indices].tolist()


def export_patterns(out, bank, evidence, config):
    inventory = {p['id']: (config.classes[label], p) for label, group in bank['patterns'].items() for p in group}
    write(out/'prototype_inventory.csv', [
        dict(crop=crop, **{k: v for k, v in p.items() if k != 'supporting_ids'})
        for crop, p in inventory.values()])
    write_json(out/'prototype_catalog.json', {
        'classes': config.classes, 'patterns': list(p for _, p in inventory.values()),
        'global_prototypes': bank['global_prototypes'], 'projection': bank['projection']})
    write(out/'prototype_by_class.csv', [
        dict(domain=d, view=view, policy=policy, pattern=pid, crop=inventory[pid][0],
             parts=inventory[pid][1]['parts'], **metric_row(counts))
        for (d, view, policy, pid), counts in sorted(evidence.items())])
    combined = []
    for pid, (crop, p) in inventory.items():
        if p['parts'] < 2:
            continue
        for policy in POLICIES:
            line = dict(crop=crop, pattern=pid, policy=policy, parts=p['parts'], legacy=p['legacy'],
                        source_train_support=p['support'], source_train_eligible=p['eligible'],
                        source_train_conditional_support=p['conditional_support'])
            for domain, view, title in (('source', 'full', 'source'), ('target', 'full', 'target'),
                    ('target', 'uda30_recompute', 'target_30'),
                    ('target', 'uda30_fixed_cuts', 'target_30_fixed')):
                count = evidence.get((domain, view, policy, pid), Counter())
                line.update({title+'_'+key: count[key] for key in ('opportunities', 'matches',
                    'no_comparable_rival', 'same_class_wins', 'rival_wins', 'tie', 'qualified',
                    'gain_over_single_n', 'gain_over_single_positive', 'gain_over_budget_n', 'gain_over_budget_positive',
                    'unique_opportunity_parcels', 'unique_matched_parcels',
                    'unique_comparable_parcels', 'unique_qualified_parcels')})
                line[title+'_comparable'] = count['same_class_wins'] + count['rival_wins'] + count['tie']
                line[title+'_win_rate'] = count['same_class_wins']/line[title+'_comparable'] if line[title+'_comparable'] else None
            combined.append(line)
    write(out/'prototype_evidence.csv', combined)
    write(out/'source_choices.csv', [
        dict(crop=config.classes[label], **counts) for label, counts in bank['source_choices'].items()])


def audit_catalog(out, model, selector, config, args, selection, fit, source, target, shift):
    out.mkdir()
    bank = build_catalog(model, selector, config, fit, source_choice=selection)
    evidence = defaultdict(PatternCounts)
    export_patterns(out, bank, evidence, config)
    print(f'SHAPELET_PRIOR_BANK|{args.task}|{selection}|patterns={sum(map(len, bank["patterns"].values()))}',
          flush=True)
    skips = {}
    with (out/'parcel_scores.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=PARCEL_FIELDS)
        writer.writeheader()
        scores = StudyScores(writer)
        for name, loader, domain_shift in (('source', source, 0), ('target', target, shift)):
            short_skips = 0
            for i, sample in enumerate(loader, 1):
                short_skips += audit_batch(model, selector, config, bank, sample, name, domain_shift,
                                           args.repeats, evidence, scores.record)
                if i == 1 or i % 10 == 0 or i == len(loader):
                    print(f'SHAPELET_PRIOR_PROGRESS|{args.task}|{selection}|{name}|{i}/{len(loader)}', flush=True)
                    stream.flush()
            skips[name] = short_skips
    scores.export(out)
    export_patterns(out, bank, evidence, config)
    return skips


def compare_catalogs(out):
    counts = defaultdict(Counter)
    files = [out/name/'parcel_scores.csv' for name in CATALOGS]
    identity = ('domain', 'crop', 'parcel', 'view', 'replicate', 'policy', 'size')
    with files[0].open(encoding='utf-8') as first, files[1].open(encoding='utf-8') as second:
        for a, b in zip_longest(csv.DictReader(first), csv.DictReader(second)):
            if a is None or b is None or any(a[key] != b[key] for key in identity):
                raise ValueError('Source catalog replay did not use the same ordered validation panel')
            c = counts[(a['domain'], a['crop'], a['view'], a['policy'], a['size'])]
            c['pairs'] += 1
            for metric, predicate in (
                ('match', lambda r: bool(r['same_cost'])),
                ('win', lambda r: r['status'] == 'same_class_wins'),
                ('qualified', lambda r: r['qualified'] == 'True'),
            ):
                aa, bb = predicate(a), predicate(b)
                c[metric+'_gained'] += bb and not aa
                c[metric+'_lost'] += aa and not bb
    write(out/'paired_catalog_deltas.csv', [
        dict(zip(('domain', 'crop', 'view', 'policy', 'size'), k), **v) for k, v in sorted(counts.items())])


@torch.no_grad()
def run(config, args):
    from timematch import estimate_temporal_shift, get_data_loaders
    from train_segment_timematch import validate_source
    validate_source(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    config, split = prepare(config)
    model, selector = load_model(config, config.structure_checkpoint)
    fine = read(Path(config.structure_checkpoint).parent.parent/'split_indices.json')[config.source]
    source_split = {config.source: {'train': set(split[config.source]['train']) & set(fine['train']),
                                    'val': set(split[config.source]['val']) & set(fine['val'])}}
    fit = panel_loader(config, source_split, config.source, 'train', args.fit_per_class)
    source = panel_loader(config, source_split, config.source, 'val', args.eval_per_class)
    target = panel_loader(config, split, config.target, 'val', args.eval_per_class)
    if not all(len(loader) for loader in (fit, source, target)):
        raise ValueError('The study requires nonempty source train and both validation panels')
    if set(panel_ids(fit)) & set(panel_ids(source)):
        raise ValueError('Source validation overlaps the prototype fit panel')
    shift = args.shift
    if shift is None:
        _, unlabelled, _ = get_data_loaders(split, config, config.balance_source)
        shift = estimate_temporal_shift(model, unlabelled, torch.device(config.device),
            min_shift=-config.max_temporal_shift, max_shift=config.max_temporal_shift,
            sample_size=min(config.sample_size, len(unlabelled)), shift_estimator='IS',
            progress_bar='off', log_target_labels=False)
        del unlabelled
    if abs(shift) > config.max_temporal_shift:
        raise ValueError('The study shift is outside the model calendar')
    manifest = dict(task=args.task, source=config.source, target=config.target, shift=shift, seed=config.seed,
                    timestamp_count=config.seq_length, pixel_count=config.num_pixels,
                    train_per_class=args.fit_per_class, eval_per_class=args.eval_per_class,
                    repeats=args.repeats, checkpoint_sha256=hashlib.sha256(Path(config.structure_checkpoint).read_bytes()).hexdigest(),
                    source_training=panel_ids(fit), source_validation=panel_ids(source),
                    target_validation=panel_ids(target), pelt_penalty=config.pelt_penalty,
                    pelt_min_size=config.pelt_min_size, catalog_min_support=SETTINGS['min_support_count'],
                    catalogs=CATALOGS, policies=POLICIES, segmentation_boundary_limit='one observed point',
                    window_budget='selector points plus at most 10% of observations or two points',
                    matching='8D source projection, PELT windows, rough calendar, distinct and ordered parts',
                    validation_only=True)
    write_json(out/'panel.json', manifest)
    print(f'SHAPELET_PRIOR_PANEL|{args.task}|fit={len(fit.dataset)}|source={len(source.dataset)}'
          f'|target={len(target.dataset)}|shift={shift}', flush=True)
    manifest['unsupported_short_views'] = {
        name: audit_catalog(out/name, model, selector, config, args, name, fit, source, target, shift)
        for name in CATALOGS}
    write_json(out/'panel.json', manifest)
    compare_catalogs(out)


def summarize(root):
    for filename in ('policy_by_class.csv', 'paired_policy_deltas.csv', 'short_view_stability.csv',
                     'prototype_evidence.csv', 'prototype_inventory.csv', 'source_choices.csv'):
        rows = []
        for task in TASKS:
            for name in CATALOGS:
                with (root/task/name/filename).open(encoding='utf-8') as stream:
                    rows.extend(dict(task=task, catalog=name, **r) for r in csv.DictReader(stream))
        write(root/filename, rows)
    rows = []
    for task in TASKS:
        with (root/task/'paired_catalog_deltas.csv').open(encoding='utf-8') as stream:
            rows.extend(dict(task=task, **r) for r in csv.DictReader(stream))
    write(root/'paired_catalog_deltas.csv', rows)


def main():
    import sys
    from train_segment_timematch import build_config
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--summarize', type=Path)
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--fit-per-class', type=int, default=256)
    parser.add_argument('--eval-per-class', type=int, default=256)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--shift', type=int)
    own, training = parser.parse_known_args()
    if own.summarize is not None:
        summarize(own.summarize)
        return
    if own.task is None or min(own.fit_per_class, own.eval_per_class, own.repeats) < 1:
        parser.error('Specify a task and positive panel/view counts')
    run(build_config(training), own)


if __name__ == '__main__':
    main()
