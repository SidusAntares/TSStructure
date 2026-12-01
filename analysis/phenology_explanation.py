"""Fit observable crop explanations on one source split and audit their transfer."""

import argparse
import csv
from datetime import date
from itertools import combinations, groupby
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median
from types import SimpleNamespace
from typing import NamedTuple, Optional


DOMAINS = {
    'AT1': 'austria/33UVP/2017', 'DK1': 'denmark/32VNH/2017',
    'FR1': 'france/30TXT/2017', 'FR2': 'france/31TCJ/2017',
}
ROLES = ('greenup', 'peak', 'greendown')
DESCRIPTORS = {
    'greenup_slope': ('greenup',),
    'peak_level': ('peak',),
    'greendown_slope': ('greendown',),
    'greenup_change': ('greenup',),
    'greendown_change': ('greendown',),
    'slope_balance': ('greenup', 'greendown'),
    'duration_balance': ('greenup', 'greendown'),
}
PROBE_ROLES = tuple(dict.fromkeys(DESCRIPTORS.values()))
SUPPORTED_PROMINENCE = .15
WEAK_PROMINENCE = .06
MIN_PEAK_SPACING = 40
PEAK_SUPPORT_RADIUS = 24
CYCLE_SLOTS = (1, 2)


class Cycle(NamedTuple):
    start: int
    peak: int
    end: int
    prominence: Optional[float]
    quality: str

    @property
    def bounds(self):
        return self.start, self.peak, self.end


def ndvi_profiles(dates, ndvi):
    """Median-filter observed dates without crossing a long acquisition gap."""
    by_day = {}
    for day, value in zip(dates, ndvi):
        if math.isfinite(value):
            by_day.setdefault(int(day), []).append(value)
    groups = []
    for day in sorted(by_day):
        if not groups or day - groups[-1][-1] > 35:
            groups.append([])
        groups[-1].append(day)
    for group in groups:
        raw = [median(by_day[day]) for day in group]
        smooth = [median(v for d, v in zip(group, raw) if abs(d - t) <= 12) for t in group]
        yield group, raw, smooth


def find_cycle(days, raw, level, peak, left, right, *, min_prominence=WEAK_PROMINENCE,
               rise=(20, 120), fall=(20, 120)):
    before = [i for i in range(left, peak - 1) if rise[0] <= days[peak] - days[i] <= rise[1]]
    after = [i for i in range(peak + 2, right + 1) if fall[0] <= days[i] - days[peak] <= fall[1]]
    if not before or not after:
        return None
    start = min(before, key=lambda i: (level[i], -i))
    end = min(after, key=lambda i: (level[i], i))
    prominence = level[peak] - max(level[start], level[end])
    if prominence < min_prominence - 1e-8 or max(level[start:end + 1]) > level[peak]:
        return None
    crest = level[peak] - prominence / 2
    support = sum(abs(days[i] - days[peak]) <= PEAK_SUPPORT_RADIUS and raw[i] >= crest
                  for i in range(start, end + 1))
    if support < 2:
        return None
    quality = 'supported' if prominence >= SUPPORTED_PROMINENCE - 1e-8 else 'weak'
    return Cycle(days[start], days[peak], days[end], prominence, quality)


def peak_indexes(days, raw, level):
    for _, run in groupby(range(len(level)), key=level.__getitem__):
        plateau = list(run)
        a, b = plateau[0], plateau[-1]
        if 0 < a and b + 1 < len(level) and level[a] > max(level[a - 1], level[b + 1]):
            center = (days[a] + days[b]) / 2
            yield max(plateau, key=lambda i: (raw[i], -abs(days[i] - center)))


def detect_cycles(dates, ndvi):
    """Keep one or two observed cycles with independent rise and decline."""
    singles, pairs = [], []
    previous = []
    for days, raw, level in ndvi_profiles(dates, ndvi):
        peaks = list(peak_indexes(days, raw, level))
        current = [cycle for peak in peaks if (cycle := find_cycle(days, raw, level, peak, 0, len(days) - 1))]
        pairs.extend((early, late) for early in previous for late in current
                     if late.peak - early.peak >= MIN_PEAK_SPACING)
        previous.extend(current)
        singles.extend(current)
        for first, second in combinations(peaks, 2):
            if days[second] - days[first] < MIN_PEAK_SPACING:
                continue
            middle = (days[first] + days[second]) / 2
            valley = min(range(first + 1, second), key=lambda i: (level[i], abs(days[i] - middle)))
            early = find_cycle(days, raw, level, first, 0, valley)
            late = find_cycle(days, raw, level, second, valley, len(days) - 1)
            if early is not None and late is not None:
                pairs.append((early, late))
    if not singles and not pairs:
        return ()
    options = [(cycle,) for cycle in singles]
    options.extend(pair for pair in pairs if any(cycle.quality == 'supported' for cycle in pair))
    # Two weak candidates cannot displace one independently supported cycle.
    if not options:
        options = [(cycle,) for pair in pairs for cycle in pair]
    return max(options, key=lambda cycles: (
        sum(c.quality == 'supported' for c in cycles), len(cycles),
        sum(c.prominence for c in cycles), -cycles[0].peak))


def detect_season(dates, ndvi):
    """Return the strongest supported cycle for single-cycle callers."""
    cycles = [cycle for cycle in detect_cycles(dates, ndvi) if cycle.quality == 'supported']
    return max(cycles, key=lambda c: c.prominence).bounds if cycles else None


def replay_cycle_matches(reference, replay):
    """Match by interval overlap and peak date while preserving temporal order."""
    for count in range(min(len(reference), len(replay)), 0, -1):
        best = None
        for old in combinations(range(len(reference)), count):
            for new in combinations(replay, count):
                score = 0.
                for i, candidate in zip(old, new):
                    original = reference[i]
                    shared = min(original.end, candidate.end) - max(original.start, candidate.start)
                    span = max(original.end, candidate.end) - min(original.start, candidate.start)
                    iou = shared / span
                    if iou < .5 or abs(original.peak - candidate.peak) > 28:
                        break
                    score += iou
                else:
                    if best is None or score > best[0]:
                        best = score, old
        if best is not None:
            return tuple(i in best[1] for i in range(len(reference)))
    return (False,) * len(reference)


def replay_cycles(dates, values, cycles, repetitions, sample_dates, seed):
    if not cycles or len(dates) <= sample_dates or not repetitions:
        return 0, [0] * len(cycles)
    rng = random.Random(seed)
    matches = [0] * len(cycles)
    for _ in range(repetitions):
        indices = sorted(rng.sample(range(len(dates)), sample_dates))
        observed = detect_cycles([dates[i] for i in indices], [values[i] for i in indices])
        matches = [count + found for count, found in zip(matches, replay_cycle_matches(cycles, observed))]
    return repetitions, matches


def role_indexes(dates, season):
    if season is None:
        return {role: set() for role in ROLES}
    start, peak, end = season
    early, late = (start + peak) / 2, (peak + end) / 2
    masks = (
        {i for i, day in enumerate(dates) if start <= day < early},
        {i for i, day in enumerate(dates) if early <= day < late},
        {i for i, day in enumerate(dates) if late <= day <= end},
    )
    return dict(zip(ROLES, masks))


def descriptors(dates, values, roles, season):
    result = {}
    for role, members in roles.items():
        points = [(dates[i], values[i]) for i in sorted(members) if math.isfinite(values[i])]
        if len(points) < 3 or points[-1][0] - points[0][0] < 7:
            continue
        if role == 'peak':
            result['peak_level'] = median(v for _, v in points)
            continue
        center = mean(t for t, _ in points)
        slope = sum((t - center) * v for t, v in points) / sum((t - center)**2 for t, _ in points)
        result[role + '_slope'] = 10 * slope
        result[role + '_change'] = slope * (points[-1][0] - points[0][0])
    if 'greenup_slope' in result and 'greendown_slope' in result:
        result['slope_balance'] = result['greenup_slope'] + result['greendown_slope']
        result['duration_balance'] = 2 * season[1] - season[0] - season[2]
    return result


def choose_rule(rows, first, second, minimum):
    best = None
    for descriptor, roles in DESCRIPTORS.items():
        labelled = sorted((row[descriptor], row['crop'] == first) for row in rows
                          if row['crop'] in (first, second) and descriptor in row)
        na = sum(label for _, label in labelled)
        nb = len(labelled) - na
        if min(na, nb) < minimum:
            continue
        below_a = below_b = 0
        for i, (value, label) in enumerate(labelled[:-1]):
            below_a += label
            below_b += not label
            next_value = labelled[i + 1][0]
            if value == next_value:
                continue
            accuracy = ((na - below_a) / na + below_b / nb) / 2
            direction = 'above' if accuracy >= .5 else 'below'
            score = max(accuracy, 1 - accuracy)
            # Prefer more observations and simpler rules when scores tie.
            rank = (score, min(na, nb), -len(roles))
            if best is None or rank > best[0]:
                best = rank, dict(first=first, second=second, descriptor=descriptor,
                                  threshold=(value + next_value) / 2, direction=direction,
                                  roles='+'.join(roles), reference_first_support=na,
                                  reference_second_support=nb, reference_fit_accuracy=score)
    return best[1] if best is not None else None


def judge_rule(rows, rule):
    stats = {}
    for side in ('first', 'second'):
        group = [r for r in rows if r['crop'] == rule[side]]
        values = [r[rule['descriptor']] for r in group if rule['descriptor'] in r]
        above = sum(value >= rule['threshold'] for value in values)
        predict_first = above if rule['direction'] == 'above' else len(values) - above
        hits = predict_first if side == 'first' else len(values) - predict_first
        stats.update({side + '_total': len(group), side + '_available': len(values),
                      side + '_hits': hits, side + '_rate': hits / len(values) if values else None})
    rates = [stats[side + '_rate'] for side in ('first', 'second')]
    stats['balanced_accuracy'] = mean(rates) if all(r is not None for r in rates) else None
    return stats


def best_pelt_iou(segments, target):
    if not target:
        return None, None
    by_id = {}
    for index, segment in enumerate(segments):
        by_id.setdefault(segment, set()).add(index)
    counts = [(len(indices & target), len(indices - target)) for indices in by_id.values()]
    single = max(hit / (len(target) + extra) for hit, extra in counts)
    best = hit = extra = 0
    for good, other in sorted(counts, key=lambda part: part[0] / sum(part), reverse=True):
        hit += good
        extra += other
        best = max(best, hit / (len(target) + extra))
    return single, best


def replace_role(dates, chosen, role):
    removed = chosen & role
    pool = set(range(len(dates))) - chosen - role
    if not removed or len(pool) < len(removed):
        return None
    nearest = sorted(pool, key=lambda i: (min(abs(dates[i] - dates[j]) for j in removed), i))
    return (chosen - removed) | set(nearest[:len(removed)])


def read_anchors(path):
    if path is None:
        return {}
    anchors = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        expected = {'domain', 'parcel', 'sos', 'peak', 'eos'}
        if not expected <= set(reader.fieldnames or ()):
            raise ValueError(f'Expected CSV columns: {sorted(expected)}')
        for row in reader:
            if row['domain'] not in DOMAINS:
                raise ValueError(f"Unknown domain in anchors: {row['domain']}")
            key = row['domain'], int(row['parcel'])
            values = tuple(date.fromisoformat(row[name]).toordinal() for name in ('sos', 'peak', 'eos'))
            if key in anchors or not values[0] < values[1] < values[2]:
                raise ValueError(f'Duplicate parcel or unordered anchors: {key}')
            anchors[key] = values
    return anchors


def make_record(domain, split, parcel, crop, days, values, segments, chosen, season):
    phases = role_indexes(days, season)
    row = dict(domain=domain, split=split, parcel=parcel, crop=crop, dates=len(days),
               kept_dates=len(chosen), sos=season[0] if season else None,
               peak=season[1] if season else None, eos=season[2] if season else None)
    row.update(descriptors(days, values, phases, season))
    for role, points in phases.items():
        single, union = best_pelt_iou(segments, points)
        row.update({role + '_points': len(points), role + '_kept': len(chosen & points),
                    role + '_single_iou': single, role + '_union_iou': union})
    replacements = {}
    for group in PROBE_ROLES:
        if all(len(chosen & phases[role]) >= 2 for role in group):
            mask = replace_role(days, chosen, set.union(*(phases[role] for role in group)))
            if mask is not None:
                replacements['+'.join(group)] = mask
    return row, replacements


def scan_domain(args, name, anchors, plots, classes):
    import numpy as np
    import torch

    from analysis.followup_landmarks import panel
    from analysis.followup_report import STAGES, load_stage, read_stage
    from analysis.segment_structure_visualization import _date
    from utils.segment_combinations import CombinationProbe
    from utils.segment_event_uda import observed_ndvi
    from utils.segment_structure import structure_forward
    from utils.segment_training import sample_to_device

    domain = DOMAINS[name]
    stage = read_stage(args.checkpoint_root / name)
    if stage.config['source'] != domain or not stage.config.get('segment_combinations'):
        raise ValueError(f'Expected a source combination finetune for {name}: {stage.leaf}')
    if stage.config.get('target') != domain:
        raise ValueError(f'Expected a single-domain source checkpoint: {stage.leaf}')
    split = stage.splits[domain]
    if set(split['train']) & set(split[args.holdout]):
        raise ValueError(f'Train/holdout overlap for {domain}')
    model, selector, _ = load_stage(stage, STAGES[0], args.device)
    cfg = SimpleNamespace(**stage.config)
    cfg.data_root, cfg.device, cfg.num_workers = str(args.data_root), args.device, args.num_workers
    native_classes = cfg.classes
    rows = []
    partitions = [('holdout', args.holdout, args.eval_per_class)]
    if name == args.reference:
        partitions.insert(0, ('fit', 'train', args.fit_per_class))
    for part, key, limit in partitions:
        loader = panel(cfg, domain, set(split[key]), limit or None)
        dataset = loader.dataset
        while hasattr(dataset, 'dataset'):
            dataset = dataset.dataset
        start_date = _date(dataset.metadata['start_date'])
        origin = start_date.toordinal()
        print(f'PANEL|domain={name}|split={part}|parcels={len(loader.dataset)}', flush=True)
        for sample in loader:
            pixels, mask, dates, extra = sample_to_device(sample, cfg.device)
            with torch.no_grad():
                _, keep, info = structure_forward(
                    model, selector, pixels, mask, dates, extra,
                    variant=cfg.variant, full_loss=False, deterministic=True,
                    penalty=cfg.pelt_penalty, min_size=cfg.pelt_min_size,
                    penalty_mode=cfg.pelt_penalty_mode, domain='source')
                ndvi = observed_ndvi(pixels, mask).cpu().numpy()
                valid = info['valid_time'].cpu().numpy()
                ids = info['segments'].cpu().numpy()
                kept = info['gate'][:, 0].cpu().numpy() >= .5
                keep_logits = keep.cpu().tolist()
                masks = torch.zeros((dates.size(0), len(CYCLE_SLOTS) * len(PROBE_ROLES), dates.size(1)),
                                    dtype=torch.bool, device=dates.device)
                enabled = torch.zeros(masks.shape[:2], dtype=torch.bool, device=dates.device)
                batch_rows = []
                date_array = dates.cpu().numpy()
                for i, (parcel, label) in enumerate(zip(sample['parcel_index'].tolist(), sample['label'].tolist())):
                    crop = native_classes[label]
                    if crop not in classes:
                        continue
                    observed = np.flatnonzero(valid[i])
                    days = date_array[i, observed].tolist()
                    values = ndvi[i, observed].tolist()
                    segments = ids[i, observed].tolist()
                    chosen = {j for j, segment in enumerate(segments) if kept[i, segment]}
                    if args.anchors is None:
                        cycles = detect_cycles(days, values)
                        trials, matches = replay_cycles(days, values, cycles, args.replays, args.replay_dates,
                                                       f'{name}:{cfg.seed}:{parcel}')
                    else:
                        record = anchors.get((name, parcel))
                        cycles = (Cycle(*(value - origin for value in record), None, 'external'),) if record else ()
                        trials, matches = 0, [0] * len(cycles)
                    prediction = native_classes[max(range(len(native_classes)), key=keep_logits[i].__getitem__)]
                    for slot, cycle in enumerate(cycles or (None,)):
                        row, replacements = make_record(name, part, parcel, crop, days, values, segments, chosen,
                                                        cycle.bounds if cycle else None)
                        row.update(date_origin=start_date.isoformat(), keep_prediction=prediction,
                                   cycle=slot + 1, cycle_count=len(cycles),
                                   cycle_quality=cycle.quality if cycle else 'missing',
                                   prominence=cycle.prominence if cycle else None,
                                   replay_trials=trials, replay_matches=matches[slot] if trials else None)
                        batch_rows.append((i, slot, row))
                        for j, group in enumerate(PROBE_ROLES):
                            swap = replacements.get('+'.join(group))
                            if swap is not None:
                                column = slot * len(PROBE_ROLES) + j
                                masks[i, column, observed[sorted(swap)].tolist()] = True
                                enabled[i, column] = True
                    if part == 'holdout' and args.plots_per_crop:
                        examples = plots.setdefault((crop, name), [])
                        if len(examples) < args.plots_per_crop:
                            examples.append((parcel, name, prediction, days, values, segments, chosen, cycles))
                active = enabled.cpu().tolist()
                swapped = None
                if any(any(per_crop) for per_crop in active):
                    probe = CombinationProbe(model, info['features'], dates, info['valid_time'])
                    swapped = probe.logits(masks, enabled).cpu().tolist()
                for i, slot, row in batch_rows:
                    row['_keep'] = dict(zip(native_classes, keep_logits[i]))
                    start = slot * len(PROBE_ROLES)
                    row['_swap'] = {'+'.join(group): dict(zip(native_classes, swapped[i][column]))
                                    for column, group in enumerate(PROBE_ROLES, start) if active[i][column]}
                    rows.append(row)
    return stage.checkpoint, rows


def mean_or_none(values):
    values = list(values)
    return mean(values) if values else None


def explain(rows, rule, minimum):
    result = judge_rule(rows, rule)
    for side, other_side in (('first', 'second'), ('second', 'first')):
        crop, rival = rule[side], rule[other_side]
        cohort = [row for row in rows if row['crop'] == crop]
        applicable = [row for row in cohort if rule['descriptor'] in row]
        evidence = []
        for row in applicable:
            swapped = row.get('_swap', {}).get(rule['roles'], {})
            if rival in swapped:
                original = row['_keep']
                evidence.append(original[crop] - original[rival] - (swapped[crop] - swapped[rival]))
        result.update({side + '_matched_budget': len(evidence),
                       side + '_original_margin_advantage': mean_or_none(evidence),
                       side + '_positive_advantage_rate': mean_or_none(v > 0 for v in evidence)})
    sufficient = min(result['first_available'], result['second_available']) >= minimum
    result['status'] = 'evaluable' if sufficient else 'insufficient_holdout'
    return result


def role_summary(groups):
    for (domain, split), rows in groups.items():
        for crop in sorted({row['crop'] for row in rows}):
            parcels = sum(row['crop'] == crop and row['cycle'] == 1 for row in rows)
            for slot in CYCLE_SLOTS:
                cohort = [row for row in rows if row['crop'] == crop and row['cycle'] == slot]
                for role in ROLES:
                    covered = [row for row in cohort if row[role + '_points'] >= 3]
                    yield dict(domain=domain, split=split, crop=crop, cycle=slot, role=role, parcels=parcels,
                               season_found=sum(row['sos'] is not None for row in cohort),
                               role_observed=len(covered),
                               kept_at_least_two=sum(row[role + '_kept'] >= 2 for row in covered),
                               mean_kept_fraction=mean_or_none(row[role + '_kept'] / row[role + '_points']
                                                               for row in covered),
                               mean_pelt_single_iou=mean_or_none(row[role + '_single_iou'] for row in covered),
                               mean_pelt_union_iou=mean_or_none(row[role + '_union_iou'] for row in covered))


def cycle_summary(groups):
    for (domain, split), rows in groups.items():
        for crop in sorted({row['crop'] for row in rows}):
            cohort = [row for row in rows if row['crop'] == crop]
            parcels = sum(row['cycle'] == 1 for row in cohort)
            for slot in CYCLE_SLOTS:
                for_quality = [row for row in cohort if row['cycle'] == slot]
                counts = {quality: sum(row['cycle_quality'] == quality for row in for_quality)
                          for quality in ('supported', 'weak', 'external')}
                record = dict(domain=domain, split=split, crop=crop, cycle=slot, parcels=parcels,
                              missing=parcels - sum(counts.values()), **counts)
                for quality in ('supported', 'weak'):
                    replay = [row for row in for_quality if row['cycle_quality'] == quality and row['replay_trials']]
                    record.update({quality + '_replayed_parcels': len(replay),
                                   quality + '_mean_replay_rate': mean_or_none(
                                       row['replay_matches'] / row['replay_trials'] for row in replay)})
                yield record


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(dict.fromkeys(key for row in rows for key in row if not key.startswith('_')))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def write_plots(root, examples):
    if not examples:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    (root / 'plots').mkdir()
    for crop in sorted({crop for crop, _ in examples}):
        panels = [entry for (label, _), entries in examples.items() if label == crop for entry in entries]
        fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.1 * len(panels)), squeeze=False)
        for ax, (parcel, domain, prediction, days, values, ids, chosen, cycles) in zip(axes[:, 0], panels):
            for slot, cycle in enumerate(cycles, 1):
                phases = role_indexes(days, cycle.bounds)
                for role, color in zip(ROLES, ('#b4d985', '#ffd27a', '#cedff3')):
                    points = sorted(phases[role])
                    if points:
                        ax.axvspan(days[points[0]], days[points[-1]], color=color,
                                   alpha=.25 if cycle.quality == 'weak' else .45)
                ax.axvline(cycle.peak, color='#966117', lw=1.)
                ax.text(cycle.peak, .95, f'Cycle {slot} ({cycle.quality})', ha='center', va='top',
                        transform=ax.get_xaxis_transform(), fontsize=8)
            for i in range(1, len(ids)):
                if ids[i] != ids[i - 1]:
                    ax.axvline((days[i] + days[i - 1]) / 2, color='.5', ls=':', lw=.7)
            ax.plot(days, values, color='.5', lw=.8, marker='.', ms=4)
            ax.scatter([days[i] for i in sorted(chosen)], [values[i] for i in sorted(chosen)],
                       color='#205284', s=18)
            ax.set_ylabel('NDVI')
            ax.set_title(f'{domain} | parcel {parcel} | prediction {prediction}', loc='left')
        axes[-1, 0].set_xlabel('Days since the start of the TimeMatch series')
        fig.suptitle(f'{crop} | green-up, peak, decline windows | dark points: Selector kept')
        fig.tight_layout()
        fig.savefig(root / 'plots' / (re.sub(r'[^a-zA-Z0-9_-]', '_', crop) + '.png'), dpi=130)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--checkpoint-root', type=Path,
                        default=Path('outputs/timematch_segments_combinations_seed1/guarded'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--domains', choices=DOMAINS, nargs='+', default=list(DOMAINS))
    parser.add_argument('--reference', choices=DOMAINS, default='DK1')
    parser.add_argument('--crops', nargs='+', default=('spring_barley', 'winter_barley'))
    parser.add_argument('--anchors', type=Path, help='CSV with domain, parcel, sos, peak, eos (ISO dates)')
    parser.add_argument('--holdout', choices=('val', 'test'), default='test')
    parser.add_argument('--fit-per-class', type=int, default=128, help='0 uses the whole split')
    parser.add_argument('--eval-per-class', type=int, default=128, help='0 uses the whole split')
    parser.add_argument('--minimum-support', type=int, default=10)
    parser.add_argument('--plots-per-crop', type=int, default=1)
    parser.add_argument('--replays', type=int, default=5, help='Number of observation subsamples per parcel')
    parser.add_argument('--replay-dates', type=int, default=30, help='Observed dates per subsample')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.reference not in args.domains or len(set(args.domains)) != len(args.domains):
        parser.error('Choose distinct domains including the reference')
    crops = sorted(set(args.crops))
    if len(crops) < 2 or min(args.fit_per_class, args.eval_per_class, args.plots_per_crop,
                             args.num_workers, args.replays) < 0:
        parser.error('Choose at least two crops and nonnegative limits')
    if args.replay_dates < 5:
        parser.error('Each replay needs at least five dates')
    if args.minimum_support < 2:
        parser.error('The minimum support must be at least 2')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f'Use an empty output directory: {args.output_dir}')
    if not args.data_root.is_dir():
        parser.error(f'Cannot read the TimeMatch data root: {args.data_root}')
    for name in args.domains:
        checkpoint = args.checkpoint_root / name / 'fold_0' / 'model.pt'
        if not checkpoint.is_file():
            parser.error(f'Cannot read the finetune checkpoint: {checkpoint}')
    anchors = read_anchors(args.anchors)
    rows, groups, plots, checkpoints = [], {}, {}, {}
    for name in args.domains:
        checkpoint, domain_rows = scan_domain(args, name, anchors, plots, crops)
        checkpoints[name] = str(checkpoint)
        for row in domain_rows:
            groups.setdefault((name, row['split']), []).append(row)
        rows.extend(domain_rows)
    fit = groups.get((args.reference, 'fit'), [])
    rules, comparisons = [], []
    for slot in CYCLE_SLOTS:
        supported = [row for row in fit if row['cycle'] == slot
                     and row['cycle_quality'] in ('supported', 'external')]
        for first, second in combinations(crops, 2):
            rule = choose_rule(supported, first, second, args.minimum_support)
            if rule is None:
                print(f'NO_RULE|cycle={slot}|first={first}|second={second}|reason=insufficient_support_or_variation')
                rules.append(dict(cycle=slot, first=first, second=second, status='no_rule'))
                continue
            rules.append(dict(rule, cycle=slot, status='fit'))
            for domain in args.domains:
                # Keep every parcel in the denominator, including a missing or weak slot.
                holdout = {row['parcel']: {'crop': row['crop']} for row in groups.get((domain, 'holdout'), [])}
                observed = [row for row in groups.get((domain, 'holdout'), []) if row['cycle'] == slot
                            and row['cycle_quality'] in ('supported', 'external')]
                holdout.update((row['parcel'], row) for row in observed)
                stats = explain(holdout.values(), rule, args.minimum_support)
                comparisons.append(dict(rule, cycle=slot, domain=domain, reference=args.reference, **stats))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / 'parcels.csv', rows)
    write_csv(args.output_dir / 'role_summary.csv', role_summary(groups))
    write_csv(args.output_dir / 'cycle_summary.csv', cycle_summary(groups))
    write_csv(args.output_dir / 'rules.csv', rules)
    write_csv(args.output_dir / 'heldout_explanations.csv', comparisons,
              fields=None if comparisons else ['cycle', 'first', 'second', 'domain', 'status'])
    parcel_count = sum(row['cycle'] == 1 for row in rows)
    manifest = dict(reference=args.reference, holdout=args.holdout, crops=crops, checkpoints=checkpoints,
                    anchors=str(args.anchors) if args.anchors else 'observed_ndvi',
                    minimum_support=args.minimum_support, fit_per_class=args.fit_per_class,
                    eval_per_class=args.eval_per_class, observed_parcels=parcel_count, cycle_rows=len(rows),
                    cycle_order='chronological_candidates', replay_dates=args.replay_dates, replays=args.replays,
                    min_peak_spacing=MIN_PEAK_SPACING, supported_prominence=SUPPORTED_PROMINENCE,
                    weak_prominence=WEAK_PROMINENCE, peak_support_radius=PEAK_SUPPORT_RADIUS,
                    fit_rules=sum(rule['status'] == 'fit' for rule in rules))
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    write_plots(args.output_dir, plots)
    print(f'PHENOLOGY_COMPLETE|output={args.output_dir}|parcels={parcel_count}|rules={manifest["fit_rules"]}')


if __name__ == '__main__':
    main()
