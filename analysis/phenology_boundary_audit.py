"""Compare phenology role boundaries on full NDVI observations before training."""

import argparse
from collections import Counter
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from analysis.phenology_explanation import (
    DOMAINS, ROLES, descriptors, find_cycle, ndvi_profiles, peak_indexes, write_csv,
)

METHODS = ('midpoint', 'relative_height', 'peak_expand')
COLORS = ('#74b999', '#e9aa49', '#79a6d0')


class Episode(NamedTuple):
    start: float
    enter: float
    peak: float
    leave: float
    end: float


class Layout(NamedTuple):
    cuts: tuple
    windows: tuple
    background: str


def height_edges(days, raw, level, bounds, fraction, *, bridge):
    """Find the closest sustained departure from the high band on each side."""
    a, m, b = (days.index(day) for day in bounds)
    peak = level[m]
    if not (a < m < b and peak > max(level[a], level[b])):
        return None
    left = level[a] + fraction * (peak - level[a])
    right = level[b] + fraction * (peak - level[b])

    def expand(direction, outer, limit):
        current = m
        for i in range(m + direction, outer, direction):
            if level[i] >= limit:
                current = i
                continue
            next_index = i + direction
            if bridge and next_index != outer and level[next_index] >= limit:
                continue
            break
        return current

    first, last = expand(-1, a, left), expand(1, b, right)
    if sum(raw[i] >= min(left, right) for i in range(first, last + 1)) < 2:
        return None
    return Episode(days[a], (days[first - 1] + days[first]) / 2, days[m],
                   (days[last] + days[last + 1]) / 2, days[b])


def peak_first(profiles, fraction, prominence, separation):
    """Seed strong complete episodes first, then grow their role windows."""
    singles, pairs, earlier = [], [], []
    for days, raw, level, peaks in profiles:
        hits = {}

        def build(peak, left, right):
            key = peak, left, right
            if key not in hits:
                cycle = find_cycle(days, raw, level, peak, left, right,
                                   min_prominence=prominence)
                window = height_edges(days, raw, level, cycle.bounds, fraction, bridge=True) if cycle else None
                hits[key] = (window, cycle.prominence) if window else None
            return hits[key]

        current = [item for p in peaks if (item := build(p, 0, len(days) - 1))]
        singles.extend(current)
        pairs.extend((a, b) for a in earlier for b in current if b[0].peak - a[0].peak >= separation)
        earlier.extend(current)
        for a, b in combinations(peaks, 2):
            if days[b] - days[a] < separation:
                continue
            midpoint = (days[a] + days[b]) / 2
            valley = min(range(a + 1, b), key=lambda i: (level[i], abs(days[i] - midpoint)))
            left, right = build(a, 0, valley), build(b, valley, len(days) - 1)
            if left and right:
                pairs.append((left, right))
    if pairs:
        best = max(pairs, key=lambda pair: (min(amp for _, amp in pair), sum(amp for _, amp in pair)))
        return tuple(window for window, _ in best)
    return (max(singles, key=lambda item: item[1])[0],) if singles else ()


def compare_boundaries(dates, ndvi, baseline=(), *, fraction=.70, prominence=.15, separation=70):
    profiles = [(days, raw, level, tuple(peak_indexes(days, raw, level)))
                for days, raw, level in ndvi_profiles(dates, ndvi)]
    midpoint, relative = [], []
    for start, peak, end in baseline:
        midpoint.append(Episode(start, (start + peak) / 2, peak, (peak + end) / 2, end))
        for days, raw, level, _ in profiles:
            if all(day in days for day in (start, peak, end)):
                grown = height_edges(days, raw, level, (start, peak, end), fraction, bridge=False)
                if grown:
                    relative.append(grown)
                break
    return dict(midpoint=tuple(midpoint), relative_height=tuple(relative),
                peak_expand=peak_first(profiles, fraction, prominence, separation))


def six_cut_layout(dates, episodes, ndvi=None):
    """Allocate one background interval where it retains the most real dates."""
    if len(episodes) != 2:
        return None
    a, b = episodes
    first, last = dates[0], dates[-1]
    middle = (a.end + b.start) / 2
    if ndvi is not None and a.end < b.start:
        between = [(day, value) for day, value in zip(dates, ndvi)
                   if a.end <= day <= b.start and isfinite(value)]
        if between:
            middle = min(between, key=lambda item: (item[1], abs(item[0] - middle)))[0]
    options = (
        ('leading', (first, a.start), (a.start, a.enter, a.leave, middle), (middle, b.enter, b.leave, last)),
        ('between', (a.end, b.start), (first, a.enter, a.leave, a.end), (b.start, b.enter, b.leave, last)),
        ('trailing', (b.end, last), (first, a.enter, a.leave, middle), (middle, b.enter, b.leave, b.end)),
    )
    layouts = []
    for name, (left, right), one, two in options:
        cuts = tuple(sorted((set(one) | set(two)) - {first, last}))
        if len(cuts) != 6 or left >= right or any(
            x >= y for group in (one, two) for x, y in zip(group, group[1:])
        ):
            continue
        count = sum(left <= day < right or name == 'trailing' and day == right for day in dates)
        if count:
            layouts.append(((count, right-left), Layout(cuts, (one, two), name)))
    return max(layouts, key=lambda item: item[0])[1] if layouts else None


def six_cut_partition(dates, episodes, ndvi=None):
    layout = six_cut_layout(dates, episodes, ndvi)
    return layout.cuts if layout else ()


def shape_metrics(dates, ndvi, episodes, *, layout=None):
    """Check raw-observation support for the three roles in each episode."""
    windows = (layout.windows if layout else
               [(e.start, e.enter, e.leave, e.end) for e in episodes])
    measures = []
    for i, (start, enter, leave, end) in enumerate(windows):
        windows_days = [(start, enter), (enter, leave), (leave, end)]
        include_end = (end == dates[-1] if layout else
                       i+1 == len(windows) or windows[i+1][0] > end)
        role_ids = {name: {j for j, v in enumerate(dates)
                         if isfinite(ndvi[j]) and a <= v
                         and (v < b or (name == 'greendown' and include_end and v == b))}
                    for name, (a, b) in zip(ROLES, windows_days)}
        # Use the same least-squares direction as the earlier raw-observation audit.
        slopes = descriptors(dates, ndvi, role_ids, (start, episodes[i].peak, end))
        medians = [median(ndvi[j] for j in role_ids[name]) if role_ids[name] else None for name in ROLES]
        high_over_sides = (all(m is not None for m in medians)
                           and medians[1] > max(medians[0], medians[2]))
        measures.append(dict(counts=tuple(map(len, role_ids.values())), directions=(
            slopes.get('greenup_slope'), slopes.get('greendown_slope')),
            high_over_sides=high_over_sides))
    return measures


def draw_comparison(path, parcels, title):
    """Draw the same full observations with each method's six-cut layout."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(parcels), len(METHODS), squeeze=False, sharex='row', sharey='row',
                             figsize=(13.5, 2.55 * len(parcels) + .45), constrained_layout=True)
    for row, (parcel, dates, values, methods) in enumerate(parcels):
        for column, name in enumerate(METHODS):
            ax, episodes = axes[row, column], methods[name]
            ax.plot(dates, values, '.-', color='#35597b', alpha=.60, lw=.7, ms=3,
                    label='Observed')
            for days, _, level in ndvi_profiles(dates, values):
                ax.plot(days, level, color='#162c40', lw=1.15, label='Median trend')
            layout = six_cut_layout(dates, episodes, values)
            cuts = layout.cuts if layout else ()
            role_windows = (layout.windows if layout else
                            [(e.start, e.enter, e.leave, e.end) for e in episodes])
            for e, edges in zip(episodes, role_windows):
                for color, start, end in zip(COLORS, edges, edges[1:]):
                    ax.axvspan(start, end, color=color, alpha=.27, lw=0)
                ax.axvline(e.peak, color='#534b42', ls=':', lw=.85)
            for cut in cuts:
                ax.axvline(cut, color='#365362', ls='--', lw=.7)
            title_prefix = f'{name.replace("_", " ").title()} | ' if row == 0 else ''
            ax.set_title(f'{title_prefix}{parcel} | {len(episodes)} wave(s)', fontsize=9)
            ax.set_xlim(dates[0], dates[-1])
            if column == 0:
                ax.set_ylabel('NDVI')
    fig.suptitle(title + '\nGreen: rise | orange: high | blue: fall | dotted: peak | dashed: six cuts', fontsize=11)
    fig.supxlabel('Observation day')
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', required=True, type=Path)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--domains', nargs='+', choices=DOMAINS, default=tuple(DOMAINS))
    parser.add_argument('--max-per-class', type=int, default=128)
    parser.add_argument('--plots-per-class', type=int, default=3)
    parser.add_argument('--fraction', type=float, default=.70)
    parser.add_argument('--prominence', type=float, default=.15)
    parser.add_argument('--separation', type=int, default=70)
    args = parser.parse_args()
    if not 0 < args.fraction < 1 or args.prominence <= 0 or args.separation < 1:
        parser.error('Use a high fraction in (0,1), positive prominence and separation')
    if args.max_per_class < 0 or args.plots_per_class < 0:
        parser.error('Sample limits must be nonnegative')

    from types import SimpleNamespace
    from analysis.followup_landmarks import panel
    from utils.segment_event_uda import observed_ndvi

    rows = []
    for domain in args.domains:
        leaf = args.experiment_root / domain
        cfg = SimpleNamespace(**json.loads((leaf/'resolved_config.json').read_text(encoding='utf-8')))
        cfg.data_root = args.data_root
        records = json.loads((leaf/'phenology_calendar.json').read_text(encoding='utf-8'))['test_records']
        split = json.loads((leaf/'split_indices.json').read_text(encoding='utf-8'))[cfg.source]['test']
        by_crop = {}
        loader = panel(cfg, cfg.source, set(split), limit=args.max_per_class or None)
        for batch in loader:
            values = observed_ndvi(batch['pixels'], batch['valid_pixels']).tolist()
            for parcel, y, dates, ndvi in zip(batch['parcel_index'].tolist(), batch['label'].tolist(),
                                              batch['positions'].tolist(), values):
                archived = records[str(parcel)]
                baseline = [tuple(c[k] for k in ('start','peak','end')) for c in archived['cycles']]
                methods = compare_boundaries(dates, ndvi, baseline, fraction=args.fraction,
                                             prominence=args.prominence, separation=args.separation)
                crop = cfg.classes[y]
                for name, episodes in methods.items():
                    layout = six_cut_layout(dates, episodes, ndvi)
                    cuts = layout.cuts if layout else ()
                    evidence = shape_metrics(dates, ndvi, episodes, layout=layout)
                    directions = [m['directions'] for m in evidence]
                    counts = [n for m in evidence for n in m['counts']]
                    rows.append(dict(domain=domain, crop=crop, parcel=parcel, method=name, waves=len(episodes),
                         cuts=' '.join(map(str, cuts)), peaks=' '.join(str(e.peak) for e in episodes),
                         background=layout.background if layout else '',
                         six_supported=int(bool(cuts) and min(counts) >= 2),
                         directions_measurable=int(bool(cuts) and all(a is not None and b is not None for a,b in directions)),
                         directions_ok=int(bool(cuts) and all(a is not None and a > 0 and b is not None and b < 0
                                                              for a,b in directions)),
                         peak_higher=int(bool(cuts) and all(m['high_over_sides'] for m in evidence))))
                group = by_crop.setdefault(crop, [])
                if len(group) < args.plots_per_class:
                    group.append((parcel, dates, ndvi, methods))
        for crop, parcels in by_crop.items():
            if parcels:
                draw_comparison(args.out/'plots'/domain/f'{crop}.png', parcels, f'{domain} | {crop}')
        print(f'BOUNDARY_AUDIT|domain={domain}|parcels={len(loader.dataset)}', flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/'parcels.csv', rows)
    aggregate = {}
    for row in rows:
        totals = aggregate.setdefault((row['domain'], row['crop'], row['method']), Counter())
        totals.update(parcels=1, two_waves=row['waves']==2, six_supported=row['six_supported'],
                      directions_measurable=row['directions_measurable'], directions_ok=row['directions_ok'],
                      peak_higher=row['peak_higher'])
    write_csv(args.out/'summary.csv', [dict(domain=d, crop=c, method=m, **counts)
                                      for (d, c, m), counts in sorted(aggregate.items())])


if __name__ == '__main__':
    main()
