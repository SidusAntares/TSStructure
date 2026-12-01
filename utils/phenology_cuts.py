"""Fixed instance cuts from complete PSE and NDVI observations."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
from statistics import quantiles

from analysis.phenology_explanation import (
    MIN_PEAK_SPACING, ROLES, detect_cycles, find_cycle, ndvi_profiles, peak_indexes,
)


RECOVERY_PROMINENCE = .03
REFERENCE_MIN_SUPPORT = 10
PEAK_SLACK_DAYS = 7
DURATION_SLACK_DAYS = 14
CUT_SLACK_DAYS = 7


def fit_library(records):
    """Fit per-crop time ranges from supported, chronologically paired events."""
    counts = Counter()
    groups = defaultdict(list)
    for crop, cycles in records:
        counts[crop] += 1
        if len(cycles) == 2:
            for slot, cycle in enumerate(cycles, 1):
                if cycle.quality == 'supported':
                    groups[crop, slot].append(cycle)
    library = defaultdict(list)
    for (crop, slot), cycles in sorted(groups.items()):
        if len(cycles) < REFERENCE_MIN_SUPPORT:
            continue
        ranges = {}
        for key, values in (
            ('peak', [c.peak for c in cycles]),
            ('rise', [c.peak - c.start for c in cycles]),
            ('fall', [c.end - c.peak for c in cycles]),
        ):
            q = quantiles(values, n=10, method='inclusive')
            ranges[key] = [q[0], q[-1]]
        library[crop].append(dict(slot=slot, support=len(cycles),
                                  frequency=len(cycles) / counts[crop], **ranges))
    return dict(library)


def peak_window(mode):
    left, right = mode['peak']
    return left - PEAK_SLACK_DAYS, right + PEAK_SLACK_DAYS


def recover_cycles(dates, ndvi, detected, library):
    """Recover a missing role from date-compatible modes without a parcel label."""
    if len(detected) == 2:
        return list(enumerate(detected, 1)), []
    known = detected[0] if detected else None
    if not dates or not library:
        return [(0, known)] if known else [], []

    profiles = [(days, raw, level, tuple(peak_indexes(days, raw, level)))
                for days, raw, level in ndvi_profiles(dates, ndvi)]

    @lru_cache(maxsize=None)
    def local_candidates(window, rise, fall, search_left, search_right):
        peak_left, peak_right = window
        found = []
        for days, raw, level, peaks in profiles:
            left = bisect_left(days, search_left)
            right = bisect_right(days, search_right) - 1
            for peak in peaks:
                day = days[peak]
                if not peak_left <= day <= peak_right or not left < peak < right:
                    continue
                if known and abs(known.peak - day) < MIN_PEAK_SPACING:
                    continue
                cycle = find_cycle(days, raw, level, peak, left, right,
                                   min_prominence=RECOVERY_PROMINENCE, rise=rise, fall=fall)
                if cycle:
                    found.append(cycle._replace(quality='prior_' + cycle.quality))
        return tuple(found)

    best = None
    for modes in library.values():
        anchors = ([mode for mode in modes if peak_window(mode)[0] <= known.peak <= peak_window(mode)[1]]
                   if known else [None])
        for anchor in anchors:
            anchored_slot = anchor['slot'] if anchor else None
            candidates = {anchored_slot: (known,)} if anchor else {}
            expected = {}
            for mode in modes:
                slot = mode['slot']
                if slot == anchored_slot:
                    continue
                window = peak_window(mode)
                left = known.end if anchor and slot > anchored_slot else dates[0]
                right = known.start if anchor and slot < anchored_slot else dates[-1]
                if max(left, window[0]) > min(right, window[1]):
                    continue
                expected[slot] = (slot, *window)
                rise, fall = (tuple((max(20, bounds[0] - DURATION_SLACK_DAYS),
                                     min(120, bounds[1] + DURATION_SLACK_DAYS)))
                              for bounds in (mode['rise'], mode['fall']))
                candidates[slot] = local_candidates(window, rise, fall, left, right)
            earlier, later = candidates.get(1, ()), candidates.get(2, ())
            options = [[(1, a), (2, b)] for a in earlier for b in later
                       if a.end <= b.start and b.peak - a.peak >= MIN_PEAK_SPACING]
            if anchor:
                options.append([(anchored_slot, known)])
            else:
                options.extend([(slot, cycle)] for slot, items in candidates.items() for cycle in items)
                options.append([])
            for chosen in options:
                slots = {slot for slot, _ in chosen}
                missing = [value for slot, value in expected.items() if slot not in slots]
                anchor_distance = abs(known.peak - sum(anchor['peak']) / 2) if anchor else 0.
                score = (len(chosen), sum(c.prominence for _, c in chosen), -anchor_distance,
                         sum(mode['frequency'] for mode in modes))
                if best is None or score > best[0]:
                    best = score, chosen, missing
    if best is None:
        return [(0, known)] if known else [], []
    return best[1], best[2]


def build_calendar(days, pelt, cycles, expected, min_size):
    """Replace PELT cuts inside legal, nonoverlapping role windows."""
    gaps = {i: (days[i - 1] + days[i]) / 2 for i in range(1, len(days))
            if days[i - 1] < days[i]}
    original = {bisect_right(days, cut) for cut in pelt} & gaps.keys()
    cuts, roles = set(original), []
    windows = []
    for k, (slot, cycle) in enumerate(cycles):
        start, peak, end = cycle.bounds
        right = bisect_right(days, end)
        if k + 1 < len(cycles):
            right = min(right, bisect_left(days, cycles[k + 1][1].start))
        edges = [bisect_left(days, start), bisect_left(days, (start + peak) / 2),
                 bisect_left(days, (peak + end) / 2), right]
        for role, a, b in zip(ROLES, edges, edges[1:]):
            if b - a >= min_size:
                windows.append((slot, cycle.quality, role, a, b))
    available = {0, len(days), *gaps}
    boundary_dates = {0: days[0], len(days): days[-1], **gaps}
    for slot, quality, role, a, b in windows:
        if a not in available or b not in available:
            continue
        lo = max([0, *(cut for cut in cuts if cut <= a)])
        hi = min([len(days), *(cut for cut in cuts if cut >= b)])
        # Reuse a nearby original boundary if the exact edge would leave a short fragment.
        left = lo if a - lo < min_size and boundary_dates[a] - boundary_dates[lo] <= CUT_SLACK_DAYS else a
        right = hi if hi - b < min_size and boundary_dates[hi] - boundary_dates[b] <= CUT_SLACK_DAYS else b
        # Snapping must preserve the boundaries of all the other evidenced roles.
        if any(c < a and d > left or c < right and d > b for _, _, _, c, d in windows
               if (c, d) != (a, b)):
            left, right = a, b
        candidate = {cut for cut in cuts if not left < cut < right}
        candidate.update({left, right} & gaps.keys())
        boundaries = [0, *sorted(candidate), len(days)]
        if any(d - c < min_size for c, d in zip(boundaries, boundaries[1:])):
            continue
        cuts = candidate
        roles.append(dict(slot=slot, quality=quality, role=role,
                          start=boundary_dates[left], end=boundary_dates[right]))

    def to_dates(indices):
        return [gaps[i] for i in sorted(indices)]

    return dict(pelt=to_dates(original), cuts=to_dates(cuts),
                added=to_dates(cuts - original), removed=to_dates(original - cuts),
                cycles=[dict(slot=slot, **cycle._asdict()) for slot, cycle in cycles],
                expected=expected, roles=roles)


class SourcePhenologyCalendar:
    def __init__(self, config):
        self.config = config
        self.cuts = {}
        self.library = {}
        self.summary = {}

    def labels(self, parcels, dates, valid):
        from utils.source_segment_refinement import calendar_batch

        return calendar_batch(dates, valid, [self.cuts[parcel] for parcel in parcels.tolist()])

    def prepare(self, model, loader, *, fit):
        import torch
        from utils.followup_segmentation import encode_observations, pelt_labels
        from utils.segment_event_uda import observed_ndvi
        from utils.segment_training import sample_to_device
        from utils.source_segment_refinement import calendar_cuts

        source, cfg = model.spatial_encoder, self.config
        source.eval()
        rows = []
        split = 'train' if fit else 'test'
        print(f'PHENOLOGY_REFERENCE_START|split={split}|parcels={len(loader.dataset)}', flush=True)
        with torch.no_grad():
            for i, sample in enumerate(loader):
                inputs = sample_to_device(sample, cfg.device)
                pixels, mask, dates, _ = inputs
                valid = mask.bool().any(-1).cpu()
                features = encode_observations(source, inputs).cpu()
                labels = pelt_labels(features, valid, cfg).numpy()
                values = observed_ndvi(pixels, mask).cpu().numpy()
                for parcel, crop, real, day, ndvi, segments in zip(
                    sample['parcel_index'].tolist(), sample['label'].tolist(), valid.numpy(),
                    dates.cpu().numpy(), values, labels,
                ):
                    day, ndvi = day[real], ndvi[real]
                    cycles = detect_cycles(day.tolist(), ndvi.tolist())
                    rows.append((parcel, cfg.classes[crop], day, ndvi, calendar_cuts(day, segments[real]), cycles))
                if (i + 1) % 100 == 0:
                    print(f'PHENOLOGY_REFERENCE_PROGRESS|split={split}|batches={i+1}/{len(loader)}', flush=True)
        if fit:
            self.library = fit_library((crop, cycles) for _, crop, _, _, _, cycles in rows)
        counts = defaultdict(Counter)
        test_records = {}
        for parcel, crop, dates, ndvi, pelt, detected in rows:
            days = dates.tolist()
            cycles, expected = recover_cycles(days, ndvi.tolist(), detected, self.library)
            record = build_calendar(days, pelt.tolist(), cycles, expected, cfg.pelt_min_size)
            self.cuts[parcel] = record['cuts']
            totals = counts[crop]
            totals.update(parcels=1, changed=bool(record['added'] or record['removed']),
                          added=len(record['added']), removed=len(record['removed']),
                          prior_weak_cycles=sum(c.quality == 'prior_weak' for _, c in cycles),
                          prior_supported_cycles=sum(c.quality == 'prior_supported' for _, c in cycles),
                          unresolved_windows=len(expected), roles=len(record['roles']))
            if not fit:
                test_records[parcel] = record
        self.summary[split] = {crop: dict(values) for crop, values in sorted(counts.items())}
        print('PHENOLOGY_REFERENCE|' + json.dumps(dict(
            split=split, parcels=len(rows), library_classes=len(self.library),
            changed=sum(c['changed'] for c in counts.values()),
            removed=sum(c['removed'] for c in counts.values()),
            prior_weak_cycles=sum(c['prior_weak_cycles'] for c in counts.values()),
        )), flush=True)
        if not fit:
            payload = dict(library=self.library, summary=self.summary, test_records=test_records,
                           recovery_prominence=RECOVERY_PROMINENCE, minimum_support=REFERENCE_MIN_SUPPORT)
            dest = Path(cfg.output_dir) / 'phenology_calendar.json'
            temp = dest.with_suffix('.tmp')
            temp.write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')
            temp.replace(dest)
