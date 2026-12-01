"""Source-training catalog and cached cross-domain window matching."""

from collections import Counter, defaultdict
from copy import copy
from itertools import combinations

import numpy as np
import torch

from analysis.combination_shapelet import view
from analysis.shapelet_prior_core import best_assignment, support_record
from utils.global_shapelets import cluster_global_shapelets
from utils.segment_combinations import CombinationProbe
from utils.segment_training import sample_to_device
from utils.source_segment_refinement import SETTINGS, dtw, project


def mask_logits(probe, sample, masks, valid):
    item = copy(probe)
    item.scores = probe.scores[sample:sample+1]
    item.values = probe.values[sample:sample+1]
    tensor = torch.zeros((1, len(masks), valid.numel()), dtype=torch.bool, device=valid.device)
    tensor[0, :, valid] = torch.as_tensor(np.asarray(masks), device=valid.device)
    return item.logits(tensor, tensor.any(-1))[0].cpu().numpy()


def verified_source_mask(probe, i, valid, segments, kept, label):
    """Bounded, matched-budget source-only alternative with verified joint margin."""
    atoms = np.arange(segments.max()+1)[:, None] == segments
    original = kept[segments]
    n = len(segments)

    def margins(masks):
        l = mask_logits(probe, i, masks, valid)
        return l[:, label] - np.delete(l, label, axis=1).max(1)

    anchor, *single = margins([original, *atoms])
    top = sorted(range(len(atoms)), key=lambda k: (-single[k], k))[:6]
    choices = sorted({*top, 0, len(atoms)-1})
    masks, keys = [], []
    count = int(original.sum())
    for size in (2, 3):
        for indices in combinations(choices, size):
            mask = atoms[list(indices)].any(0)
            if abs(mask.sum()-count) <= max(2, .10*n) and not np.array_equal(mask, original):
                masks.append(mask)
                keys.append(indices)
    best, selected = max(0., float(anchor)), kept
    for margin, indices in zip(margins(masks) if masks else (), keys):
        if margin > best + 1e-6 and margin > max(single[k] for k in indices) + 1e-6:
            best = float(margin)
            selected = np.isin(np.arange(len(kept)), indices)
    return selected


@torch.no_grad()
def build_catalog(model, selector, config, loader, *, source_choice='selector_source', include_witnesses=False):
    panel = []
    source_choices = defaultdict(Counter)
    for sample in loader:
        inputs = sample_to_device(sample, config.device)
        _, _, info = view(model, selector, inputs, config, 'source')
        probe = (CombinationProbe(model, info['features'], inputs[2], info['valid_time'])
                 if source_choice == 'margin_source' else None)
        for i, (parcel, label) in enumerate(zip(sample['parcel_index'].tolist(), sample['label'].tolist())):
            valid = info['valid_time'][i]
            dates = inputs[2][i, valid].cpu().numpy()
            features = info['features'][i, valid].cpu().numpy()
            segments = info['segments'][i, valid].cpu().numpy()
            kept = info['gate'][i, 0].cpu().numpy()
            selected = (verified_source_mask(probe, i, valid, segments, kept, label)
                        if probe is not None else kept)
            source_choices[label]['parcels'] += 1
            source_choices[label]['replaced'] += not np.array_equal(selected, kept)
            source_choices[label]['selected_components'] += int(selected.sum())
            panel.append((parcel, label, dates, features, segments, selected))
    if not panel:
        raise ValueError('No source training parcels for the prior study')
    matrix = np.concatenate([entry[3][::4] for entry in panel])
    mean = matrix.mean(0)
    _, singular, basis = np.linalg.svd(matrix-mean, full_matrices=False)
    dim = SETTINGS['projection_dim']
    projection = dict(mean=mean, basis=basis[:dim],
                      scale=np.maximum(singular[:dim]/np.sqrt(len(matrix)), .01))
    records, dates_by_class, selections = defaultdict(list), defaultdict(dict), defaultdict(list)
    for parcel, label, dates, features, segments, kept in panel:
        dates_by_class[label][parcel] = dates
        curve = project(features, projection)
        for segment in np.flatnonzero(kept):
            points = np.flatnonzero(segments == segment)
            if len(np.unique(dates[points])) < 3:
                continue
            first, last = int(dates[points[0]]), int(dates[points[-1]])
            records[label].append(dict(parcel=parcel, segment=int(segment), shape=curve[points],
                                       bounds=[first, last]))
            selections[label, parcel].append((int(segment), first))
    assignments = {}
    settings = dict(SETTINGS, min_support=0., top_k=None)
    global_prototypes, by_class = cluster_global_shapelets(
        records, dates_by_class, [], settings, config.seed, assignments=assignments)
    modes = {label: {(p['id'], p['mode']): p for p in entries} for label, entries in by_class.items()}
    ordered_signatures = defaultdict(lambda: defaultdict(dict))
    witnesses = defaultdict(dict)
    for (label, parcel), parts in selections.items():
        keys = [(assignments[label, parcel, segment], day, segment) for segment, day in parts
                if (label, parcel, segment) in assignments]
        for count in range(1, min(3, len(keys)) + 1):
            for combo in combinations(keys, count):
                signature, starts, segments = zip(*combo)
                ordered_signatures[label][signature].setdefault(parcel, np.diff(starts))
                if include_witnesses:
                    witnesses[label, signature].setdefault(parcel, segments)
    patterns = {}
    for label, choices in modes.items():
        old_top_by_region = defaultdict(set)
        for p in by_class[label]:
            active = old_top_by_region[p['region']]
            if p['frequency'] >= SETTINGS['min_support'] and len(active) < SETTINGS['top_k']:
                active.add(p['id'])
        inventory = []
        for keys, observations in ordered_signatures[label].items():
            bounds = [(choices[key]['bounds'][0][1], choices[key]['bounds'][1][1]) for key in keys]
            support = support_record(dates_by_class[label], observations, bounds)
            lo, hi = np.quantile(list(observations.values()), [.1, .9], axis=0)
            existing_modes = all(key[0] in old_top_by_region[choices[key]['region']] for key in keys)
            legacy = ('component_filter' if not existing_modes else
                      'low_support_n' if support['support'] < SETTINGS['min_support_count'] else
                      'below_20pct' if len(keys) > 1 and support['support_rate'] < SETTINGS['min_support'] else
                      'eligible')
            inventory.append(dict(id=f'{label}:' + '+'.join(f'{p}.{m}' for p, m in keys), keys=keys,
                                  parts=len(keys), bounds=bounds, gap_bounds=list(zip(lo-28., hi+28.)),
                                  supporting_ids=sorted(observations), legacy=legacy, **support))
        surviving = sorted((row for row in inventory if row['legacy'] == 'eligible' and row['parts'] > 1),
                           key=lambda row: (-row['support_rate'], row['keys']))
        for row in surviving[12:]:
            row['legacy'] = 'top12_cap'
        patterns[label] = sorted(inventory, key=lambda entry: (entry['parts'], -entry['support'], entry['id']))
    evaluated = {y: [p for p in group if p['support'] >= SETTINGS['min_support_count']]
                 for y, group in patterns.items()}
    bank = dict(projection=projection, modes=modes, patterns=patterns, evaluated=evaluated,
                global_prototypes=global_prototypes, source_choices=source_choices)
    if include_witnesses:
        bank.update(witnesses=dict(witnesses), panel={row[0]: row for row in panel})
    return bank


class WindowMatcher:
    def __init__(self, dates, projected, catalog):
        self.day, self.projected, self.catalog = dates, projected, catalog
        self.distance_cache, self.options_cache = {}, {}

    def options(self, label, key, windows, *, rival=False):
        identity = (label, key, windows, rival)
        if identity in self.options_cache:
            return self.options_cache[identity]
        p = self.catalog['modes'][label][key]
        (lo_a, _, hi_a), (lo_b, _, hi_b) = p['bounds']
        lo_d, _, hi_d = p['duration']
        result = []
        for a, b in windows:
            start, stop = self.day[a], self.day[b-1]
            if not (lo_a-21 <= start <= hi_a+21 and lo_b-21 <= stop <= hi_b+21
                    and lo_d-21 <= stop-start <= hi_d+21):
                continue
            index = (key[0], a, b)
            if index not in self.distance_cache:
                self.distance_cache[index] = dtw(self.projected[a:b], p['shape'])
            distance = self.distance_cache[index]
            if np.isfinite(distance) and (rival or distance <= SETTINGS['dtw_limit']):
                result.append((distance, a, b))
        self.options_cache[identity] = tuple(sorted(result)[:6])
        return self.options_cache[identity]

    def match(self, label, pattern, windows, budget):
        choices = [self.options(label, key, windows) for key in pattern['keys']]
        return best_assignment(choices, self.day, pattern['gap_bounds'], budget)

    def rivals(self, labels, windows, *, details=False):
        """Compare negatives on identical observations and component counts."""
        scores = []
        for label in labels:
            modes = self.catalog['modes'].get(label, {})
            if not modes:
                continue
            same_size = []
            for pattern in self.catalog['evaluated'].get(label, ()):
                if pattern['parts'] != len(windows):
                    continue
                choices = [self.options(label, key, (window,), rival=True)
                           for key, window in zip(pattern['keys'], windows)]
                match = best_assignment(choices, self.day, pattern['gap_bounds'],
                                        sum(b-a for a, b in windows))
                if match:
                    same_size.append((match[0], tuple(pattern['keys'])))
            if same_size:
                cost, keys = min(same_size)
                scores.append((cost, label, 'observed_pattern', keys))
                continue
            components = [min(((match[0], key) for key in modes
                               for match in self.options(label, key, (window,), rival=True)), default=(np.inf, None))
                          for window in windows]
            distances = [score for score, _ in components]
            if components and np.isfinite(distances).all():
                keys = tuple(key for _, key in components)
                scores.append((float(np.mean(distances)), label, 'component_reference', keys))
        result = min(scores, default=(None, None, None, None))
        return result if details else result[:3]
