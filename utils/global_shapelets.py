"""Shape-only source prototypes with class-conditional calendar modes."""

from collections import defaultdict

import numpy as np

from utils.source_segment_refinement import dtw, region, representative_member


def nearest_medoid(shape, clusters, limit):
    n = len(shape)
    candidates = [p for length, group in clusters.items()
                  if max(n, length) <= 2 * min(n, length) for p in group]
    if not candidates:
        return None
    envelopes = np.asarray([p['envelope'] for p in candidates])
    below = np.maximum(envelopes[:, 0, None, :] - shape, 0.)
    above = np.maximum(shape - envelopes[:, 1, None, :], 0.)
    # Every input observation appears in the DTW path, which has at most n+m-1 steps.
    lengths = np.asarray([n + len(p['shape']) - 1 for p in candidates])
    lower = np.sqrt(((below**2 + above**2).mean(-1)).sum(-1) / lengths)
    best, cluster = limit, None
    for index in np.argsort(lower, kind='stable'):
        if lower[index] > best + 1e-6:
            break
        candidate = candidates[index]
        distance = dtw(shape, candidate['shape'])
        if distance <= limit and (cluster is None or (distance, candidate['id']) < (best, cluster['id'])):
            best, cluster = distance, candidate
            if best == 0.:
                break
    return cluster


def calendar_modes(members):
    """Group start/end dates near an observed interval, retaining recurring windows."""
    groups = []
    for member in sorted(members, key=lambda m: (sum(m['bounds']), m['bounds'])):
        bounds = np.asarray(member['bounds'])
        nearby = [(np.abs(bounds - anchor).sum(), i)
                  for i, (anchor, _) in enumerate(groups)
                  if np.abs(bounds - anchor).max() <= 21]
        if nearby:
            groups[min(nearby)[1]][1].append(member)
        else:
            groups.append((bounds, [member]))
    return [group for _, group in groups]


def class_statistics(members, eligible_dates):
    modes = []
    for index, group in enumerate(calendar_modes(members)):
        intervals = np.asarray([m['bounds'] for m in group])
        bounds = np.quantile(intervals, [.1, .5, .9], axis=0).T
        left, right = bounds[:, 1]
        eligible = {parcel for parcel, dates in eligible_dates.items()
                    if np.count_nonzero((dates >= left) & (dates <= right)) >= 3}
        supporting = {m['parcel'] for m in group}
        modes.append(dict(mode=index, region=region(left, right), bounds=bounds.tolist(),
                          duration=np.quantile(intervals[:, 1] - intervals[:, 0], [.1, .5, .9]).tolist(),
                          mode_frequency=len(supporting)/len(eligible_dates),
                          eligible=len(eligible), supporting=sorted(supporting)))
    supporting = {m['parcel'] for m in members}
    return dict(frequency=len(supporting)/len(eligible_dates), reference_parcels=len(eligible_dates),
                supporting=sorted(supporting), modes=modes)


def cluster_global_shapelets(records, eligible_dates, previous, settings, seed, *, with_radius=False,
                             assignments=None):
    """Update shared medoids and derive the class-specific matching candidates."""
    clusters = defaultdict(list)

    def add_cluster(cluster_id, shape):
        cluster = dict(id=cluster_id, shape=shape, members=[],
                       envelope=np.stack((shape.min(0), shape.max(0))))
        clusters[len(shape)].append(cluster)
        return cluster

    for p in previous:
        add_cluster(p['id'], p['shape'])
    next_id = max((p['id'] for p in previous), default=-1) + 1
    records = [(label, member) for label in sorted(records) for member in records[label]]
    for i in np.random.default_rng(seed).permutation(len(records)):
        label, member = records[i]
        shape = member['shape']
        cluster = nearest_medoid(shape, clusters, settings['dtw_limit'])
        if cluster is None:
            cluster = add_cluster(next_id, shape)
            next_id += 1
        cluster['members'].append(dict(member, label=label))

    library = []
    ranked = defaultdict(list)
    for cluster in sorted((p for group in clusters.values() for p in group), key=lambda p: p['id']):
        by_class = defaultdict(list)
        for member in cluster['members']:
            by_class[member['label']].append(member)
        minimum = settings['min_support_count']
        if not any(len({m['parcel'] for m in group}) >= minimum for group in by_class.values()):
            continue
        stats = {y: class_statistics(group, eligible_dates[y])
                 for y, group in sorted(by_class.items())}
        active = [(y, mode) for y, stat in stats.items() if stat['frequency'] >= settings['min_support']
                  for mode in stat['modes'] if len(mode['supporting']) >= minimum]
        if not active:
            continue
        medoid = representative_member(cluster['members'])
        prototype = dict(id=cluster['id'], shape=medoid['shape'], medoid_parcel=medoid['parcel'],
                         medoid_label=medoid['label'], medoid_bounds=medoid['bounds'], class_stats=stats)
        if 'dates' in medoid:
            prototype.update(dates=medoid['dates'], features=medoid['features'])
        library.append(prototype)
        for y, mode in active:
            candidate = dict(mode, id=prototype['id'], shape=prototype['shape'], frequency=stats[y]['frequency'])
            if with_radius:
                members = calendar_modes(by_class[y])[mode['mode']]
                indices = np.linspace(0, len(members)-1, min(32, len(members)), dtype=int)
                candidate['radius'] = float(np.quantile(
                    [dtw(members[i]['shape'], prototype['shape']) for i in indices], .9))
            ranked[y, mode['region']].append(candidate)

    classes = {y: [] for y in eligible_dates}
    for (y, _), modes in sorted(ranked.items()):
        # Apply TopK to distinct prototypes within each class and region.
        modes.sort(key=lambda p: (-p['frequency'], -p['mode_frequency'], p['id'], p['mode']))
        chosen = list(dict.fromkeys(p['id'] for p in modes))[:settings['top_k']]
        classes[y].extend(p for p in modes if p['id'] in chosen)
    if assignments is not None:
        active_keys = {(y, mode['id'], mode['mode']) for y, modes in classes.items() for mode in modes}
        for cluster in (p for group in clusters.values() for p in group):
            by_class = defaultdict(list)
            for member in cluster['members']:
                by_class[member['label']].append(member)
            for y, members in by_class.items():
                for index, group in enumerate(calendar_modes(members)):
                    if (y, cluster['id'], index) in active_keys:
                        for member in group:
                            assignments[y, member['parcel'], member['segment']] = (cluster['id'], index)
    return library, classes
