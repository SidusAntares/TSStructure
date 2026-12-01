"""Fixed network cuts with optional RBF-PELT cuts confined to the flanks."""

import json
from pathlib import Path

import numpy as np

from utils.segment_structure import _pelt_boundaries
from utils.structured_phenology import calendar_cuts


def refine_flanks(dates, features, network_cuts, *, penalty=.8, min_size=3):
    """Return only new cuts, with each PELT fit bounded by a network phase."""
    if not network_cuts:
        return ()
    dates = np.asarray(dates)
    cuts = np.searchsorted(dates, network_cuts, side='right')
    edges = np.r_[0, cuts, len(dates)]
    added = []
    for phase, (left, right) in enumerate(zip(edges, edges[1:])):
        if phase % 3 != 1 and right - left >= 2 * min_size:
            local = _pelt_boundaries(features[left:right], penalty, min_size)
            added.extend(calendar_cuts(dates, [left + i for i in local[1:-1]]))
    return tuple(added)


def role_cut_agreement(first, second, tolerance=7.):
    """Match rise-to-crest, crest-to-fall and inter-peak cuts separately."""
    count, distance = 0, 0.
    for role in range(3):
        a, b = first[role::3], second[role::3]
        # Maximize valid matches, then minimize day error among equally large matchings.
        rows = [[(0, 0.) for _ in range(len(b) + 1)] for _ in range(len(a) + 1)]
        for i, left in enumerate(a, 1):
            for j, right in enumerate(b, 1):
                candidates = [rows[i-1][j], rows[i][j-1]]
                error = abs(left - right)
                if error <= tolerance:
                    n, cost = rows[i-1][j-1]
                    candidates.append((n+1, cost-error))
                rows[i][j] = max(candidates)
        n, cost = rows[-1][-1]
        count, distance = count + n, distance - cost
    return count, distance


def selected_cuts(record, use_pelt):
    return sorted(record['network'] + (record['pelt'] if use_pelt else []))


class StructuredPhenologyCalendar:
    def __init__(self, config, splits):
        self.use_pelt = config.structured_pelt
        payload = json.loads(Path(config.structured_calendar).read_text(encoding='utf-8'))
        expected = dict(source=config.source, source_sha256=config.original_source_checkpoint_sha256,
                        detector_epoch=10, pelt_penalty=config.pelt_penalty,
                        pelt_min_size=config.pelt_min_size, pelt_penalty_mode=config.pelt_penalty_mode)
        if any(payload.get(key) != value for key, value in expected.items()):
            raise ValueError('Structured calendar does not match the source checkpoint or PELT protocol')
        self.records, self.cuts, self.summary = {}, {}, {}
        for split in ('train', 'test'):
            records = {int(k): v for k, v in payload['records'][split].items()}
            if records.keys() != set(splits[config.source][split]):
                raise ValueError(f'Structured calendar and source {split} parcel splits differ')
            for parcel, record in records.items():
                cuts = selected_cuts(record, self.use_pelt)
                if record['network'] and len(record['network']) % 3 != 2:
                    raise ValueError(f'Invalid network phase count for parcel {parcel}')
                if (record['pelt'] and not record['network']
                        or np.any(np.searchsorted(record['network'], record['pelt'], side='right') % 3 == 1)):
                    raise ValueError(f'PELT cuts must lie on a network flank for parcel {parcel}')
                if not np.isfinite(cuts).all() or len(cuts) != len(set(cuts)):
                    raise ValueError(f'Invalid or overlapping structured cuts for parcel {parcel}')
                self.cuts[parcel] = cuts
            self.records[split] = records
            self.summary[split] = dict(parcels=len(records), pelt_enabled=self.use_pelt,
                empty_network=sum(not row['network'] for row in records.values()),
                network_cuts=sum(len(row['network']) for row in records.values()),
                pelt_cuts=sum(len(row['pelt']) for row in records.values()) if self.use_pelt else 0)

    def labels(self, parcels, dates, valid):
        from utils.source_segment_refinement import calendar_batch

        return calendar_batch(dates, valid, [self.cuts[parcel] for parcel in parcels.tolist()])
