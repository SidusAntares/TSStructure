"""Paired NDVI landmarks and target-adapter supervision in the PSE feature space."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from utils.soft_top50 import frozen_batchnorm_only


BANK_VERSION = 2
MIN_OBSERVATIONS = 2
WINDOW_RADIUS = 18
MAX_OBSERVATION_GAP = 35
MIN_RISE_DAYS = 21
MAX_RISE_DAYS = 110
MIN_PEAK_NDVI = .35
MIN_RISE_NDVI = .10
EPISODE_RESET_NDVI = .16
CALENDAR_TOLERANCE = (45, 35)  # Low and high centres, respectively.
MIN_CALIBRATION = 3
LANDMARK_WEIGHT = .08
COMPONENTS = {'peak': (0,), 'valley': (1,), 'change': (2,), 'peak_valley': (0, 1), 'control': ()}


@dataclass(frozen=True)
class Episode:
    high: tuple
    low: tuple
    days: tuple


def find_landmarks(dates, ndvi):
    """Find a robust local high and its earlier low using measured observations."""
    dates, ndvi = np.asarray(dates), np.asarray(ndvi)
    real = np.isfinite(ndvi) & np.isfinite(dates)
    dates, ndvi = dates[real], ndvi[real]
    days, order = np.unique(dates, return_inverse=True)
    if len(days) < 2 * MIN_OBSERVATIONS:
        return None
    ndvi = np.bincount(order, weights=ndvi) / np.bincount(order)
    groups = np.cumsum(np.r_[False, np.diff(days) > MAX_OBSERVATION_GAP])
    near = ((np.abs(days[:, None] - days) <= WINDOW_RADIUS) & (groups[:, None] == groups))
    count = near.sum(1)
    value = (near @ ndvi) / count
    first = np.argmax(near, axis=1)
    last = len(days) - 1 - np.argmax(near[:, ::-1], axis=1)
    supported = count >= MIN_OBSERVATIONS

    best = None
    for low in np.flatnonzero(supported):
        path = value[low:]
        # A sustained decline followed by recovery separates growth episodes.
        reset = np.maximum.accumulate(np.maximum.accumulate(path) - path) >= EPISODE_RESET_NDVI
        elapsed = days[low:] - days[low]
        feasible = (supported[low:] & ~reset & (groups[low:] == groups[low])
                    & (first[low:] > last[low]) & (elapsed >= MIN_RISE_DAYS)
                    & (elapsed <= MAX_RISE_DAYS) & (path >= MIN_PEAK_NDVI)
                    & (path - value[low] >= MIN_RISE_NDVI))
        for high in low + np.flatnonzero(feasible):
            key = (value[high], value[high] - value[low], -days[high], -days[low])
            if best is None or key > best[0]:
                best = (key, high, low)
    if best is None:
        return None
    _, high, low = best
    return Episode(tuple(days[near[high]].tolist()), tuple(days[near[low]].tolist()),
                   (float(days[low]), float(days[high])))


def selected_landmarks(episode, dates, selected):
    """Project the fixed full-view pair onto actual dates retained by the frozen selector."""
    if episode is None:
        return None
    kept = np.unique(np.asarray(dates)[selected])
    high, low = np.intersect1d(episode.high, kept), np.intersect1d(episode.low, kept)
    if min(len(high), len(low)) < MIN_OBSERVATIONS:
        return None
    return Episode(tuple(high.tolist()), tuple(low.tolist()), episode.days)


def short_membership(dates, neighborhoods, valid=None):
    """Return masks for visible original observations, with duplicate dates counted once."""
    dates = np.asarray(dates)
    valid = np.ones(dates.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    keep = np.flatnonzero(valid)
    first = np.unique(dates[keep], return_index=True)[1]
    unique = np.zeros(dates.shape, dtype=bool)
    unique[keep[first]] = True
    membership = tuple(np.isin(dates, days) & unique for days in neighborhoods)
    return membership if min(part.sum() for part in membership) >= MIN_OBSERVATIONS else None


def landmark_means(features, membership):
    weights = membership.to(features.dtype)
    return (weights @ features) / weights.sum(-1, keepdim=True)


@dataclass(frozen=True)
class Match:
    same: int
    rival: int
    costs: tuple
    component_costs: np.ndarray
    accepted: bool


class ReferenceBank:
    """Use one source parcel episode for each side of a joint H/L/D comparison."""

    def __init__(self, references, scale, calibration):
        self.parcels = np.array([r['parcel'] for r in references], dtype=np.int64)
        self.labels = np.array([r['label'] for r in references], dtype=np.int64)
        self.days = np.array([r['days'] for r in references], dtype=np.float32).reshape(-1, 2)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.features = np.array([[r['high'], r['low']] for r in references], dtype=np.float32)
        self.features = self.features.reshape(-1, 2, len(self.scale))
        self.calibration = calibration
        if (not np.isfinite(self.features).all() or not np.isfinite(self.days).all()
                or not np.isfinite(self.scale).all() or (self.scale <= 0).any()):
            raise ValueError('Landmark bank requires finite source descriptors and positive feature scales')

    @classmethod
    def fit(cls, references, width):
        pairs = np.asarray([[r['high'], r['low']] for r in references], dtype=np.float32)
        scale = np.maximum(pairs.reshape(-1, width).std(0), .05) if len(pairs) else np.ones(width)
        bank = cls(references, scale, {})
        by_class = defaultdict(list)
        for parcel, label, days, query in zip(bank.parcels, bank.labels, bank.days, bank.features):
            match = bank.match(label, days, query, exclude=parcel)
            if match is not None:
                same, rival = match.costs
                by_class[int(label)].append((same, rival - same))
        for label, pairs in by_class.items():
            if len(pairs) >= MIN_CALIBRATION:
                distances, gaps = np.asarray(pairs).T
                bank.calibration[str(label)] = dict(distance=float(np.quantile(distances, .90)),
                    gap=max(0., float(np.quantile(gaps, .20))), count=len(pairs))
        return bank

    def match(self, label, days, query, *, exclude=None):
        calendar = (np.abs(self.days - days) <= CALENDAR_TOLERANCE).all(1)
        if exclude is not None:
            calendar &= self.parcels != exclude
        refs = np.flatnonzero(calendar)
        same_label = self.labels[refs] == label
        if not (same_label.any() and (~same_label).any()):
            return None
        residual = (self.features[refs] - np.asarray(query, dtype=np.float32)) / self.scale
        hld = np.concatenate((residual, residual[:, :1] - residual[:, 1:]), axis=1)
        component = np.square(hld).mean(2)
        score = component.mean(1)
        same = np.where(same_label, score, np.inf).argmin()
        rival = np.where(~same_label, score, np.inf).argmin()
        a, b = float(score[same]), float(score[rival])
        threshold = self.calibration.get(str(int(label)))
        accepted = bool(threshold is not None and a <= threshold['distance']
                        and b > a and b-a >= threshold['gap'])
        return Match(int(refs[same]), int(refs[rival]), (a, b), component[[same, rival]], accepted)


class LandmarkAlignment:
    def __init__(self, config, splits):
        self.config = config
        self.arm = config.followup_landmark
        self.components = COMPONENTS[self.arm]
        path = Path(config.followup_landmark_bank)
        packet = json.loads(path.read_text(encoding='utf-8'))
        identity = (BANK_VERSION, config.source, config.target, list(config.classes),
                    config.structure_checkpoint_sha256)
        if tuple(packet[k] for k in ('version', 'source', 'target', 'classes', 'checkpoint_sha256')) != identity:
            raise ValueError('Landmark bank must match the source weights, class order and domain pair')
        self.bank = ReferenceBank(packet['references'], packet['scale'], packet['calibration'])
        self.threshold = packet['pseudo_threshold']
        with np.load(path.parent/packet['target_train_file'], allow_pickle=False) as cache:
            self.target = {key: cache[key] for key in ('parcels', 'high', 'low', 'selected', 'pseudo',
                           'confidence', 'same', 'rival', 'same_wins', 'eligible')}
        self.index = {int(parcel): i for i, parcel in enumerate(self.target['parcels'])}
        if not set(self.index) <= set(splits[config.target]['train']):
            raise ValueError('Landmark anchors must come from the target training split')
        if config.source in splits and not set(self.bank.parcels) <= set(splits[config.source]['train']):
            raise ValueError('Landmark references must come from the source training split')
        self.stats = defaultdict(Counter)
        self.batch_parcels = ()
        self.cohort = hashlib.sha256()

    def begin_epoch(self, epoch):
        self.stats.clear()
        self.cohort = hashlib.sha256()

    def prepare_target(self, parcels):
        self.batch_parcels = tuple(parcels)

    def loss(self, student, weak, strong, high, pseudo_labels, teacher_probs, target_info,
             shift, diagnostic_labels, step):
        zero = teacher_probs.new_zeros(())
        if len(self.batch_parcels) != len(high):
            raise ValueError('Pass weak-ordered target parcel IDs to prepare_target before landmark loss')
        pixels, pixel_mask, dates, extra = strong
        valid = pixel_mask.bool().any(-1)
        calendar, observed = dates.cpu().numpy(), valid.cpu().numpy()
        truth = diagnostic_labels.tolist() if diagnostic_labels is not None else [None] * len(high)
        live_labels = pseudo_labels.tolist()
        live_rows = {int(i): pos for pos, i in enumerate(high.nonzero(as_tuple=True)[0].tolist())}
        live_selection = None
        if target_info is not None:
            kept = (target_info['gate'][:, 0].detach().bool().gather(
                1, target_info['segments'].clamp_min(0)) & target_info['valid_time'].bool())
            live_selection = kept.cpu().numpy()
        augmented = getattr(self.config, 'with_shift_aug', False)
        weak_calendar = weak[2].cpu().numpy() if augmented else None
        use, membership, positives, rivals = [], [], [], []
        for row, parcel in enumerate(self.batch_parcels):
            idx = self.index[parcel]
            label = int(self.target['pseudo'][idx])
            stats = self.stats[label]
            stats['seen'] += 1
            if self.target['confidence'][idx] <= self.threshold:
                continue
            stats['teacher_high'] += 1
            if not self.target['selected'][idx]:
                continue
            stats['frozen_selected_pair'] += 1
            day = calendar[row]
            if augmented:
                # Recover a unique augmentation offset from the paired full observation calendar.
                measured = day[observed[row]]
                if not len(measured):
                    continue
                offsets = [delta for delta in np.unique(measured[0] - weak_calendar[row])
                           if np.isin(measured-delta, weak_calendar[row]).all()]
                if len(offsets) != 1:
                    continue
                day = day - offsets[0]
            masks = short_membership(day, (self.target['high'][idx], self.target['low'][idx]), observed[row])
            if masks is None:
                continue
            stats['short_pair'] += 1
            same, rival = int(self.target['same'][idx]), int(self.target['rival'][idx])
            if same < 0 or rival < 0:
                continue
            stats['comparable'] += 1
            stats['same_class_wins'] += self.target['same_wins'][idx]
            if not self.target['eligible'][idx]:
                continue
            stats['eligible'] += 1
            stats['pseudo_correct'] += label == truth[row]
            live = live_rows.get(row)
            if live is not None:
                stats['live_teacher_high'] += 1
                stats['live_teacher_agrees'] += label == live_labels[row]
                if live_selection is not None:
                    stats['live_selector_pair'] += min((m & live_selection[live]).sum() for m in masks) >= MIN_OBSERVATIONS
            for item in ([parcel, self.bank.parcels[same], self.bank.parcels[rival]], day[masks[0]], day[masks[1]]):
                self.cohort.update(np.asarray((len(item), *item), dtype='<i8').tobytes())
            use.append(row)
            membership.append(masks)
            positives.append(same)
            rivals.append(rival)
        if not use or not self.components:
            return zero
        if getattr(student, 'adapter', None) is None or not student.adapter_target_only:
            raise ValueError('Landmark alignment requires a target-only temporal adapter')
        raw = self.spatial(student.spatial_encoder, pixels[use], pixel_mask[use],
                           None if extra is None else extra[use], valid[use])
        features = student.adapt_features(raw, dates[use], valid[use], domain='target')
        masks = torch.as_tensor(np.asarray(membership), device=features.device)
        means = landmark_means(features, masks)
        scale = torch.as_tensor(self.bank.scale, device=features.device, dtype=features.dtype)

        def cost(indices):
            refs = torch.as_tensor(self.bank.features[indices], device=features.device, dtype=features.dtype)
            residual = (means - refs) / scale
            high_low_change = torch.cat((residual, residual[:, :1] - residual[:, 1:]), dim=1)
            return high_low_change[:, self.components].square().mean(-1)

        same, rival = cost(positives), cost(rivals)
        return LANDMARK_WEIGHT * (same + .5 * (same-rival+.05).clamp_min(0.)).mean()

    @staticmethod
    @torch.no_grad()
    def spatial(encoder, pixels, mask, extra, valid):
        with frozen_batchnorm_only(encoder):
            if bool(valid.all()):
                return encoder(pixels, mask, extra)
            observed_extra = None if extra is None else extra[:, None].expand(-1, valid.size(1), -1)[valid]
            observed = encoder(pixels[valid][:, None], mask[valid][:, None], observed_extra)
            raw = observed.new_zeros((*valid.shape, observed.size(-1)))
            raw[valid] = observed[:, 0]
            return raw

    def end_epoch(self, epoch):
        path = Path(self.config.fold_dir)/'landmark_alignment.jsonl'
        fields = ('seen', 'teacher_high', 'frozen_selected_pair', 'short_pair', 'comparable',
                  'same_class_wins', 'eligible', 'pseudo_correct', 'live_teacher_high',
                  'live_teacher_agrees', 'live_selector_pair')
        classes = {str(i): {name: int(self.stats[i][name]) for name in fields}
                   for i in range(len(self.config.classes))}
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(arm=self.arm, epoch=epoch, classes=classes,
                                         cohort_sha256=self.cohort.hexdigest())) + '\n')
