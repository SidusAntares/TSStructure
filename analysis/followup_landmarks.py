"""Fit source landmark references and audit their coverage in full and UDA-length views."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch

from analysis.combination_shapelet import load_model, write_json
from analysis.segment_event_uda_report import read, write
from utils import followup_landmarks as landmarks
from utils.segment_event_uda import observed_ndvi
from utils.segment_structure import structure_forward
from utils.segment_training import sample_to_device, seed_all


@dataclass(frozen=True)
class FrozenParcel:
    parcel: int
    dates: np.ndarray
    retained: np.ndarray
    features: np.ndarray
    candidate: Optional[landmarks.Episode]
    selected: Optional[landmarks.Episode]
    label: Optional[int] = None
    pseudo: Optional[int] = None
    confidence: float = 0.

    def means(self):
        nearby = landmarks.short_membership(self.dates, (self.selected.high, self.selected.low))
        return np.array([self.features[mask].mean(0) for mask in nearby], dtype=np.float32)


class FixedPixels:
    def __init__(self, count, seed, *, with_labels):
        from transforms import Normalize, ToTensor
        self.count, self.seed, self.with_labels = count, seed, with_labels
        self.normalize, self.to_tensor = Normalize(), ToTensor()

    def __call__(self, sample):
        pixels = sample['pixels']
        length = min(pixels.shape[-1], self.count)
        if length < pixels.shape[-1]:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, sample['parcel_index']]))
            pixels = pixels[..., rng.choice(pixels.shape[-1], length, replace=False)]
        sample['pixels'] = np.pad(pixels, ((0, 0), (0, 0), (0, self.count-length)))
        valid = (np.arange(self.count) < length).astype(np.float32)
        sample['valid_pixels'] = np.broadcast_to(valid, (len(pixels), self.count)).copy()
        sample = self.to_tensor(self.normalize(sample))
        if not self.with_labels:
            del sample['label']
        return sample


def panel(config, domain, ids, limit=None, *, with_labels=True):
    from dataset import PixelSetData
    from torch.utils.data import DataLoader, Subset

    dataset = PixelSetData(config.data_root, domain, config.classes,
        transform=FixedPixels(config.num_pixels, config.seed, with_labels=with_labels), indices=ids,
        closed_set=config.closed_set, combine_spring_and_winter=config.combine_spring_and_winter)
    if limit is not None:
        rng = np.random.default_rng(config.seed)
        labels = dataset.get_labels()
        indices = sorted(int(i) for y in np.unique(labels)
                         for i in rng.permutation(np.flatnonzero(labels == y))[:limit])
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, num_workers=config.num_workers, batch_size=min(config.batch_size, 16))


@torch.no_grad()
def frozen_views(model, selector, config, loader, domain, *, shift=0, predict=False):
    for sample in loader:
        pixels, mask, dates, extra = sample_to_device(sample, config.device)
        _, _, info = structure_forward(model, selector, pixels, mask, dates, extra,
            variant='inshape', deterministic=True, full_loss=False, domain=domain,
            penalty=config.pelt_penalty, min_size=config.pelt_min_size, penalty_mode=config.pelt_penalty_mode,
            combination_uda=config.combination_uda)
        valid = info['valid_time']
        retained = info['gate'][:, 0].gather(1, info['segments'].clamp_min(0)).bool() & valid
        ndvi = observed_ndvi(pixels, mask)
        features = info['raw_features']
        confidence, pseudo = None, None
        if predict:
            teacher_features = model.adapt_features(features, dates + shift, valid, domain='target')
            logits = model.decoder(model.temporal_encoder(teacher_features, dates + shift, valid_time=valid))
            confidence, pseudo = (x.tolist() for x in logits.softmax(1).max(1))
        arrays = (tensor.cpu().numpy() for tensor in (dates, retained, features, valid, ndvi))
        labels = sample['label'].tolist() if 'label' in sample else None
        for i, (parcel, (days, kept, raw, real, values)) in enumerate(zip(sample['parcel_index'].tolist(), zip(*arrays))):
            days, kept, raw, values = days[real], kept[real], raw[real], values[real]
            candidate = landmarks.find_landmarks(days, values)
            selected = landmarks.selected_landmarks(candidate, days, kept)
            yield FrozenParcel(parcel, days, kept, raw, candidate, selected,
                label=labels[i] if labels is not None else None, pseudo=pseudo[i] if predict else None,
                confidence=confidence[i] if predict else 0.)


def source_references(views):
    references = []
    for view in views:
        if view.selected is not None:
            high, low = view.means()
            references.append(dict(parcel=view.parcel, label=view.label, days=view.selected.days,
                high=high.tolist(), low=low.tolist(), high_dates=view.selected.high, low_dates=view.selected.low))
    return sorted(references, key=lambda row: row['parcel'])


def write_target_cache(path, views, bank, width, shift):
    records = []
    for view in views:
        selected = view.selected
        if selected is None:
            means, match = np.zeros((2, width), dtype=np.float32), None
        else:
            means = view.means()
            match = bank.match(view.pseudo, np.asarray(selected.days) + shift, means)
        records.append(dict(parcel=view.parcel, selected=selected, features=means,
            pseudo=view.pseudo, confidence=view.confidence, match=match))
    records.sort(key=lambda row: row['parcel'])

    def dates(which):
        groups = [getattr(row['selected'], which, ()) for row in records]
        padded = np.full((len(records), max(map(len, groups), default=0)), -1, dtype=np.int32)
        for row, day in zip(padded, groups):
            row[:len(day)] = day
        return padded

    selected = np.asarray([row['selected'] is not None for row in records], dtype=bool)
    matches = [row['match'] for row in records]
    np.savez_compressed(path, parcels=np.asarray([row['parcel'] for row in records], dtype=np.int64),
        days=np.asarray([getattr(row['selected'], 'days', (np.nan, np.nan)) for row in records],
                        dtype=np.float32).reshape(-1, 2),
        high=dates('high'), low=dates('low'), selected=selected,
        features=np.asarray([row['features'] for row in records], dtype=np.float32).reshape(-1, 2, width),
        pseudo=np.asarray([row['pseudo'] for row in records], dtype=np.int64),
        confidence=np.asarray([row['confidence'] for row in records], dtype=np.float32),
        same=np.asarray([match.same if match is not None else -1 for match in matches], dtype=np.int64),
        rival=np.asarray([match.rival if match is not None else -1 for match in matches], dtype=np.int64),
        same_wins=np.asarray([match is not None and match.costs[0] < match.costs[1] for match in matches], dtype=bool),
        eligible=np.asarray([match is not None and match.accepted for match in matches], dtype=bool))
    return int(selected.sum())


def audit_parcel(view, bank, label, shift, seed, times, repeats, threshold, *, exclude=None):
    """Replay short observations against the frozen full-view support and descriptors."""
    high_confidence = view.confidence > threshold
    counts = Counter(parcels=1, candidate_pair=int(view.candidate is not None),
        selected_pair=int(view.selected is not None), teacher_high=int(high_confidence),
        pseudo_correct=int(high_confidence and view.pseudo == view.label))
    if view.candidate is not None:
        for name in ('high', 'low'):
            keep = len(np.intersect1d(view.dates[view.retained], getattr(view.candidate, name)))
            counts['selected_'+name] += keep >= landmarks.MIN_OBSERVATIONS
    match = None
    if view.selected is not None:
        match = bank.match(label, np.asarray(view.selected.days) + shift, view.means(), exclude=exclude)
        if match is not None:
            counts.update(full_comparable=1, full_same_class_wins=int(match.costs[0] < match.costs[1]),
                          full_eligible=int(match.accepted), full_same_distance_sum=match.costs[0],
                          full_rival_distance_sum=match.costs[1])
            for i, name in enumerate(('high', 'low', 'change')):
                counts[name+'_same_class_wins'] += match.component_costs[0, i] < match.component_costs[1, i]
                counts[name+'_same_distance_sum'] += float(match.component_costs[0, i])
                counts[name+'_rival_distance_sum'] += float(match.component_costs[1, i])
    if len(view.dates) <= times:
        counts['short_unsupported_parcels'] += 1  # The historical UDA sampler requires T > seq_length.
        return counts
    for replay in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([seed, view.parcel, replay]))
        short = view.dates[np.sort(rng.choice(len(view.dates), times, replace=False))]
        counts['short_replays'] += 1
        if view.selected is None:
            continue
        for name in ('high', 'low'):
            counts['short_'+name] += len(np.intersect1d(short, getattr(view.selected, name))) >= landmarks.MIN_OBSERVATIONS
        if landmarks.short_membership(short, (view.selected.high, view.selected.low)) is None:
            continue
        counts['short_pair'] += 1
        if match is not None:
            counts['short_comparable'] += 1
            counts['short_eligible'] += match.accepted
            counts['short_teacher_high_eligible'] += high_confidence and match.accepted
    return counts


def report_row(domain, split, basis, crop, counts):
    fields = ('parcels', 'candidate_pair', 'selected_high', 'selected_low', 'selected_pair',
              'teacher_high', 'pseudo_correct', 'full_comparable', 'full_same_class_wins',
              'full_eligible', 'high_same_class_wins', 'low_same_class_wins', 'change_same_class_wins',
              'short_unsupported_parcels', 'short_replays', 'short_high', 'short_low', 'short_pair',
              'short_comparable', 'short_eligible', 'short_teacher_high_eligible')
    row = dict(domain=domain, split=split, basis=basis, crop=crop, **{name: int(counts[name]) for name in fields})
    for kind in ('full', 'high', 'low', 'change'):
        for opponent in ('same', 'rival'):
            mean = counts[f'{kind}_{opponent}_distance_sum'] / counts['full_comparable'] if counts['full_comparable'] else None
            row[f'{kind}_{opponent}_distance_mean'] = mean
    for numerator, denominator in (('candidate_pair', 'parcels'), ('selected_pair', 'parcels'),
            ('full_same_class_wins', 'full_comparable'), ('full_eligible', 'parcels'),
            ('short_pair', 'short_replays'), ('short_eligible', 'short_replays')):
        row[numerator+'_rate'] = counts[numerator] / counts[denominator] if counts[denominator] else None
    return row


def audit_split(config, args, views, bank, domain, split, shift, *, leave_one_out=False):
    counts = defaultdict(Counter)
    bases = ('truth', 'pseudo') if domain == 'target' else ('truth',)
    for view in views:
        for basis in bases:
            label = view.label if basis == 'truth' else view.pseudo
            result = audit_parcel(view, bank, label, shift, config.seed, config.seq_length, args.repeats,
                                  config.pseudo_threshold, exclude=view.parcel if leave_one_out else None)
            counts[basis, label].update(result)
    return [report_row(domain, split, basis, crop, counts[basis, label])
            for basis in bases for label, crop in enumerate(config.classes)]


def archived_inputs(args):
    leaf = args.experiment_root/'uda'/args.task/'A'
    config = SimpleNamespace(**read(leaf/'resolved_config.json'))
    config.data_root, config.device = str(args.data_root), args.device
    if args.num_workers is not None:
        config.num_workers = args.num_workers
    if config.combination_uda != 'shapelet_base' or config.variant != 'inshape' or config.teacher_keep:
        raise ValueError(f'Expected the archived combination A arm with a Full teacher: {leaf}')
    checkpoint = Path(config.structure_checkpoint)
    if args.structure_checkpoint is not None:
        checkpoint = args.structure_checkpoint
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != config.structure_checkpoint_sha256:
        raise ValueError('The supplied source structure checkpoint differs from archived arm A')
    splits = read(leaf/'split_indices.json')
    fine = read(checkpoint.parent.parent/'split_indices.json')
    source = {part: set(splits[config.source][part]) & set(fine[config.source][part]) for part in ('train', 'val')}
    target = {part: set(splits[config.target][part]) for part in ('train', 'val', 'test')}
    if target['train'] & (target['val'] | target['test']) or source['train'] & source['val']:
        raise ValueError('Archived train and validation panels overlap')
    shift = args.shift
    if shift is None:
        import csv
        with (leaf/'fold_0/structure_uda.csv').open(encoding='utf-8', newline='') as stream:
            initial = next(csv.DictReader(stream))
        shift = int(initial['target_to_source_shift'])
    if abs(shift) > config.max_temporal_shift:
        raise ValueError('The audit shift falls outside the archived TimeMatch search range')
    return config, checkpoint, digest, source, target, shift


def run(args):
    config, checkpoint, digest, source, target, shift = archived_inputs(args)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    seed_all(config.seed)
    model, selector = load_model(config, checkpoint)
    width = model.spatial_encoder.output_dim
    fit = list(frozen_views(model, selector, config, panel(config, config.source, source['train'],
               args.fit_per_class), 'source'))
    references = source_references(fit)
    bank = landmarks.ReferenceBank.fit(references, width)
    print(f'LANDMARK_SOURCE|task={args.task}|parcels={len(fit)}|references={len(references)}'
          f'|calibrated={len(bank.calibration)}', flush=True)

    source_val = frozen_views(model, selector, config, panel(config, config.source, source['val'],
                              args.eval_per_class), 'source')
    target_val = frozen_views(model, selector, config, panel(config, config.target, target['val'],
                              args.eval_per_class), 'target', shift=shift, predict=True)
    audit = audit_split(config, args, fit, bank, 'source', 'train', 0, leave_one_out=True)
    audit += audit_split(config, args, source_val, bank, 'source', 'val', 0)
    audit += audit_split(config, args, target_val, bank, 'target', 'val', shift)
    write(out/'audit.csv', audit)

    # Freeze the Full Teacher pseudo class, confidence and matching assignment on target train.
    training = panel(config, config.target, target['train'], with_labels=False)
    train = frozen_views(model, selector, config, training, 'target', shift=shift, predict=True)
    cache = out/'target_train.npz'
    n_cached = write_target_cache(cache, train, bank, width, shift)
    write_json(out/'bank.json', dict(version=landmarks.BANK_VERSION, task=args.task, source=config.source,
        target=config.target, classes=config.classes, checkpoint_sha256=digest, seed=config.seed,
        source_fit_parcels=[view.parcel for view in fit], target_train_parcels=len(training.dataset),
        target_train_selected_pairs=n_cached, target_train_file=cache.name, audit_target_shift=shift,
        audit_repeats=args.repeats, short_timestamps=config.seq_length, fixed_pixels=config.num_pixels,
        pseudo_threshold=config.pseudo_threshold,
        scale=bank.scale.tolist(), calibration=bank.calibration, references=references,
        minimum_neighborhood_observations=landmarks.MIN_OBSERVATIONS, radius_days=landmarks.WINDOW_RADIUS,
        maximum_observation_gap_days=landmarks.MAX_OBSERVATION_GAP, minimum_peak_ndvi=landmarks.MIN_PEAK_NDVI,
        minimum_rise_ndvi=landmarks.MIN_RISE_NDVI, episode_reset_ndvi=landmarks.EPISODE_RESET_NDVI,
        rise_days=(landmarks.MIN_RISE_DAYS, landmarks.MAX_RISE_DAYS),
        calendar_tolerance_days=landmarks.CALENDAR_TOLERANCE))
    print(f'LANDMARK_AUDIT|task={args.task}|shift={shift}|target_train={len(training.dataset)}'
          f'|selected_pairs={n_cached}|audit={out / "audit.csv"}', flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', type=Path, required=True)
    parser.add_argument('--task', choices=('FR1_FR2', 'FR2_DK1', 'DK1_AT1', 'AT1_DK1'), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--structure-checkpoint', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--fit-per-class', type=int, default=128)
    parser.add_argument('--eval-per-class', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--shift', type=int)
    args = parser.parse_args(argv)
    if min(args.fit_per_class, args.eval_per_class, args.repeats) < 1:
        parser.error('Panel sizes and repeats must be positive')
    run(args)


if __name__ == '__main__':
    main()
