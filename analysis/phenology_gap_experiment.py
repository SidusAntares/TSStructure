"""Compare learned full-view gap detection from NDVI and frozen PSE PC1."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch

from analysis.phenology_explanation import DOMAINS
from models.phenology_detector import pad_profiles
from models.phenology_gap_detector import GapDetector, cut_gaps, gap_loss, project_cuts, separate_cuts
from transforms import Normalize
from utils.phenology_peak_cuts import peak_partition
from utils.pelt_feature_cache import (
    _build_frozen_model, _load_dataset, _parcel_sample, balanced_source_train_sample,
    original_source_train_ids, validate_original_source,
)


MODALITIES = ('ndvi', 'pse_pc1')
EPOCHS = (5, 10)


@dataclass
class Reference:
    intervals: np.ndarray
    waves: tuple


@dataclass
class Parcel:
    index: int
    crop: str
    dates: np.ndarray
    ndvi: np.ndarray
    features: np.ndarray
    rule: tuple
    reference: object


def reference_cuts(days, ndvi, initial, seed):
    if len(days) < 12 or days[-1] - days[0] < 220:
        return None
    rng = np.random.default_rng(seed)
    retain = np.sort(rng.choice(len(days), len(days) - max(1, len(days) // 10), replace=False))
    views = (initial, peak_partition(days, ndvi, radius=10.),
             peak_partition(days, ndvi, radius=14.), peak_partition(days[retain], ndvi[retain]))
    if any(len(view.cuts) != len(initial.cuts) for view in views):
        return None
    if not initial.cuts:
        if np.ptp(ndvi) <= .12:
            return Reference(np.empty((0, 2)), ())
        return None
    dates = np.asarray([view.cuts for view in views])
    peaks = np.asarray([view.peaks for view in views])
    if np.ptp(dates, axis=0).max() > 24 or np.ptp(peaks, axis=0).max() > 21:
        return None
    intervals = np.column_stack((dates.min(0), dates.max(0)))
    waves = tuple((peak, initial.cuts[3 * i], initial.cuts[3 * i + 1])
                  for i, peak in enumerate(initial.peaks))
    return Reference(intervals, waves)


def peer_targets(parcels):
    """Match season windows before comparing peers, including late-only parcels."""
    groups = defaultdict(list)
    for parcel in parcels:
        for wave in parcel.reference.waves:
            groups[parcel.crop].append((parcel.index, wave))
    result = {}
    for parcel in parcels:
        sides = []
        for peak, left, right in parcel.reference.waves:
            nearest = {}
            for index, wave in groups[parcel.crop]:
                day, start, stop = wave
                distance = abs(day - peak)
                if index == parcel.index or distance > 35 or max(left, start) >= min(right, stop):
                    continue
                overlapping = (own for own in parcel.reference.waves
                               if max(own[1], start) < min(own[2], stop))
                if min(overlapping, key=lambda own: abs(own[0] - day))[0] != peak:
                    continue
                if index not in nearest or distance < nearest[index][0]:
                    nearest[index] = (distance, start, stop)
            ranked = sorted(nearest.values())[:16]
            if len(ranked) < 3:
                continue
            bounds = np.quantile(np.asarray(ranked)[:, 1:], [.1, .9], axis=0).T
            sides.extend(((left, peak, bounds[0]), (right, peak, bounds[1])))
        result[parcel.index] = sides
    return result


def make_batch(examples, device, peers=None):
    features, observed, _ = pad_profiles([(days, values[:, None]) for _, days, values in examples])
    width = features.shape[1] - 1
    bound_count = max((len(p.reference.intervals) for p, _, _ in examples if p.reference), default=0)
    peer_count = max((len(peers[p.index]) for p, _, _ in examples), default=0) if peers else 0
    alternatives = np.zeros((len(examples), bound_count, width), bool)
    peer_windows = np.zeros((len(examples), peer_count, width), bool)
    peer_bounds = np.zeros((len(examples), peer_count, 2), np.float32)
    known_count = np.zeros(len(examples), bool)
    gap_days = np.zeros((len(examples), width), np.float32)
    for i, (parcel, days, _) in enumerate(examples):
        gaps = cut_gaps(days)
        gap_days[i, :len(gaps)] = gaps
        if parcel.reference is None:
            continue
        allowed = project_cuts(days, parcel.reference.intervals)
        if separate_cuts(allowed):
            alternatives[i, :len(allowed), :len(gaps)] = allowed
            known_count[i] = True
        else:
            # Preserve unambiguous cuts, while avoiding two labels in one gap.
            unique = allowed & (allowed.sum(axis=0) == 1)
            alternatives[i, :len(unique), :len(gaps)] = unique
        for j, (boundary, peak, band) in enumerate(peers.get(parcel.index, ()) if peers else ()):
            lower, upper = band
            window = (gaps >= min(lower, boundary) - 18) & (gaps <= max(upper, boundary) + 18)
            window &= (gaps < peak) if boundary < peak else (gaps >= peak)
            peer_windows[i, j, :len(gaps)] = window
            peer_bounds[i, j] = band
        # A gap cannot supervise two different season sides after subsampling.
        peer_windows[i] &= peer_windows[i].sum(axis=0) == 1
    return tuple(torch.as_tensor(arr, device=device) for arr in
                 (features, observed, observed[:, 1:], alternatives, known_count,
                  gap_days, peer_windows, peer_bounds))


def source_splits(eligible, config):
    train = original_source_train_ids(eligible, seed=config['seed'],
                                       val_ratio=config['val_ratio'], test_ratio=config['test_ratio'])
    rng = random.Random(config['seed'])
    for _ in range(2):
        order = eligible.copy()
        rng.shuffle(order)
    val_stop = len(train) + int(config['val_ratio'] * len(eligible))
    return train, order[len(train):val_stop], order[val_stop:]


def source_ids(dataset, config, limits, seed):
    eligible = dataset.get_parcel_indices().tolist()
    splits = source_splits(eligible, config)
    labels = dataset.get_labels().tolist()
    return [balanced_source_train_sample(eligible, labels, split, limit, seed + i)
            for i, (split, limit) in enumerate(zip(splits, limits))]


@torch.inference_mode()
def read_parcels(dataset, encoder, indices, lookup, device, seed, split):
    rows = []
    normalize = Normalize()
    for index in indices:
        if split == 'test':
            sample = normalize(dataset[lookup[index]])
        else:
            sample = _parcel_sample(dataset, lookup[index], index, seed)
        pixels, mask = sample['pixels'], sample['valid_pixels']
        red = (pixels[:, 2, :] * mask).sum(-1)
        nir = (pixels[:, 6, :] * mask).sum(-1)
        usable = np.flatnonzero(np.isfinite(nir + red) & (nir + red > 0))
        days, first = np.unique(np.asarray(sample['positions'])[usable], return_index=True)
        if len(days) < 2:
            continue
        keep = usable[first]
        ndvi = (nir[keep] - red[keep]) / (nir[keep] + red[keep])
        encoded = []
        for chunk in np.array_split(keep, (len(keep) + 7) // 8):
            x = torch.as_tensor(pixels[chunk][None], device=device).contiguous()
            m = torch.as_tensor(mask[chunk][None], device=device).contiguous()
            encoded.append(encoder(x, m, None)[0].cpu().numpy())
        rule = peak_partition(days, ndvi)
        reference = reference_cuts(days, ndvi, rule, seed + index)
        rows.append(Parcel(index, dataset.classes[int(sample['label'])], days.astype(float), ndvi,
                           np.concatenate(encoded), rule.cuts, reference))
    return rows


def fit_pc1(train):
    matrix = np.concatenate([p.features for p in train]).astype(np.float64)
    mean = matrix.mean(0)
    matrix -= mean
    _, vectors = np.linalg.eigh(matrix.T @ matrix)
    axis = vectors[:, -1]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    return mean, axis


def curves_by_mode(parcels, pca):
    mean, axis = pca
    return {'ndvi': {p.index: p.ndvi for p in parcels},
            'pse_pc1': {p.index: (p.features - mean) @ axis for p in parcels}}


@torch.inference_mode()
def scores(model, rows, curves, device, batch_size):
    model.eval()
    predicted = {}
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        expanded = [(p.dates, curves[p.index][:, None]) for p in batch]
        features, valid, _ = (signal.to(device) for signal in pad_profiles(expanded))
        for parcel, probability in zip(batch, model(features, valid).sigmoid().cpu().numpy()):
            predicted[parcel.index] = probability[:len(parcel.dates) - 1]
    return predicted


def matched_count(predicted, intervals, tolerance=7.):
    """Maximum ordered one-to-one interval matches in calendar days."""
    count = next_cut = 0
    for low, high in intervals:
        while next_cut < len(predicted) and predicted[next_cut] < low - tolerance:
            next_cut += 1
        if next_cut < len(predicted) and predicted[next_cut] <= high + tolerance:
            next_cut += 1
            count += 1
    return count


def compare(rows, predicted):
    pairs = [(predicted[p.index], p.reference.intervals) for p in rows if p.reference is not None]
    matches = sum(matched_count(cuts, ref) for cuts, ref in pairs)
    total = sum(len(ref) + len(cuts) for cuts, ref in pairs)
    return {'reference_parcels': len(pairs), 'cut_f1': 2 * matches / total if total else 0.,
            'count_mae': sum(abs(len(cuts) - len(ref)) for cuts, ref in pairs) / max(1, len(pairs))}


def decode(rows, probabilities, threshold):
    return {p.index: tuple(cut_gaps(p.dates)[probabilities[p.index] >= threshold]) for p in rows}


def train_mode(args, train, val, test, inputs, peers, mode, output, *, calendar=True):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    matrix = np.concatenate([inputs[p.index] for p in train])
    mean, scale = float(matrix.mean()), max(float(matrix.std()), 1e-6)
    curves = {index: ((curve - mean) / scale).astype(np.float32) for index, curve in inputs.items()}
    model = GapDetector(calendar=calendar).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    predictions, thresholds = {}, {}
    for epoch in range(1, EPOCHS[-1] + 1):
        model.train()
        losses = []
        order = rng.permutation(len(train))
        for offset in range(0, len(train), args.batch_size):
            examples = []
            for i in order[offset:offset + args.batch_size]:
                parcel = train[i]
                subset = np.sort(rng.choice(len(parcel.dates), min(30, len(parcel.dates)), replace=False))
                examples.append((parcel, parcel.dates[subset], curves[parcel.index][subset]))
            features, observed, *targets = make_batch(examples, args.device, peers)
            loss = gap_loss(model(features, observed), *targets, args.count_weight, args.peer_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f'TRAIN|{mode}|epoch={epoch}|loss={np.mean(losses):.5f}', flush=True)
        if epoch in EPOCHS:
            validation = scores(model, val, curves, args.device, args.batch_size)
            def rank(threshold):
                metric = compare(val, decode(val, validation, threshold))
                return metric['cut_f1'], -metric['count_mae'], threshold
            threshold = max(np.linspace(.05, .95, 19), key=rank)
            name = f'{mode}_e{epoch}'
            thresholds[name] = float(threshold)
            predictions[name] = decode(test, scores(model, test, curves, args.device, args.batch_size), threshold)
            torch.save(dict(model=model.state_dict(), mean=mean, scale=scale, threshold=float(threshold),
                            epoch=epoch, mode=mode, calendar=calendar), output / f'{name}.pt')
    return predictions, thresholds


def write_test_report(output, test, curves, predictions, thresholds, per_crop):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    with (output / 'cuts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('parcel', 'crop', 'observed_dates', 'reference_available', *predictions))
        for row in test:
            writer.writerow((row.index, row.crop, len(row.dates), row.reference is not None,
                             *(' '.join(f'{cut:g}' for cut in result[row.index])
                               for result in predictions.values())))
    with (output / 'reference_agreement.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'threshold', 'reference_parcels', 'cut_f1_7d', 'count_mae'))
        for method, predicted in predictions.items():
            metric = compare(test, predicted)
            writer.writerow((method, thresholds.get(method, ''), *metric.values()))

    grouped = defaultdict(list)
    for parcel in test:
        grouped[parcel.crop].append(parcel)
    for crop, rows in sorted(grouped.items()):
        rows = rows[:per_crop]
        fig, axes = plt.subplots(len(rows), 2, figsize=(13, 2.8 * len(rows)), squeeze=False,
                                 sharex=True, layout='constrained')
        for i, parcel in enumerate(rows):
            for ax, mode in zip(axes[i], MODALITIES):
                ax.plot(parcel.dates, curves[mode][parcel.index], '.-', color='#264864', lw=1)
                ax.set_title(f'{parcel.index} | {mode} | {len(parcel.dates)} observed dates', loc='left')
                for label, y, color in [('rule', .14, '#70777a'), (f'{mode}_e5', .08, '#ca6f2f'),
                                        (f'{mode}_e10', .02, '#1c7869')]:
                    cuts = predictions[label][parcel.index]
                    ax.vlines(cuts, y, y + .05, color=color, lw=2, transform=ax.get_xaxis_transform())
                    ax.text(.995, y + .02, f'{label} ({len(cuts)})', transform=ax.transAxes,
                            va='center', ha='right', color=color, fontsize=7,
                            bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8, 'pad': 1})
                ax.grid(axis='x', alpha=.15)
        fig.suptitle(crop.replace('_', ' '))
        fig.supxlabel('Calendar day relative to TimeMatch series start')
        fig.savefig(output / f'{crop}.png', dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=DOMAINS, required=True)
    for name in ('data-root', 'source-root', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--train-parcels', type=int, default=1536)
    parser.add_argument('--val-parcels', type=int, default=256)
    parser.add_argument('--test-parcels', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--plot-per-crop', type=int, default=3)
    parser.add_argument('--count-weight', type=float, default=.2)
    parser.add_argument('--peer-weight', type=float, default=.15)
    args = parser.parse_args()
    if min(args.train_parcels, args.val_parcels, args.test_parcels, args.batch_size, args.plot_per_crop) <= 0:
        parser.error('Sample counts, batch size and plot count must be positive')
    if args.seed < 0 or min(args.count_weight, args.peer_weight) < 0:
        parser.error('Seed and loss weights must be nonnegative')
    source = DOMAINS[args.domain]
    leaf = args.source_root / f'closedset_source_{source.split("/")[1]}_seed1'
    config, protocol, digest = validate_original_source(leaf, source)
    dataset = _load_dataset(args.data_root, source, protocol['classes'])
    model = _build_frozen_model(len(protocol['classes']), config['input_dim'])
    checkpoint = torch.load(leaf / 'fold_0/model.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.to(args.device).eval().requires_grad_(False)
    ids = source_ids(dataset, config, (args.train_parcels, args.val_parcels, args.test_parcels), args.seed)
    lookup = {int(index): i for i, index in enumerate(dataset.get_parcel_indices())}
    print(f'SOURCE|domain={args.domain}|sha256={digest}|split_counts={[len(x) for x in ids]}', flush=True)
    rows = []
    for split, indices in zip(('train', 'val', 'test'), ids):
        parcels = read_parcels(dataset, model.spatial_encoder, indices, lookup, args.device, args.seed, split)
        print(f'PROFILES|{split}|n={len(parcels)}|references={sum(p.reference is not None for p in parcels)}',
              flush=True)
        rows.append(parcels)
    del model, checkpoint
    fit, val, test = rows
    train = [p for p in fit if p.reference is not None]
    if not test or not all(any(p.reference and len(p.reference.intervals) for p in split)
                           for split in (train, val)):
        raise ValueError('Need usable test profiles and positive references in both train and validation')
    peers = peer_targets(train)
    print(f'PEERS|train={len(train)}|with_peer_windows={sum(bool(x) for x in peers.values())}', flush=True)
    pca = fit_pc1(fit)
    curves = curves_by_mode(fit + val + test, pca)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / 'pse_pc1.npz', mean=pca[0], axis=pca[1])
    results = {'rule': {parcel.index: parcel.rule for parcel in test}}
    thresholds = {}
    for mode in MODALITIES:
        predictions, calibrated = train_mode(args, train, val, test, curves[mode], peers, mode, args.output)
        results.update(predictions)
        thresholds.update(calibrated)
    write_test_report(args.output, test, curves, results, thresholds, args.plot_per_crop)
    print(f'COMPLETE|domain={args.domain}|out={args.output}', flush=True)


if __name__ == '__main__':
    main()
