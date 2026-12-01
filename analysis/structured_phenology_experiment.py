"""Train only the peak partition scorer and compare NDVI/PC1 at epochs 5 and 10."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from analysis.phenology_calendar_ablation import RawParcelDataset, recover_source
from analysis.phenology_explanation import DOMAINS
from analysis.phenology_gap_experiment import (
    Reference, curves_by_mode, fit_pc1, matched_count, peer_targets, read_parcels, source_ids,
)
from models.structured_phenology import StructuredPhenology
from utils.phenology_partition_quality import score_partition
from utils.phenology_rule_scoring import quality_ranked_cuts
from utils.pelt_feature_cache import _build_frozen_model, validate_original_source
from utils.structured_phenology import Layout, calendar_cuts, partition_candidates, project_layout, wave_roles

MODES = ('ndvi', 'pse_pc1')
EPOCHS = (5, 10)
PEAK_COST = .05


@dataclass
class Example:
    parcel: object
    signals: tuple
    layouts: tuple
    qualities: tuple
    positive: np.ndarray
    reference_quality: float
    peer_cost: object = None


def compatible(cuts, reference, slack=10.):
    return (reference is not None and len(cuts) == len(reference.intervals)
            and len(cuts) > 0
            and bool(np.all(np.maximum(reference.intervals[:, 0] - cuts,
                                       cuts - reference.intervals[:, 1]) <= slack)))


def reliable_quality(quality):
    return quality.gain > .08 and min(quality.fold_gains) > 0


def original_encoder(leaf, domain):
    _, protocol, digest = validate_original_source(leaf, domain)
    model = _build_frozen_model(len(protocol['classes']))
    packet = torch.load(leaf / 'fold_0/model.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(packet['state_dict'])
    return protocol, model.spatial_encoder, digest


def include_rule_layout(layouts, dates, cuts, *, supported=False):
    indices = tuple(map(int, np.searchsorted(dates, cuts)))
    if indices not in {p.cuts for p in layouts}:
        return layouts + (Layout(indices, -np.inf, supported),)
    return layouts


def ranked_reference(parcel, cuts, quality):
    if not reliable_quality(quality) or len(parcel.dates) < 12 or np.ptp(parcel.dates) < 220:
        return None
    dates, values = parcel.dates, parcel.ndvi
    rng = np.random.default_rng(parcel.index + 1)
    views = [cuts]
    for _ in range(2):
        ids = np.sort(rng.choice(len(dates), len(dates) - len(dates) // 10, replace=False))
        perturbed, _ = quality_ranked_cuts(dates[ids], values[ids])
        if len(perturbed) != len(cuts):
            return None
        views.append(perturbed)
    boundaries = np.asarray(views)
    if np.ptp(boundaries, axis=0).max() > 24:
        return None
    if np.any(boundaries[:, ::3].max(0) >= boundaries[:, 1::3].min(0)):
        return None
    waves = tuple((float((left + right) / 2), left, right)
                  for left, right in zip(cuts[::3], cuts[1::3]))
    return Reference(np.column_stack((boundaries.min(0), boundaries.max(0))), waves)


def make_example(parcel, signals, *, rule='original'):
    layouts = partition_candidates(signals, per_count=3)
    if not layouts:
        return None
    quality = {}
    if rule == 'quality_ranked':
        cuts, q_rule = quality_ranked_cuts(parcel.dates, parcel.ndvi)
        quality[cuts] = q_rule
        layouts = include_rule_layout(layouts, parcel.dates, cuts, supported=reliable_quality(q_rule))
        parcel = replace(parcel, rule=cuts, reference=ranked_reference(parcel, cuts, q_rule))
    dates = [np.asarray(calendar_cuts(parcel.dates, p.cuts)) for p in layouts]
    for boundary in [*(tuple(d) for d in dates), parcel.rule]:
        if boundary not in quality:
            quality[boundary] = score_partition(parcel.dates, parcel.ndvi, boundary)
    q_rule = quality[parcel.rule]
    reliable = reliable_quality(q_rule)
    positive = np.array([reliable and compatible(cuts, parcel.reference) for cuts in dates])
    return Example(parcel, signals, layouts, tuple(quality[tuple(d)] for d in dates),
                   positive, q_rule.gain if reliable else -1.)


def peer_costs(example, peers):
    """Compare like shoulders of an overlapping, confirmed wave."""
    costs = np.full(len(example.layouts), np.nan)
    for i, layout in enumerate(example.layouts):
        cuts = calendar_cuts(example.parcel.dates, layout.cuts)
        deviations = []
        for left, right in zip(cuts[::3], cuts[1::3]):
            pairs = [(start, stop) for start, stop in zip(peers[::2], peers[1::2])
                     if left <= start[1] <= right and max(left, start[0]) < min(right, stop[0])]
            if not pairs:
                continue
            start, stop = min(pairs, key=lambda p: abs((left+right)/2 - p[0][1]))
            for date, (_, _, (lower, upper)) in zip((left, right), (start, stop)):
                deviations.append(max(lower-date, date-upper, 0.) / 30.)
        if deviations:
            costs[i] = np.mean(deviations)
    return costs


def pack(examples, mode, rng=None, *, device='cpu', supervise=True):
    views = []
    for example in examples:
        parcel = example.parcel
        n = len(parcel.dates)
        ids = np.arange(n) if rng is None or n <= 30 else np.sort(rng.choice(n, 30, replace=False))
        if len(ids) == n:
            cuts = [layout.cuts for layout in example.layouts]
        else:
            cuts = [project_layout(parcel.dates, layout.cuts, parcel.dates[ids]) for layout in example.layouts]
        valid = [(i, c) for i, c in enumerate(cuts) if c is not None]
        if valid:
            views.append((example, example.signals[mode][ids], valid))
    if not views:
        return None
    b, t, c = len(views), max(len(s) for _, s, _ in views), max(len(v) for _, _, v in views)
    k = max((len(cuts) + 1) // 3 for _, _, options in views for _, cuts in options)
    values = np.zeros((b, t), np.float32)
    observed, valid, positive = np.zeros((b, t), bool), np.zeros((b, c), bool), np.zeros((b, c), bool)
    roles = np.zeros((b, c, k, 3, 2), np.int64)
    peaks = np.zeros((b, c, k), bool)
    ordered = np.zeros((b, c, c), bool)
    peer = np.full((b, c), np.nan, np.float32)
    for i, (example, signal, options) in enumerate(views):
        values[i, :len(signal)] = signal
        observed[i, :len(signal)] = True
        teacher, projected = [], []
        for j, (index, cuts) in enumerate(options):
            role = wave_roles(cuts, len(signal))
            roles[i, j, :len(role)] = role
            peaks[i, j, :len(role)] = True
            valid[i, j] = True
            if not supervise:
                continue
            positive[i, j] = example.positive[index]
            if example.peer_cost is not None:
                peer[i, j] = example.peer_cost[index]
            teacher.append(np.array(example.qualities[index].fold_gains) - PEAK_COST * (len(role)-1))
            projected.append(cuts)
        if not supervise:
            continue
        quality = np.stack(teacher)
        margin = (quality[:, None] - quality[None, :] > .02).all(axis=-1)
        distinct = np.array([[a != b for b in projected] for a in projected])
        supported = np.array([example.layouts[index].supported for index, _ in options])
        matched = positive[i, :len(options)]
        ordered[i, :len(options), :len(options)] = (margin & distinct & supported[:, None]
                                                     & ~((~matched[:, None]) & matched[None, :]))
    arrays = tuple(torch.as_tensor(a, device=device) for a in
                   (values, observed, roles, peaks, valid, positive, ordered, peer))
    return views, arrays


def objective(scores, valid, positive, ordered, peer):
    scores = scores.masked_fill(~valid, -1e4)
    has_positive = positive.any(-1)
    structure = scores.logsumexp(-1) - scores.masked_fill(~positive, -1e4).logsumexp(-1)
    structure = (structure * has_positive).sum() / has_positive.sum().clamp_min(1)
    ranking = F.softplus(scores[:, None, :] - scores[:, :, None])
    ranking = (ranking * ordered).sum() / ordered.sum().clamp_min(1)
    known = torch.isfinite(peer) & valid
    expected = (scores.masked_fill(~known, -1e4).softmax(-1) * peer.nan_to_num()).sum(-1)
    grouped = expected.sum() / known.any(-1).sum().clamp_min(1)
    return structure + ranking + .10 * grouped


@torch.inference_mode()
def network_scores(model, examples, mode, device, batch_size):
    model.eval()
    result = []
    for start in range(0, len(examples), batch_size):
        views, (values, observed, roles, peaks, valid, *_) = pack(
            examples[start:start+batch_size], mode, device=device, supervise=False)
        scores = model(values, observed, roles, peaks).masked_fill(~valid, -1e4).cpu().numpy()
        result.extend(score[:len(options)] for score, (_, _, options) in zip(scores, views))
    return result


def infer(examples, scores, cost):
    return [int(np.argmax(score - cost * np.array([(len(p.cuts)-2)//3 for p in e.layouts])))
            for e, score in zip(examples, scores)]


def cut_f1(examples, predictions):
    counts = matches = n = 0
    for e, cuts in zip(examples, predictions):
        ref = e.parcel.reference
        if e.reference_quality < 0 or ref is None:
            continue
        n += 1
        counts += len(cuts) + len(ref.intervals)
        matches += matched_count(cuts, ref.intervals)
    return (2. * matches / counts if counts else 0.), n


def decode(examples, selected):
    return [calendar_cuts(e.parcel.dates, e.layouts[i].cuts) for e, i in zip(examples, selected)]


def train_mode(train, val, test, mode, args, output, normalization):
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    model = StructuredPhenology().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    results = {}
    for epoch in range(1, EPOCHS[-1] + 1):
        shuffle = rng.permutation(len(train))
        model.train()
        losses = []
        for start in range(0, len(shuffle), args.batch_size):
            batch = pack([train[i] for i in shuffle[start:start+args.batch_size]], mode, rng, device=args.device)
            if batch is None:
                continue
            _, (values, observed, roles, peaks, *targets) = batch
            loss = objective(model(values, observed, roles, peaks), *targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f'EPOCH|mode={MODES[mode]}|epoch={epoch}|loss={np.mean(losses):.6f}', flush=True)
        if epoch in EPOCHS:
            validation = network_scores(model, val, mode, args.device, args.batch_size)
            # Calibrate the per-extra-peak cost on validation references only.
            cost = max((0., .05, .10, .20, .40, .80),
                       key=lambda c: (cut_f1(val, decode(val, infer(val, validation, c)))[0], c))
            print(f'CALIBRATION|mode={MODES[mode]}|epoch={epoch}|cost={cost}|'
                  f'val_references={cut_f1(val, decode(val, infer(val, validation, cost)))[1]}', flush=True)
            selection = infer(test, network_scores(model, test, mode, args.device, args.batch_size), cost)
            name = f'{MODES[mode]}_e{epoch}'
            results[name] = selection
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch, modality=MODES[mode],
                            normalization=normalization, count_cost=cost), output / f'{name}.pt')
    return results


def write_reports(output, test, predictions, choices, plot_per_crop):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    with (output / 'cuts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('parcel', 'crop', 'observations', 'candidates', 'reference_in_pool', *predictions))
        for i, e in enumerate(test):
            writer.writerow((e.parcel.index, e.parcel.crop, len(e.parcel.dates), len(e.layouts), e.positive.any(),
                             *(' '.join(f'{cut:g}' for cut in rows[i]) for rows in predictions.values())))
    labels = ('method', 'parcels', 'reference_parcels', 'reference_cut_f1_7d', 'mean_cuts', 'quality',
              'quality_positive_rate', 'low_evidence_layouts', 'ref_available_in_pool')
    qualities = {}
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(labels)
        for method, cuts in predictions.items():
            if method not in choices:
                evaluated = [score_partition(e.parcel.dates, e.parcel.ndvi, c).gain for e, c in zip(test, cuts)]
                low = ''
            else:
                evaluated = [e.qualities[i].gain for e, i in zip(test, choices[method])]
                low = sum(not e.layouts[i].supported for e, i in zip(test, choices[method]))
            qualities[method] = evaluated
            f1, n = cut_f1(test, cuts)
            writer.writerow((method, len(test), n, f1, np.mean(list(map(len, cuts))), np.mean(evaluated),
                             np.mean(np.array(evaluated) > 0), low, sum(e.positive.any() for e in test)))
    with (output / 'parcel_quality.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('parcel', 'crop', *qualities))
        for i, e in enumerate(test):
            writer.writerow((e.parcel.index, e.parcel.crop, *(quality[i] for quality in qualities.values())))
    groups = defaultdict(list)
    for i, e in enumerate(test):
        groups[e.parcel.crop].append(i)
    plot_dir = output / 'plots'
    plot_dir.mkdir(exist_ok=True)
    for crop, ids in groups.items():
        ids = ids[:plot_per_crop]
        fig, axes = plt.subplots(len(ids), 2, figsize=(12, 2.9*len(ids)), squeeze=False, layout='constrained')
        for pair, i in zip(axes, ids):
            e = test[i]
            for mode, ax in enumerate(pair):
                key = MODES[mode]
                ax.plot(e.parcel.dates, e.signals[mode], 'o-', lw=1., ms=2.5, color='#34526a')
                ax.set_title(f'{e.parcel.index} | {key.upper()} | {len(e.parcel.dates)} observations', loc='left')
                methods = [('fixed_rule', 'Fixed rule', '#65676a'), ('shape_rule', 'Shape rule', '#8d56a0'),
                           (f'{key}_e5', 'Epoch 5', '#c26d30'), (f'{key}_e10', 'Epoch 10', '#187864')]
                if 'old_fixed_rule' in predictions:
                    methods = [('old_fixed_rule', 'Original rule', '#65676a'),
                               ('fixed_rule', 'Revised rule', '#8d56a0'),
                               (f'old_{key}_e5', 'Old e5', '#a6a6a6'),
                               (f'old_{key}_e10', 'Old e10', '#516c9b'),
                               (f'{key}_e5', 'New e5', '#c26d30'), (f'{key}_e10', 'New e10', '#187864')]
                for j, (name, label, color) in enumerate(methods):
                    lower = .02 + .05 * (len(methods) - j - 1)
                    cuts = predictions[name][i]
                    ax.vlines(cuts, lower, lower+.038, color=color, lw=1.7, transform=ax.get_xaxis_transform())
                    ax.text(.99, lower+.019, f'{label} ({len(cuts)})', ha='right', va='center',
                            transform=ax.transAxes, size=7, color=color,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1))
                ax.grid(axis='x', alpha=.18)
        fig.suptitle(crop.replace('_', ' '))
        fig.supxlabel('Calendar day in the observed series')
        fig.savefig(plot_dir / f'{crop}.png', dpi=140)
        plt.close(fig)


def replay_previous(previous_dir, test, args, normalization):
    with (previous_dir / 'cuts.csv').open(newline='', encoding='utf-8') as stream:
        previous = {int(row['parcel']): row for row in csv.DictReader(stream)}
    ids = [e.parcel.index for e in test]
    if set(ids) != set(previous) or any(
            previous[e.parcel.index]['crop'] != e.parcel.crop
            or int(previous[e.parcel.index]['observations']) != len(e.parcel.dates) for e in test):
        raise ValueError('Previous experiment used different test parcels or observations')
    names = ['fixed_rule', *(f'{mode}_e{epoch}' for mode in MODES for epoch in EPOCHS)]
    predictions = {f'old_{name}': [tuple(map(float, previous[i][name].split())) for i in ids] for name in names}
    choices = {}
    for mode, modality in enumerate(MODES):
        model = StructuredPhenology().to(args.device)
        for epoch in EPOCHS:
            name = f'{modality}_e{epoch}'
            checkpoint = torch.load(previous_dir / f'{name}.pt', map_location=args.device, weights_only=True)
            if not np.allclose(checkpoint['normalization'], normalization[mode]):
                raise ValueError(f'Normalization differs from previous experiment for {name}')
            model.load_state_dict(checkpoint['state_dict'])
            selection = infer(test, network_scores(model, test, mode, args.device, args.batch_size),
                              checkpoint['count_cost'])
            choices[f'replay_{name}'] = selection
    return predictions, choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=DOMAINS, required=True)
    for key in ('data-root', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--frozen-root', type=Path)
    source.add_argument('--original-source', type=Path)
    parser.add_argument('--calendar-model-only', action='store_true')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--train-parcels', type=int, default=384)
    parser.add_argument('--val-parcels', type=int, default=96)
    parser.add_argument('--test-parcels', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--plot-per-crop', type=int, default=2)
    parser.add_argument('--teacher-rule', choices=('original', 'quality_ranked'), default='original')
    parser.add_argument('--previous-run', type=Path)
    args = parser.parse_args()
    if min(args.train_parcels, args.val_parcels, args.test_parcels, args.batch_size, args.plot_per_crop) < 1:
        parser.error('Sample, batch, and plot counts must be positive')
    if args.calendar_model_only and (not args.original_source or args.teacher_rule != 'quality_ranked'
                                     or args.previous_run):
        parser.error('Calendar model training uses the original Source and the revised teacher rule')
    if args.device == 'cpu':
        torch.set_num_threads(1)
    domain = DOMAINS[args.domain]
    protocol, encoder, digest = (original_encoder(args.original_source, domain) if args.original_source
                                 else recover_source(args.frozen_root, args.domain, domain))
    print(f'SOURCE|{args.domain}|frozen_pse_sha256={digest}', flush=True)
    dataset = RawParcelDataset(args.data_root, domain, protocol)
    splits = source_ids(dataset, protocol, (args.train_parcels, args.val_parcels, args.test_parcels), 1)
    lookup = {int(p): i for i, p in enumerate(dataset.get_parcel_indices())}
    parcels = []
    for split, ids in zip(('train', 'val', 'test'), splits):
        if args.calendar_model_only and split == 'test':
            parcels.append([])
            break
        rows = read_parcels(dataset, encoder.to(args.device), ids, lookup, args.device, 1, split)
        parcels.append(rows)
        print(f'PROFILES|{split}|n={len(rows)}', flush=True)
    pca_mean, axis = fit_pc1(parcels[0])
    curves = curves_by_mode(sum(parcels, []), (pca_mean, axis))
    if sum(float(np.dot(p.ndvi-p.ndvi.mean(), curves['pse_pc1'][p.index])) for p in parcels[0]) < 0:
        axis = -axis
        curves = curves_by_mode(sum(parcels, []), (pca_mean, axis))
    normalization = []
    for mode in MODES:
        source_curves = np.concatenate([curves[mode][p.index] for p in parcels[0]])
        mean, scale = float(source_curves.mean()), max(float(source_curves.std()), 1e-6)
        normalization.append((mean, scale))
        curves[mode] = {i: ((curve-mean)/scale).astype(np.float32) for i, curve in curves[mode].items()}
    prepared = []
    for split, rows in zip(('train', 'val', 'test'), parcels):
        examples = [e for p in rows if (e := make_example(p, tuple(curves[m][p.index] for m in MODES),
                                                        rule=args.teacher_rule)) is not None]
        prepared.append(examples)
        print(f'QUALITY|{split}|n={len(examples)}|pool_ref={sum(e.positive.any() for e in examples)}', flush=True)
    train, val, test = prepared
    peers = peer_targets([e.parcel for e in train if e.reference_quality >= 0 and e.parcel.reference is not None])
    for e in train:
        e.peer_cost = peer_costs(e, peers.get(e.parcel.index, ()))
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / 'pc1.npz', mean=pca_mean, axis=axis)
    if args.calendar_model_only:
        train_mode(train, val, (), 0, args, args.output, normalization[0])
        (args.output / 'calendar_model.json').write_text(json.dumps(
            dict(source=domain, source_sha256=digest, detector_epoch=10, teacher_rule=args.teacher_rule,
                 normalization=normalization), indent=2), encoding='utf-8')
        print(f'COMPLETE|{args.domain}|{args.output}', flush=True)
        return
    shape = infer(test, [np.array([p.score / ((len(p.cuts)+1)//3) for p in e.layouts]) for e in test], .10)
    choices = {'shape_rule': shape}
    predictions = {'fixed_rule': [e.parcel.rule for e in test]}
    if args.previous_run:
        previous, replay = replay_previous(args.previous_run, test, args, normalization)
        predictions.update(previous)
        choices.update(replay)
    for mode in range(len(MODES)):
        choices.update(train_mode(train, val, test, mode, args, args.output, normalization[mode]))
    predictions.update({method: decode(test, selected) for method, selected in choices.items()})
    write_reports(args.output, test, predictions, choices, args.plot_per_crop)
    print(f'COMPLETE|{args.domain}|{args.output}', flush=True)


if __name__ == '__main__':
    main()
