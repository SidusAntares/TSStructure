"""Prepare the fixed Source calendars and summarize the structured Selector study."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from analysis.phenology_calendar_ablation import RawParcelDataset
from analysis.phenology_explanation import DOMAINS
from analysis.phenology_gap_experiment import source_splits
from analysis.structured_phenology_experiment import (
    Example, decode, include_rule_layout, infer, network_scores, original_encoder,
)
from models.structured_phenology import StructuredPhenology
from utils.phenology_rule_scoring import quality_ranked_cuts
from utils.structured_phenology import partition_candidates
from utils.structured_phenology_calendar import refine_flanks, role_cut_agreement


ARMS = ('network_pelt_inshape', 'network_pelt_combination', 'network_combination')
PELT_PENALTY, PELT_MIN_SIZE = .8, 3


def candidate_example(observations):
    dates, ndvi, pc1, normalization = observations
    if len(dates) < 3:
        return None
    signals = tuple(((x - mean) / scale).astype(np.float32)
                    for x, (mean, scale) in zip((ndvi, pc1), normalization))
    layouts = partition_candidates(signals, per_count=3)
    cuts, _ = quality_ranked_cuts(dates, ndvi)
    layouts = include_rule_layout(layouts, dates, cuts)
    return Example(SimpleNamespace(dates=dates), signals, layouts, (), np.empty(0, bool), -1.)


def write_csv(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def class_consistency(ids, records, labels, classes, seed=1):
    groups = {i: [] for i in range(len(classes))}
    for parcel in sorted(ids):
        groups[labels[parcel]].append(records[str(parcel)])
    for label, group in groups.items():
        if not group:
            continue
        counts = Counter(len(row['network']) for row in group)
        rng = np.random.default_rng(seed + label)
        # Sample distinct parcels uniformly within the crop. Pair sampling is with replacement.
        pairs = rng.integers(len(group), size=(min(512, len(group) * (len(group)-1)//2), 2))
        if len(pairs):
            pairs[:, 1] = (pairs[:, 0] + rng.integers(1, len(group), size=len(pairs))) % len(group)
        count_equal, compared, matched, total_cuts, day_error = 0, 0, 0, 0, 0.
        for i, j in pairs:
            a, b = group[i]['network'], group[j]['network']
            count_equal += int(len(a) == len(b))
            compared += 1
            size, distance = role_cut_agreement(a, b)
            matched += size
            day_error += distance
            total_cuts += len(a) + len(b)
        yield dict(crop=classes[label], parcels=len(group), sampled_pairs=compared,
                   count_agreement=count_equal/compared if compared else None,
                   network_cut_f1_7d=2*matched/total_cuts if total_cuts else None,
                   matched_cut_mae_days=day_error/matched if matched else None,
                   network_cut_counts=json.dumps(counts, sort_keys=True),
                   mean_network_cuts=sum(n*c for n, c in counts.items())/len(group),
                   mean_added_pelt_cuts=float(np.mean([len(row['pelt']) for row in group])))


@torch.inference_mode()
def prepare_calendar(args):
    from analysis.followup_landmarks import panel
    from utils.followup_segmentation import encode_observations
    from utils.segment_event_uda import observed_ndvi
    from utils.segment_training import sample_to_device

    domain = DOMAINS[args.domain]
    protocol, encoder, digest = original_encoder(args.original_source, domain)
    metadata = json.loads((args.detector / 'calendar_model.json').read_text(encoding='utf-8'))
    expected = dict(source=domain, source_sha256=digest, detector_epoch=10, teacher_rule='quality_ranked')
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError('Detector provenance differs from this Original Source')
    packet = torch.load(args.detector / 'ndvi_e10.pt', map_location='cpu', weights_only=True)
    if packet['epoch'] != 10 or packet['modality'] != 'ndvi' or not np.allclose(
            packet['normalization'], metadata['normalization'][0]):
        raise ValueError('Expected the matching NDVI epoch-10 detector')
    model = StructuredPhenology().to(args.device)
    model.load_state_dict(packet['state_dict'])
    encoder.to(args.device)
    with np.load(args.detector / 'pc1.npz') as projection:
        mean, axis = projection['mean'], projection['axis']
    dataset = RawParcelDataset(args.data_root, domain, protocol)
    eligible = dataset.get_parcel_indices().tolist()
    labels = dict(zip(eligible, dataset.get_labels().tolist()))
    train, _, test = source_splits(eligible, protocol)
    config = SimpleNamespace(data_root=str(args.data_root), classes=protocol['classes'], num_pixels=64,
        seed=1, closed_set=True, combine_spring_and_winter=False, num_workers=args.loader_workers,
        batch_size=16, device=args.device)
    records = {}
    consistency = []
    pool = (ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context('spawn'),
                                initializer=torch.set_num_threads, initargs=(1,))
            if args.jobs > 1 else None)
    with pool if pool is not None else nullcontext():
        for split, ids in (('train', train), ('test', test)):
            result = {}
            print(f'CALENDAR_START|domain={args.domain}|split={split}|parcels={len(ids)}', flush=True)
            for batch_no, sample in enumerate(panel(config, domain, set(ids), with_labels=False), 1):
                inputs = sample_to_device(sample, args.device)
                pixels, mask, dates, _ = inputs
                observed = mask.bool().any(-1).cpu().numpy()
                ndvi = observed_ndvi(pixels, mask).cpu().numpy()
                features = encode_observations(encoder, inputs).cpu().numpy()
                days = dates.cpu().numpy()
                pc1 = (features - mean) @ axis
                observations, full = [], []
                parcels = sample['parcel_index'].tolist()
                for day, signal, pca_curve, encoded, valid in zip(days, ndvi, pc1, features, observed):
                    all_days, full_idx = np.unique(day[valid], return_index=True)
                    full.append((all_days, encoded[valid][full_idx]))
                    use = np.flatnonzero(valid & np.isfinite(signal))
                    unique, first = np.unique(day[use], return_index=True)
                    retain = use[first]
                    observations.append((unique, signal[retain], pca_curve[retain], metadata['normalization']))
                proposals = list(pool.map(candidate_example, observations) if pool else map(candidate_example, observations))
                examples = [example for example in proposals if example is not None]
                predicted = iter(decode(examples, infer(examples,
                    network_scores(model, examples, 0, args.device, config.batch_size), packet['count_cost'])))
                for parcel, example, (day, encoded) in zip(parcels, proposals, full):
                    network = next(predicted) if example is not None else ()
                    pelt = refine_flanks(day, encoded, network, penalty=PELT_PENALTY, min_size=PELT_MIN_SIZE)
                    result[str(parcel)] = dict(network=network, pelt=pelt)
                if batch_no % 25 == 0:
                    print(f'CALENDAR_PROGRESS|domain={args.domain}|split={split}|parcels={len(result)}/{len(ids)}', flush=True)
            if set(result) != set(map(str, ids)):
                raise ValueError(f'Calendar did not cover exactly the {split} split')
            records[split] = result
            consistency.extend(dict(split=split, **row) for row in class_consistency(ids, result, labels, config.classes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output.with_name('network_by_class.csv'), list(consistency[0]), consistency)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(expected, records=records, pelt_penalty=PELT_PENALTY,
        pelt_min_size=PELT_MIN_SIZE, pelt_penalty_mode='absolute'), separators=(',', ':')), encoding='utf-8')
    temporary.replace(args.output)
    print(f'CALENDAR_COMPLETE|domain={args.domain}|path={args.output}', flush=True)


def summarize(root):
    summary, classes = [], []
    for arm in ARMS:
        for name, domain in DOMAINS.items():
            if arm == 'network_combination' and name != 'AT1':
                continue
            leaf = root / arm / name
            metrics = json.loads((leaf/'fold_0'/f"test_{domain.replace('/', '_')}.json").read_text(encoding='utf-8'))
            planned = dict(arm=arm, domain=name)
            summary.append(dict(planned, full_macro_f1=metrics['full']['macro_f1'],
                keep_macro_f1=metrics['keep']['macro_f1'], **metrics['structure_statistics']))
            with (root/'detector'/name/'network_by_class.csv').open(newline='', encoding='utf-8') as handle:
                for record in csv.DictReader(handle):
                    if record['split'] != 'test':
                        continue
                    if arm == 'network_combination':
                        record['mean_added_pelt_cuts'] = '0'
                    crop = record['crop']
                    per_class = {f'{view}_f1': metrics[view]['classification_report'][crop]['f1-score']
                                 for view in ('full', 'keep')}
                    classes.append(dict(planned, **record, **per_class))
    write_csv(root/'summary.csv', list(dict.fromkeys(key for row in summary for key in row)), summary)
    write_csv(root/'by_class.csv', list(classes[0]), classes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    calendar = commands.add_parser('calendar')
    calendar.add_argument('--domain', choices=DOMAINS, required=True)
    for name in ('original-source', 'data-root', 'detector', 'output'):
        calendar.add_argument(f'--{name}', type=Path, required=True)
    calendar.add_argument('--device', default='cuda')
    calendar.add_argument('--jobs', type=int, default=4)
    calendar.add_argument('--loader-workers', type=int, default=2)
    report = commands.add_parser('summary')
    report.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'summary':
        summarize(args.root)
    else:
        if args.jobs < 1 or args.loader_workers < 0:
            parser.error('Expected at least one candidate worker and a nonnegative loader worker count')
        torch.set_num_threads(1)
        prepare_calendar(args)


if __name__ == '__main__':
    main()
