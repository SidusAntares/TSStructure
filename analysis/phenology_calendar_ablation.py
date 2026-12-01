"""Reproduce the paired TimeMatch calendar-input ablation from returned artifacts."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import pickle

import numpy as np
import torch
import zarr

from analysis.phenology_explanation import DOMAINS
from analysis.phenology_gap_experiment import (
    EPOCHS, MODALITIES, compare, curves_by_mode, decode, peer_targets,
    read_parcels, scores, source_ids, train_mode,
)
from models.phenology_gap_detector import GapDetector
from utils.label_utils import get_code_to_class
from utils.pelt_feature_cache import _build_frozen_model


class RawParcelDataset:
    """Read the same closed-set parcel order and raw arrays as PixelSetData."""

    def __init__(self, root, domain, protocol):
        self.folder = root / domain
        self.classes = protocol['classes']
        with (self.folder / 'meta' / 'metadata.pkl').open('rb') as stream:
            metadata = pickle.load(stream)
        country = domain.split('/')[0]
        mapping = get_code_to_class(country, protocol['combine_spring_and_winter'])
        label_order = {name: i for i, name in enumerate(self.classes)}
        self.rows = []
        for index, parcel in enumerate(metadata['parcels']):
            code = int(parcel['label']) if country == 'austria' else parcel['label']
            name = mapping.get(code)
            if name in label_order:
                self.rows.append((index, label_order[name]))
        if len(self.rows) != protocol['eligible_source_samples']:
            raise ValueError('Raw metadata and archive disagree on the closed-set parcel population')
        origin = self.date(metadata['start_date'])
        self.days = np.array([abs((self.date(day) - origin).days) for day in metadata['dates']])

    @staticmethod
    def date(value):
        return datetime.strptime(str(value), '%Y%m%d')

    def get_parcel_indices(self):
        return np.array([p for p, _ in self.rows])

    def get_labels(self):
        return np.array([y for _, y in self.rows])

    def __getitem__(self, index):
        parcel, label = self.rows[index]
        pixels = zarr.load(str(self.folder / 'data' / f'{parcel}.zarr'))
        return {'pixels': pixels, 'valid_pixels': np.ones((pixels.shape[0], pixels.shape[-1]), np.float32),
                'positions': self.days, 'label': label}


def recover_source(root, name, domain):
    leaf = root / name
    protocol = json.loads((leaf / 'closed_set_protocol.json').read_text(encoding='utf-8'))
    packet = torch.load(leaf / 'fold_0/model.pt', map_location='cpu', weights_only=False)
    config = json.loads((leaf / 'resolved_config.json').read_text(encoding='utf-8'))
    if (not packet['finetune_ltae_only'] or packet['source'] != domain
            or packet['source_init'] != 'checkpoint'
            or not packet['original_source_checkpoint_sha256']
            or packet['original_source_checkpoint_sha256'] != config['original_source_checkpoint_sha256']):
        raise ValueError('Expected PSE preserved by LTAE-only finetuning from Original Source')
    model = _build_frozen_model(len(protocol['classes']))
    prefix = 'spatial_encoder.'
    model.spatial_encoder.load_state_dict(
        {key[len(prefix):]: tensor for key, tensor in packet['state_dict'].items() if key.startswith(prefix)},
        strict=True)
    return protocol, model.spatial_encoder, packet['original_source_checkpoint_sha256']


def load_gap_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = GapDetector(calendar=checkpoint.get('calendar', True)).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    return model, checkpoint


def standardized(inputs, checkpoint):
    return {index: ((signal - checkpoint['mean']) / checkpoint['scale']).astype(np.float32)
            for index, signal in inputs.items()}


def restored_cuts(test, curves, path, args):
    model, checkpoint = load_gap_model(path, args.device)
    inputs = standardized(curves, checkpoint)
    return decode(test, scores(model, test, inputs, args.device, args.batch_size), checkpoint['threshold'])


def shuffle_probe(args, test, curves, checkpoint_path):
    model, checkpoint = load_gap_model(checkpoint_path, args.device)
    inputs = standardized(curves, checkpoint)
    selected = np.random.default_rng(20261130).choice(len(test), min(96, len(test)), replace=False)
    rows = [test[i] for i in sorted(selected)]
    rng = np.random.default_rng(31)
    shuffled = {p.index: rng.permutation(inputs[p.index]) for p in rows}
    before = decode(rows, scores(model, rows, inputs, args.device, args.batch_size), checkpoint['threshold'])
    after = decode(rows, scores(model, rows, shuffled, args.device, args.batch_size), checkpoint['threshold'])
    retained = sum(len(set(cuts).intersection(after[index])) for index, cuts in before.items())
    return retained, sum(map(len, before.values()))


def cut_summary(test, predictions):
    counts = [len(cuts) for cuts in predictions.values()]
    frequency = Counter(cut for cuts in predictions.values() for cut in cuts)
    day, count = frequency.most_common(1)[0] if frequency else (None, 0)
    return dict(**compare(test, predictions), mean_cuts=float(np.mean(counts)),
                no_cuts=counts.count(0), above_five=sum(n > 5 for n in counts),
                common_date=day, common_date_parcels=count)


def write_reports(output, args, test, curves, results, thresholds):
    with (output / 'cuts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('parcel', 'crop', *results))
        for row in test:
            writer.writerow((row.index, row.crop, *(' '.join(f'{cut:g}' for cut in method[row.index])
                                                   for method in results.values())))
    metrics = {}
    for method, cuts in results.items():
        summary = cut_summary(test, cuts)
        summary['threshold'] = thresholds.get(method)
        if method.endswith('_e10'):
            mode = 'pse_pc1' if 'pse_pc1' in method else 'ndvi'
            summary['shuffle_retained'], summary['shuffle_start'] = shuffle_probe(
                args, test, curves[mode], output / f'{method}.pt')
        metrics[method] = summary
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=DOMAINS, required=True)
    for name in ('data-root', 'frozen-root', 'returned-root', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    args.seed, args.batch_size, args.count_weight, args.peer_weight = 1, 64, .2, .15
    if args.device == 'cpu':
        torch.set_num_threads(1)
    domain = DOMAINS[args.domain]
    protocol, encoder, digest = recover_source(args.frozen_root, args.domain, domain)
    dataset = RawParcelDataset(args.data_root, domain, protocol)
    ids = source_ids(dataset, protocol, (1536, 256, 512), args.seed)
    lookup = {int(index): i for i, index in enumerate(dataset.get_parcel_indices())}
    returned = args.returned_root / args.domain
    with (returned / 'cuts.csv').open(newline='', encoding='utf-8') as stream:
        original = list(csv.DictReader(stream))
    print(f'START|domain={args.domain}|original_pse_source={digest}', flush=True)
    rows = []
    for split, indices in zip(('test', 'train', 'val'), (ids[2], ids[0], ids[1])):
        parsed = read_parcels(dataset, encoder.to(args.device), indices, lookup, args.device, 1, split)
        rows.append(parsed)
        print(f'PROFILES|domain={args.domain}|{split}|n={len(parsed)}', flush=True)
        if split == 'test':
            if ([p.index for p in parsed] != [int(p['parcel']) for p in original]
                    or any(p.rule != tuple(map(float, old['rule'].split()))
                           or (p.reference is not None) != (old['reference_available'] == 'True')
                           for p, old in zip(parsed, original))):
                raise ValueError('The reconstructed test parcels or rule references differ from the returned data')
            pca = np.load(returned / 'pse_pc1.npz')
            projection = (pca['mean'], pca['axis'])
            for mode, signals in curves_by_mode(parsed, projection).items():
                name = f'{mode}_e10'
                recovered = restored_cuts(parsed, signals, returned / f'{name}.pt', args)
                exact = sum(recovered[p.index] == tuple(map(float, old[name].split()))
                            for p, old in zip(parsed, original))
                print(f'REPRODUCE|{name}|exact={exact}/{len(parsed)}', flush=True)
                if exact < .99 * len(parsed):
                    raise ValueError(f'Cannot reproduce returned {mode} outputs on the reconstructed inputs')
    test, fit, val = rows
    train = [p for p in fit if p.reference is not None]
    peers = peer_targets(train)
    curves = curves_by_mode(fit + val + test, projection)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {'rule': {parcel.index: parcel.rule for parcel in test}}
    thresholds = {}
    for mode in MODALITIES:
        for calendar in (True, False):
            name = f'{mode}_{"with_calendar" if calendar else "without_calendar"}'
            predictions, calibrated = train_mode(args, train, val, test, curves[mode], peers, name,
                                                args.output, calendar=calendar)
            results.update(predictions)
            thresholds.update(calibrated)
    write_reports(args.output, args, test, curves, results, thresholds)
    print(f'COMPLETE|domain={args.domain}|out={args.output}', flush=True)


if __name__ == '__main__':
    main()
