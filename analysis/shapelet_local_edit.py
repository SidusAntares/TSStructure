"""Paired validation of local Shapelet edits with a frozen TimeMatch Student."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from analysis.timematch_diagnostic import sha256, write_json
from utils.global_shapelets import cluster_global_shapelets
from utils.guided_segment_refinement import match_shapelet
from utils.source_segment_refinement import SETTINGS, FixedViews, dtw, project, serializable
from utils.timematch_diagnostic import load_final_student


TARGET = 'denmark/32VNH/2017'
TASKS = {
    'AT1_DK1': ('austria/33UVP/2017', '33UVP', -7),
    'FR2_DK1': ('france/31TCJ/2017', '31TCJ', -25),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def choose_match(dates, projected, labels, classes, margin, settings=SETTINGS, min_size=3):
    """Compare the best admissible local match under each of the two hypotheses."""
    candidates = []
    search_settings = dict(settings, dtw_limit=settings['dtw_limit'] + margin)
    for rank, label in enumerate(labels):
        best = None
        for prototype in classes.get(label, ()):
            match = match_shapelet(dates, projected, prototype, min_size, search_settings)
            if match is None:
                continue
            key = (match.distance, -prototype['frequency'], match)
            if best is None or key < best[0]:
                best = key, match, prototype
        if best is not None:
            candidates.append((best[0][0], rank, label, best[1], best[2]))
    candidates.sort(key=lambda item: item[:2])
    if not candidates or candidates[0][0] > settings['dtw_limit']:
        return None, 'no_match'
    if len(candidates) == 2 and candidates[1][0] - candidates[0][0] <= margin:
        return None, 'ambiguous'
    _, _, label, match, prototype = candidates[0]
    return (label, match, prototype), 'edited'


def aligned_prototype(latent, shape, path):
    target_index, prototype_index = path.T
    aligned = np.zeros_like(latent)
    np.add.at(aligned, target_index, shape[prototype_index])
    counts = np.bincount(target_index, minlength=len(latent)).astype(latent.dtype)
    return aligned / counts[:, None]


def apply_local_edit(features, start, stop, shape, bank, alpha):
    """Pull aligned observations toward the prototype in the retained PCA subspace."""
    latent = project(features[start:stop], bank)
    before, path = dtw(latent, shape, return_path=True)
    target_index, prototype_index = path.T
    residual = aligned_prototype(latent, shape, path) - latent
    edited = features.copy()
    edited[start:stop] += alpha * ((residual * bank['scale']) @ bank['basis'])
    corrected = project(edited[start:stop], bank)
    after = float(np.sqrt(np.mean((corrected[target_index] - shape[prototype_index])**2)))
    return edited, before, after


def loader(dataset, indices, cfg):
    return DataLoader(FixedViews(dataset, indices, cfg['seed']), batch_size=cfg['batch_size'],
                      num_workers=cfg['num_workers'],
                      generator=torch.Generator().manual_seed(cfg['seed']))


def read_selected_segments(refinement, eligible):
    selected = {}
    with (refinement / 'parcels.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['parcel'] in eligible:
                selected[row['parcel']] = [s for s in row['segments'] if s['selected']]
    return selected


@torch.inference_mode()
def rebuild_bank(model, dataset, selected, cfg, settings, device, *, allow_empty=False):
    parcels, labels = dataset.get_parcel_indices(), dataset.get_labels()
    rng = np.random.default_rng(cfg['seed'])
    available = np.isin(parcels, list(selected))
    panel = [int(i) for label in np.unique(labels) for i in
             rng.permutation(np.flatnonzero((labels == label) & available))[:settings['reference_per_class']]]
    if not panel:
        raise ValueError('No overlap between historical UDA Source Train and refinement records')
    sequences, records, eligible_dates = [], defaultdict(list), defaultdict(dict)
    for sample in loader(dataset, panel, cfg):
        features = model.spatial_encoder(sample['pixels'].to(device), sample['valid_pixels'].to(device),
                                         sample['extra'].to(device)).cpu().numpy()
        for parcel, label, day, sequence in zip(sample['parcel_index'].tolist(), sample['label'].tolist(),
                                                sample['positions'].numpy(), features):
            sequences.append(sequence[::4])
            eligible_dates[label][parcel] = day
            for part in selected[parcel]:
                left, right = part['first_day'], part['last_day']
                member = sequence[(day >= left) & (day <= right)]
                if len(member) < cfg['pelt_min_size']:
                    continue
                records[label].append(dict(parcel=parcel, shape=member, bounds=[left, right]))
    values = np.concatenate(sequences)
    mean = values.mean(0)
    _, singular, basis = np.linalg.svd(values - mean, full_matrices=False)
    width = settings['projection_dim']
    bank = dict(mean=mean, basis=basis[:width], scale=np.maximum(singular[:width]/np.sqrt(len(values)), .01))
    for members in records.values():
        for member in members:
            member['shape'] = project(member['shape'], bank)
    prototypes, bank['classes'] = cluster_global_shapelets(records, eligible_dates, [], settings, cfg['seed'])
    if not prototypes and not allow_empty:
        raise ValueError('No surviving global Shapelets after source re-encoding')
    return dict(bank, global_prototypes=prototypes, source_panel_parcels=len(panel),
                source_panel_segments=sum(map(len, records.values())))


def metrics(rows, classes):
    from sklearn.metrics import accuracy_score, f1_score, recall_score

    labels = [row['truth'] for row in rows]
    result = {}
    for key in ('original', 'corrected'):
        predicted = [row[key] for row in rows]
        label_ids = list(range(len(classes)))
        result[key] = dict(accuracy=accuracy_score(labels, predicted),
                           macro_f1=f1_score(labels, predicted, labels=label_ids, average='macro', zero_division=0),
                           recall_by_class=dict(zip(classes, recall_score(
                               labels, predicted, labels=label_ids, average=None, zero_division=0).tolist())))
    result['wrong_to_right'] = sum(r['original'] != r['truth'] == r['corrected'] for r in rows)
    result['right_to_wrong'] = sum(r['original'] == r['truth'] != r['corrected'] for r in rows)
    result['prediction_changes'] = sum(r['original'] != r['corrected'] for r in rows)
    return result


def logit_feedback(rows):
    if not rows:
        return None
    truth = np.array([r['truth'] for r in rows])
    index = np.arange(len(rows))
    old = np.asarray([r['original_logits'] for r in rows])
    new = np.asarray([r['corrected_logits'] for r in rows])
    def margins(values):
        scores = values[index, truth]
        values = values.copy()
        values[index, truth] = -np.inf
        return scores - values.max(axis=1)
    changes = margins(new) - margins(old)
    return dict(parcels=len(rows), mean_true_logit_delta=float((new[index, truth]-old[index, truth]).mean()),
                mean_margin_delta=float(changes.mean()), margin_improved=int((changes > 1e-6).sum()),
                margin_declined=int((changes < -1e-6).sum()))


@torch.inference_mode()
def evaluate(model, dataset, cfg, bank, settings, shift, alpha, margin, device, output):
    rows = []
    for index, sample in enumerate(loader(dataset, range(len(dataset)), cfg), 1):
        day = sample['positions'].to(device)
        features = model.spatial_encoder(sample['pixels'].to(device), sample['valid_pixels'].to(device),
                                         sample['extra'].to(device))
        logits = model.decoder(model.temporal_encoder(features, day))
        probs, labels = logits.softmax(-1).topk(2, dim=-1)
        guesses = labels.cpu().tolist()
        original_logits = logits.cpu().tolist()
        values = features.cpu().numpy()
        shifted = sample['positions'].numpy() + shift
        matches, edited, batch_rows = [], [], []
        for i, (parcel, truth, confidence) in enumerate(zip(sample['parcel_index'].tolist(),
                sample['label'].tolist(), probs[:, 0].cpu().tolist())):
            choice, reason = choose_match(shifted[i], project(values[i], bank), guesses[i],
                                          bank['classes'], margin, settings, cfg['pelt_min_size'])
            row = dict(parcel=parcel, truth=truth, original=guesses[i][0], corrected=guesses[i][0],
                       original_logits=original_logits[i], corrected_logits=original_logits[i],
                       top2=guesses[i], original_confidence=confidence, status=reason)
            if choice is not None:
                label, match, prototype = choice
                a, b = match.start, match.stop
                new, before, after = apply_local_edit(values[i], a, b, prototype['shape'], bank, alpha)
                edited.append(new)
                matches.append(i)
                row.update(matched_class=label, prototype=match.prototype, mode=match.mode,
                           first_day=int(shifted[i, a]-shift), last_day=int(shifted[i, b-1]-shift),
                           distance_before=before, distance_after=after)
            batch_rows.append(row)
        if edited:
            changed = features.new_tensor(np.stack(edited))
            changed_logits = model.decoder(model.temporal_encoder(changed, day[matches]))
            for i, prediction, scores in zip(matches, changed_logits.argmax(-1).cpu().tolist(),
                                              changed_logits.cpu().tolist()):
                batch_rows[i]['corrected'] = prediction
                batch_rows[i]['corrected_logits'] = scores
        rows.extend(batch_rows)
        if index % 10 == 0:
            print(f'SHAPELET_EDIT_PROGRESS|parcels={len(rows)}/{len(dataset)}', flush=True)
    matched = [r for r in rows if r['status'] == 'edited']
    result = dict(parcels=len(rows), status=dict(Counter(r['status'] for r in rows)),
                  all=metrics(rows, cfg['classes']), matched=metrics(matched, cfg['classes']) if matched else None)
    result['classes'] = cfg['classes']
    result['logit_matched'] = logit_feedback(matched)
    result['logit_matched_original_errors'] = logit_feedback([r for r in matched if r['original'] != r['truth']])
    result['logit_by_class'] = {name: logit_feedback([r for r in matched if r['truth'] == i])
                                for i, name in enumerate(cfg['classes'])}
    result['flips_by_class'] = {
        name: dict(wrong_to_right=sum(r['original'] != i == r['corrected'] for r in matched if r['truth'] == i),
                   right_to_wrong=sum(r['original'] == i != r['corrected'] for r in matched if r['truth'] == i))
        for i, name in enumerate(cfg['classes'])
    }
    if matched:
        result['mean_distance'] = {key: float(np.mean([r[f'distance_{key}'] for r in matched]))
                                   for key in ('before', 'after')}
        result['matched_to_second_class'] = sum(r['matched_class'] != r['original'] for r in matched)
    with (output / 'paired_predictions.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=tuple(TASKS))
    parser.add_argument('--output_dir', required=True, type=Path)
    parser.add_argument('--data_root', default='/data/user/dataset/timematch_data')
    parser.add_argument('--historical_root', type=Path, default=Path('outputs/timematch_historical_rerun_seed1'))
    parser.add_argument('--refinement_root', type=Path,
                        default=Path('outputs/timematch_segments_merge_diagnostic_3epoch_seed1/four_rounds'))
    parser.add_argument('--alpha', type=float, default=.1)
    parser.add_argument('--margin', type=float, default=.05)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    if not 0 < args.alpha <= 1 or not np.isfinite(args.margin) or args.margin < 0:
        parser.error('alpha must be in (0, 1] and margin must be finite and nonnegative')

    from dataset import PixelSetData
    from models.stclassifier import PseLTae
    from torchvision.transforms import Compose
    from train import create_train_val_test_folds
    from transforms import Normalize, RandomSamplePixels, ToTensor

    source, tile, shift = TASKS[args.task]
    original = args.historical_root / 'source' / f'closedset_source_{tile}_seed1' / 'fold_0/model.pt'
    uda = args.historical_root / 'uda' / f'closedset_timematch_{tile}_to_32VNH_seed1'
    refinement = args.refinement_root / args.task / 'source'
    cfg = read_json(uda / 'train_config.json')
    protocol = read_json(uda / 'closed_set_protocol.json')
    fine = read_json(refinement / 'resolved_config.json')
    expected = dict(source=source, target=TARGET, seed=1, closed_set=True, model='pseltae',
                    epochs=20, output_student=True, num_folds=1)
    if any(cfg.get(k) != v for k, v in expected.items()) or cfg.get('temporal_adapter'):
        raise ValueError('Expected the historical original closed-set TimeMatch configuration')
    if (fine['classes'] != protocol['classes'] or fine['source'] != source or fine.get('temporal_adapter')
            or not fine.get('global_shapelets') or fine['original_source_checkpoint_sha256'] != sha256(original)):
        raise ValueError('Archived source refinement does not match this historical source checkpoint')
    cfg.update(classes=protocol['classes'], pelt_min_size=fine['pelt_min_size'])
    settings = dict(SETTINGS, **fine['refinement_options'])
    device = torch.device(args.device)
    checkpoint = uda / 'fold_0/model.pt'
    student = load_final_student(checkpoint)
    model = PseLTae(input_dim=cfg['input_dim'], num_classes=len(cfg['classes']),
                   with_extra=cfg['with_extra']).to(device)
    model.load_state_dict(student['state_dict'])
    model.eval().requires_grad_(False)

    def dataset(domain, indices=None, transform=None):
        return PixelSetData(args.data_root, domain, cfg['classes'], transform,
                            indices=indices, closed_set=True,
                            combine_spring_and_winter=cfg['combine_spring_and_winter'])

    eligible = {domain: dataset(domain).get_parcel_indices().tolist() for domain in (source, TARGET)}
    if (len(eligible[source]), len(eligible[TARGET])) != (protocol['eligible_source_samples'],
                                                        protocol['eligible_target_samples']):
        raise ValueError('Current dataset counts differ from the archived protocol')
    random.seed(cfg['seed'])
    splits = create_train_val_test_folds([source, TARGET], 1, eligible, cfg['val_ratio'], cfg['test_ratio'])[0]
    selected = read_selected_segments(refinement / 'refinement', splits[source]['train'])
    preprocess = Compose([RandomSamplePixels(cfg['num_pixels']), Normalize(), ToTensor()])
    source_data = dataset(source, set(selected), preprocess)
    validation = dataset(TARGET, splits[TARGET]['val'], preprocess)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f'SHAPELET_EDIT_START|task={args.task}|target_val={len(validation)}|shift={shift}', flush=True)
    bank = rebuild_bank(model, source_data, selected, cfg, settings, device)
    write_json(args.output_dir / 'source_shapelets.json', serializable(bank))
    print(f'SHAPELET_EDIT_BANK|prototypes={len(bank["global_prototypes"])}', flush=True)
    result = evaluate(model, validation, cfg, bank, settings, shift, args.alpha, args.margin, device, args.output_dir)
    result.update(task=args.task, checkpoint_sha256=sha256(checkpoint), partition='val',
                  completed_epochs=20, shift_for_matching=shift, alpha=args.alpha, dtw_margin=args.margin,
                  source_panel_parcels=bank['source_panel_parcels'])
    write_json(args.output_dir / 'summary.json', serializable(result))
    print('SHAPELET_EDIT_COMPLETE|' + json.dumps(result['all']), flush=True)


if __name__ == '__main__':
    main()
