"""Fixed-checkpoint audits and paired plots for the Shapelet combination experiment."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from analysis.segment_event_uda_report import read, write
from utils.combination_shapelet import (bank_summary, find_match, fit_bank, joined_windows,
                                        panel_loader)
from utils.segment_combinations import CombinationProbe
from utils.segment_necessity import _margin
from utils.segment_structure import structure_forward
from utils.segment_training import new_models, prepare, sample_to_device, seed_all
from utils.source_segment_refinement import dtw, project, serializable


def write_json(path, data):
    path.write_text(json.dumps(serializable(data), indent=2), encoding='utf-8')


def view(model, selector, inputs, config, domain):
    return structure_forward(model, selector, *inputs, variant='inshape', full_loss=True,
        penalty=config.pelt_penalty, min_size=config.pelt_min_size, penalty_mode=config.pelt_penalty_mode,
        combination_uda=config.combination_uda, domain=domain)


def load_model(config, checkpoint, final=False):
    from timematch import load_timematch_source_weights
    from utils.combination_shapelet import WHOLE_ROUTES
    model, selector = new_models(config)
    packet = torch.load(checkpoint, map_location='cpu', weights_only=False)
    expected = 'student' if final else 'source_structure'
    if packet.get('role') != expected or packet.get('completed_epochs') != 20:
        raise ValueError(f'Expected the epoch-20 {expected}: {checkpoint}')
    if not final and (packet.get('source') != config.source or not packet.get('combination_guarded')
                      or packet.get('original_source_checkpoint_sha256') != config.original_source_checkpoint_sha256
                      or packet.get('pelt_penalty') != config.pelt_penalty):
        raise ValueError(f'Mismatched source combination checkpoint: {checkpoint}')
    load_timematch_source_weights(model, packet['state_dict'], allow_shared_init=(
        not final and getattr(config, 'combination_uda', None) in WHOLE_ROUTES))
    selector.load_state_dict(packet['selector_state_dict'])
    return model.eval(), selector.eval()


def covers(dates, segments, kept, window):
    left, right = window
    desired = (dates >= left) & (dates <= right)
    covered = kept[segments]
    overlap = (desired & covered).sum()
    return overlap >= .9 * desired.sum() and overlap >= .5 * (desired | covered).sum()


@torch.no_grad()
def audit(config):
    from timematch import estimate_temporal_shift
    from train_segment_timematch import validate_source
    validate_source(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config, splits = prepare(config)
    model, selector = load_model(config, config.structure_checkpoint)
    fine_splits = read(Path(config.structure_checkpoint).parent.parent/'split_indices.json')
    source_splits = {config.source: {
        'train': set(splits[config.source]['train']) & set(fine_splits[config.source]['train']),
        'val': set(splits[config.source]['val']) & set(fine_splits[config.source]['val']),
    }}
    source_training = panel_loader(config, source_splits, config.source, 'train', 128)
    bank = fit_bank(model, selector, config, source_training)
    write_json(out/'shapelets.json', bank_summary(bank, curves=True))
    source_validation = panel_loader(config, source_splits, config.source, 'val', 48)
    target_validation = panel_loader(config, splits, config.target, 'val', 48)
    shift = estimate_temporal_shift(model, target_validation, torch.device(config.device),
        min_shift=-config.max_temporal_shift, max_shift=config.max_temporal_shift,
        sample_size=min(config.sample_size, len(target_validation)), shift_estimator='IS',
        log_target_labels=False, progress_bar='off')
    write_json(out/'panel.json', dict(target_to_source_shift=shift, classes=config.classes,
        **{key: bank[key] for key in ('mean', 'basis', 'scale')}))
    figures, rows = {}, []
    for domain, loader in ((config.source, source_validation), (config.target, target_validation)):
        is_source = domain == config.source
        for sample in loader:
            inputs = sample_to_device(sample, config.device)
            dates = inputs[2]
            full, keep, info = view(model, selector, inputs, config, 'source' if is_source else 'target')
            pseudo_logits = full
            if not is_source:
                pseudo_logits = model(*inputs[:2], dates+shift, inputs[3])
            classes = sample['label'].to(config.device)
            pseudo = pseudo_logits.argmax(1)
            probe = CombinationProbe(model, info['features'], dates, info['valid_time'])
            options = info['combination']
            for i, (parcel, truth, guess) in enumerate(zip(sample['parcel_index'].tolist(), classes.tolist(), pseudo.tolist())):
                valid = info['valid_time'][i]
                day = dates[i, valid].cpu().numpy()
                ids = info['segments'][i, valid].cpu().numpy()
                shape = project(info['features'][i, valid].cpu().numpy(), bank)
                picked = info['gate'][i, 0].cpu().numpy()
                proposals = options['proposals'][i, options['unique'][i]].cpu().numpy()
                windows = joined_windows(ids, picked)
                row = dict(domain=domain, parcel=parcel, truth=config.classes[truth], pseudo=config.classes[guess],
                           keep_margin=float(_margin(keep[i:i+1], classes[i:i+1])[0]),
                           keep_prediction=int(keep[i].argmax()), unique_proposals=len(proposals))
                if is_source:
                    alternatives = [np.arange(len(picked)) == k for k in np.flatnonzero(picked)]
                    alternatives += [p for p in proposals if not np.array_equal(p, picked)
                        and abs(p[ids].mean()-picked[ids].mean()) <= .15
                        and np.count_nonzero(p[ids] & picked[ids]) >= .25 * np.count_nonzero(picked[ids])]
                    masks = torch.zeros(len(keep), len(alternatives), dates.size(1),
                                        dtype=torch.bool, device=dates.device)
                    masks[i, :, valid] = torch.as_tensor(np.asarray(alternatives)[:, ids], device=dates.device)
                    enabled = masks.any(2)
                    logits = probe.logits(masks, enabled)[i]
                    margins = _margin(logits, classes[i].expand(len(logits)))
                    singles = int(picked.sum())
                    row['best_single_margin'] = float(margins[:singles].max())
                    row['best_alternative_margin'] = float(margins[singles:].max()) if len(margins) > singles else None
                else:
                    cache = {}
                    closest = {}
                    shifted = day+shift
                    for role, label in (('pseudo', guess), ('true', truth)):
                        rival_scores = pseudo_logits[i].clone()
                        rival_scores[label] = -torch.inf
                        rival = int(rival_scores.argmax())
                        for method, joint in (('independent', False), ('joint', True)):
                            name = f'{role}_{method}'
                            match = find_match(shifted, shape, windows, bank, label, joint=joint,
                                               retained=int(picked[ids].sum()), cache=cache)
                            negative = find_match(shifted, shape, windows, bank, rival, joint=joint,
                                                  retained=int(picked[ids].sum()), cache=cache)
                            closest[name] = match
                            row[name+'_parts'] = len(match.parts) if match else 0
                            row[name+'_cost'] = match.cost if match else None
                            row[name+'_rival_cost'] = negative.cost if negative else None
                            row[name+'_credible'] = bool(match and (not negative or match.cost+.02 < negative.cost))
                        if role == 'true' and closest['true_joint'] and sum(v['truth'] == truth for v in figures.values()) < 2:
                            match = closest['true_joint']
                            negative = find_match(shifted, shape, windows, bank, rival,
                                                  retained=int(picked[ids].sum()), cache=cache)
                            figures[parcel] = dict(truth=truth, rival=rival, dates=day, selected=picked[ids],
                                parts=[(a, b, int(key[0])) for _, a, b, key in match.parts],
                                rival_parts=[(a, b, int(key[0])) for _, a, b, key in negative.parts] if negative else [])
                calendar = day + (0 if is_source else shift)
                references = []
                candidate_windows = joined_windows(ids, np.ones_like(picked))
                for p in bank['prototypes'].get(truth, {}).values():
                    bounds = (p['bounds'][0][1], p['bounds'][1][1])
                    if np.count_nonzero((calendar >= bounds[0]) & (calendar <= bounds[1])) >= 3:
                        references.append(bounds)
                row['reference_count'] = len(references)
                row['reference_single'] = row['reference_candidate_union'] = 0
                row['reference_in_proposal'] = row['reference_selected'] = 0
                for bounds in references:
                    feasible = [np.isin(np.arange(len(picked)), ids[a:b]) for a, b in candidate_windows]
                    row['reference_single'] += any(covers(calendar, ids, p, bounds)
                                                   for p in feasible if p.sum() == 1)
                    row['reference_candidate_union'] += any(covers(calendar, ids, p, bounds) for p in feasible)
                    row['reference_in_proposal'] += any(any((w <= p).all() and covers(calendar, ids, w, bounds)
                        for w in feasible) for p in proposals)
                    row['reference_selected'] += any((w <= picked).all() and covers(calendar, ids, w, bounds)
                                                     for w in feasible)
                rows.append(row)
    write(out/'parcel_diagnostics.csv', rows)
    write_json(out/'cases.json', figures)
    summary = []
    for domain in (config.source, config.target):
        for crop in config.classes:
            subset = [r for r in rows if r['domain'] == domain and r['truth'] == crop]
            stats = dict(domain=domain, crop=crop, samples=len(subset))
            for key in dict.fromkeys(key for r in subset for key in r):
                values = [r[key] for r in subset if isinstance(r.get(key), (int, float, bool))]
                if values and (key.startswith(('reference_', 'pseudo_', 'true_', 'best_')) or key == 'keep_margin'):
                    stats[key] = np.mean(values)
            summary.append(stats)
    write(out/'diagnostics.csv', summary)


def plot_case(output, crop, day, prototypes, case, record):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analysis.segment_structure_visualization import ifft_display
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    fig.suptitle(f'{crop}  |  target parcel {record["parcel"]}  |  {record["route"]}')
    for ax, state in zip(axes, ('before', 'after')):
        for a, b, prototype_id in case['parts']:
            p = prototypes[prototype_id]
            for dates, values, color, label in (
                    (np.asarray(p['dates'])-record['shift'], np.asarray(p['shape'])[:, 0], 'C0', 'Source medoid'),
                    (day[a:b], record[state][a:b], 'C1', 'Target matched observations')):
                x, y = ifft_display(dates, values)
                ax.plot(x, y, color=color, label=label)
                ax.scatter(dates, values, color=color, s=9, alpha=.45)
            ax.axvspan(day[a], day[b-1], color='C1', alpha=.10)
        for a, b in record['selected_spans']:
            ax.axvspan(a, b, color='C2', alpha=.10)
        ax.set_ylabel(f'{state.title()} transform\nShared source PC1')
        handles, names = ax.get_legend_handles_labels()
        ax.legend(dict(zip(names, handles)).values(), dict.fromkeys(names), loc='best')
    axes[-1].set_xlabel('Original target observation day')
    fig.savefig(output, dpi=140)
    plt.close(fig)


@torch.no_grad()
def report(root, data, task=None):
    from types import SimpleNamespace
    result, classes, plots, alignment_rows = [], [], [], []
    fingerprints = {}
    leaves = sorted(root.glob('uda/*/*/resolved_config.json'))
    for cfg_path in leaves:
        leaf = cfg_path.parent
        task_name, route = leaf.parent.name, leaf.name
        if task and task_name != task:
            continue
        cfg = SimpleNamespace(**read(cfg_path))
        cfg.data_root = data
        fold = leaf/'fold_0'
        tested = read(fold/'tested_checkpoint.json')
        metrics = read(fold/f'test_{cfg.target.replace("/", "_")}.json')
        if tested['completed_epochs'] != 20 or tested['role'] != 'student':
            raise ValueError(f'Invalid test checkpoint: {fold}')
        fingerprint = (tested['structure_initial_sha256'], cfg.classes,
                       read(leaf/'evaluation_split_indices.json'))
        if fingerprints.setdefault(task_name, fingerprint) != fingerprint:
            raise ValueError(f'Inconsistent checkpoint or evaluation split: {leaf}')
        with (fold/'structure_uda.csv').open(encoding='utf-8') as stream:
            history = list(csv.DictReader(stream))
        result.append(dict(task=task_name, route=route, keep_f1=metrics['keep']['macro_f1'],
            full_f1=metrics['full']['macro_f1'], shift=history[-1]['target_to_source_shift'],
            source_checkpoint=tested['structure_initial_sha256']))
        for i, crop in enumerate(cfg.classes):
            for j, predicted in enumerate(cfg.classes):
                classes.append(dict(task=task_name, route=route, crop=crop, predicted=predicted,
                    keep_f1=metrics['keep']['classification_report'][crop]['f1-score'],
                    full_f1=metrics['full']['classification_report'][crop]['f1-score'],
                    keep_count=metrics['keep']['confusion_matrix'][i][j],
                    full_count=metrics['full']['confusion_matrix'][i][j]))
        if route not in ('B', 'C', 'E'):
            continue
        for line in (fold/'combination_alignment.jsonl').read_text(encoding='utf-8').splitlines():
            epoch = json.loads(line)
            alignment_rows.extend(dict(task=task_name, route=route, epoch=epoch['epoch'],
                crop=cfg.classes[int(label)], **counts) for label, counts in epoch['classes'].items())
        directory = root/'fixed'/task_name
        cases = read(directory/'cases.json')
        panel = read(directory/'panel.json')
        bank = {key: np.asarray(panel[key]) for key in ('mean', 'basis', 'scale')}
        prototypes = {p['id']: p for p in read(directory/'shapelets.json')['global_prototypes']}
        splits = read(leaf/'split_indices.json')
        ids = [int(i) for i in cases]
        if not ids:
            continue
        if not set(ids) <= set(splits[cfg.target]['val']):
            raise ValueError('Plot parcels must come from the locked target validation panel')
        subset = {cfg.target: dict(val=ids)}
        seed_all(cfg.seed)
        loader = panel_loader(cfg, subset, cfg.target, 'val', len(ids))
        model, selector = load_model(cfg, fold/'model.pt', final=True)
        for sample in loader:
            inputs = sample_to_device(sample, cfg.device)
            _, _, info = view(model, selector, inputs, cfg, 'target')
            for i, parcel in enumerate(sample['parcel_index'].tolist()):
                case = cases[str(parcel)]
                valid = info['valid_time'][i]
                day = inputs[2][i, valid].cpu().numpy()
                if not np.array_equal(day, case['dates']):
                    raise ValueError(f'Observed dates changed for locked parcel {parcel}')
                raw = info['raw_features'][i, valid].cpu().numpy()
                transformed = info['features'][i, valid].cpu().numpy()
                selected = info['gate'][i, 0][info['segments'][i, valid]].cpu().numpy()
                starts = np.flatnonzero(selected & ~np.r_[False, selected[:-1]])
                ends = np.flatnonzero(selected & ~np.r_[selected[1:], False])
                row = dict(task=task_name, route=route, parcel=parcel, crop=cfg.classes[case['truth']],
                    fixed_mask_iou=float((selected & case['selected']).sum()/(selected | case['selected']).sum()))
                for cohort, parts in (('same', case['parts']), ('rival', case['rival_parts'])):
                    for state, array in (('before', raw), ('after', transformed)):
                        row[f'{cohort}_{state}_dtw'] = (float(np.mean([
                            dtw(array[a:b], np.asarray(prototypes[k]['features'])) for a, b, k in parts]))
                            if parts else None)
                plots.append(row)
                folder = root/'visualization'/task_name/route
                folder.mkdir(parents=True, exist_ok=True)
                observation = dict(row, shift=panel['target_to_source_shift'], before=project(raw, bank)[:, 0],
                    after=project(transformed, bank)[:, 0], selected_spans=list(zip(day[starts], day[ends])))
                plot_case(folder/f'{row["crop"]}_{parcel}.png', row['crop'], day, prototypes, case, observation)
    if not result:
        raise ValueError(f'No UDA results: {root}')
    write(root/'summary.csv', result)
    write(root/'by_class.csv', classes)
    write(root/'alignment_training.csv', alignment_rows)
    write(root/'alignment_pairs.csv', plots)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    mode = args.pop(0)
    if mode == 'audit':
        from train_segment_timematch import build_config
        audit(build_config(args))
    elif mode == 'report':
        report(Path(args[0]), args[1])
    else:
        raise ValueError(f'Unknown mode: {mode}')


if __name__ == '__main__':
    main()
