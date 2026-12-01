"""Evaluate matched test parcels before and after TimeMatch in the selector study."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from analysis.segment_cut_transfer import candidate_edges
from analysis.segment_structure_visualization import _date, checkpoint_digest, fit_projection, ifft_display, write_json


TASK_DOMAINS = {
    'AT1_DK1': ('austria/33UVP/2017', 'denmark/32VNH/2017'),
    'FR1_FR2': ('france/30TXT/2017', 'france/31TCJ/2017'),
    'DK1_AT1': ('denmark/32VNH/2017', 'austria/33UVP/2017'),
}
RUNS = ('S0', 'S1', 'S2', 'S3')
STAGES = ('before_uda', 'after_uda')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matched_test_ids(routes, source, target):
    """Intersect test IDs across runs and all applicable training stages."""
    pools = {source: [], target: []}
    for fine, uda, evaluation in routes:
        for domain in pools:
            training_splits = [uda[domain]]
            if domain == source or domain in fine:
                training_splits.append(fine[domain])
            for parts in training_splits:
                train, val, test = (set(parts[name]) for name in ('train', 'val', 'test'))
                if train & val or train & test or val & test:
                    raise ValueError(f'Overlapping training, validation and test IDs for {domain}')
                pools[domain].append(test)
            tested = set(evaluation[domain]['test'])
            if not tested.issubset(uda[domain]['test']):
                raise ValueError(f'Evaluation test IDs must be held out of UDA for {domain}')
            pools[domain].append(tested)
    return {domain: set.intersection(*held_out) for domain, held_out in pools.items()}


def retention(segments, gate):
    """Read the physical selection and count its contiguous runs."""
    selected = int(gate.sum())
    retained = gate[segments]
    regions = int(gate[0]) + int((gate[1:] & ~gate[:-1]).sum())
    return dict(candidates=len(gate), selected=selected, coverage=float(retained.mean()),
                disjoint=regions > 1, all_selected=selected == len(gate), retained=retained)


def shared_draws(dates, parcel, seed, dates_per_draw, repeats):
    """Sample without replacement using a run- and stage-independent seed."""
    if len(dates) <= dates_per_draw:
        return np.empty((0, dates_per_draw), dtype=int)
    rng = np.random.default_rng([seed, int(parcel)])
    return np.stack([np.sort(rng.choice(len(dates), dates_per_draw, replace=False))
                     for _ in range(repeats)])


def sampled_iou(left, right):
    """Compute Jaccard overlap of selected dates on the shared observation support."""
    left_dates, left_kept = left
    right_dates, right_kept = right
    common = np.intersect1d(left_dates, right_dates)
    a = np.intersect1d(left_dates[left_kept], common)
    b = np.intersect1d(right_dates[right_kept], common)
    union = np.union1d(a, b)
    return len(np.intersect1d(a, b)) / len(union) if len(union) else None


def mean(values):
    finite = [value for value in values if value is not None]
    return float(np.mean(finite)) if finite else None


def read_stage(leaf):
    config_path = leaf / 'resolved_config.json'
    if not config_path.exists():
        config_path = leaf / 'config.json'
    split_path = leaf / 'split_indices.json'
    return SimpleNamespace(leaf=leaf, config=read_json(config_path), splits=read_json(split_path),
                           checkpoint=leaf / 'fold_0' / 'model.pt', split_path=split_path)


def read_route(args, run):
    leaf = args.root / 'selector' / args.task / run
    fine, uda = leaf / 'finetune', leaf / 'uda'
    if run == 'S1':
        fine, uda = args.archive_source / args.task.split('_')[0], args.archive_uda / args.task / 'A'
    if run == 'S3' and not fine.exists():
        fine = leaf.parent / 'S2' / 'finetune'
    if run == 'S0' and args.s0_source is not None:
        fine, uda = args.s0_source, args.s0_uda
    before, after = read_stage(fine), read_stage(uda)
    before.sha256, after.sha256 = (checkpoint_digest(stage.checkpoint) for stage in (before, after))
    evaluation_path = after.leaf / 'evaluation_split_indices.json'
    if not evaluation_path.exists():
        evaluation_path = after.split_path
    evaluation = read_json(evaluation_path)
    source, target = TASK_DOMAINS[args.task]
    if before.config['source'] != source or (after.config['source'], after.config['target']) != (source, target):
        raise ValueError(f'{run} checkpoint domains do not match {args.task}')
    for stage in (before, after):
        config = stage.config
        if (config['variant'] != 'inshape' or config.get('segment_combinations', False) != (run != 'S0')
                or config.get('combination_guarded', False) != (run != 'S0')):
            raise ValueError(f'{run} selector config mismatch: {stage.leaf}')
    linked = after.config.get('structure_checkpoint_sha256')
    tested_path = after.checkpoint.parent / 'tested_checkpoint.json'
    if tested_path.exists():
        tested = read_json(tested_path)
        if tested['sha256'] != after.sha256:
            raise ValueError(f'Final Student differs from the tested checkpoint: {after.checkpoint}')
        tested_initial = tested.get('structure_initial_sha256')
        if tested_initial and tested_initial != before.sha256:
            raise ValueError(f'Final Student was initialized from a different checkpoint: {before.checkpoint}')
        linked = linked or tested_initial
    if linked and linked != before.sha256:
        raise ValueError(f'Final Student was initialized from a different checkpoint: {before.checkpoint}')
    return SimpleNamespace(run=run, stages=(before, after), evaluation=evaluation,
                           evaluation_path=evaluation_path, initialization_verified=bool(linked))


def load_stage(stage, name, device):
    import torch
    from utils.segment_training import new_models

    cfg = SimpleNamespace(**stage.config)
    cfg.device = device
    cfg.num_classes = len(cfg.classes)
    packet = torch.load(stage.checkpoint, map_location='cpu', weights_only=False)
    expected = 'source_structure' if name == STAGES[0] else 'student'
    if packet.get('role') != expected or packet.get('completed_epochs') != 20 or packet.get('variant') != 'inshape':
        raise ValueError(f'Expected the epoch-20 INSHAPE {expected}: {stage.checkpoint}')
    model, selector = new_models(cfg)
    model.load_state_dict(packet['state_dict'], strict=True)
    selector.load_state_dict(packet['selector_state_dict'], strict=True)
    shift = 0 if name == STAGES[0] else int(packet['source_to_target_shift'])
    return model.eval(), selector.eval(), shift


def build_dataset(domain, ids, args, cfg):
    from dataset import PixelSetData
    from transforms import Normalize, ToTensor
    from torchvision.transforms import Compose

    return PixelSetData(str(args.data_root), domain, cfg['classes'], Compose([Normalize(), ToTensor()]),
                        indices=ids, closed_set=cfg['closed_set'], with_extra=cfg['with_extra'],
                        combine_spring_and_winter=cfg.get('combine_spring_and_winter', False))


def chosen_ids(dataset, classes, seed, count):
    parcels, labels = dataset.get_parcel_indices(), dataset.get_labels()
    return [np.random.default_rng([seed, label]).permutation(parcels[labels == label])[:count].tolist()
            for label in range(len(classes))]


def project_training_features(routes, args):
    from analysis.segment_structure_visualization import _batch

    source, _ = TASK_DOMAINS[args.task]
    stage = routes[0].stages[0]
    training_ids = set.intersection(*(set(current.splits[source]['train'])
                                      for route in routes for current in route.stages))
    dataset = build_dataset(source, training_ids, args, stage.config)
    if not len(dataset):
        raise ValueError('The compared routes have no shared source training parcels for the display projection')
    model, _, _ = load_stage(stage, STAGES[0], args.device)
    selected = np.random.default_rng(args.seed).permutation(len(dataset))[:args.pca_parcels]
    features = []
    for index in selected:
        pixels, mask, _, extra = _batch(dataset[int(index)], args.device)
        valid = mask[0].bool().any(-1)
        encoded = model.spatial_encoder(pixels, mask, extra)[0, valid]
        if len(encoded):
            features.append(encoded.cpu().numpy())
    return fit_projection(features), dataset.get_parcel_indices()[selected].tolist()


def infer(model, selector, stage, domain, batch, shift, full):
    from utils.segment_structure import structure_forward

    cfg = stage.config
    pixels, mask, dates, extra = batch
    return structure_forward(model, selector, pixels, mask, dates + shift, extra,
                             variant=cfg['variant'], deterministic=True, full_loss=full,
                             penalty=cfg['pelt_penalty'], min_size=cfg['pelt_min_size'],
                             penalty_mode=cfg['pelt_penalty_mode'],
                             combination_uda=cfg.get('combination_uda'), domain=domain)


def batches(dataset, args):
    from dataset import GroupByShapesBatchSampler
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_sampler=GroupByShapesBatchSampler(dataset, args.batch_size),
                      num_workers=args.num_workers)


def evaluate_stage(route, stage, name, datasets, plot_ids, sample_ids, projection, args):
    import torch
    from utils.segment_training import sample_to_device

    model, selector, source_shift = load_stage(stage, name, args.device)
    center, component = projection
    results = {}
    for domain, dataset in datasets.items():
        records, panels, trials = {}, {}, {}
        shift = source_shift if domain == 'source' else 0
        calendar_offset = _date(dataset.metadata['start_date']).toordinal()
        for batch_index, sample in enumerate(batches(dataset, args)):
            inputs = sample_to_device(sample, args.device)
            full, keep, info = infer(model, selector, stage, domain, inputs, shift, full=True)
            observed, segments, gates, candidates = (info[key].cpu().numpy()
                for key in ('valid_time', 'segments', 'gate', 'candidate_count'))
            full_preds, keep_preds = full.argmax(-1).cpu().tolist(), keep.argmax(-1).cpu().tolist()
            for row, (parcel, label) in enumerate(zip(sample['parcel_index'].tolist(), sample['label'].tolist())):
                valid = observed[row]
                parcel_segments = segments[row, valid]
                gate = gates[row, 0, :candidates[row]] >= .5
                selected = retention(parcel_segments, gate)
                retained = selected.pop('retained')
                records[parcel] = dict(label=label, full=full_preds[row], keep=keep_preds[row], **selected)
                if parcel not in plot_ids[domain] and parcel not in sample_ids[domain]:
                    continue
                dates = sample['positions'][row].numpy()[valid]
                if parcel in plot_ids[domain]:
                    spatial = info.get('raw_features', info['features'])[row].cpu().numpy()[valid]
                    panels[parcel] = dict(dates=(dates + calendar_offset).tolist(), segments=parcel_segments.tolist(),
                                         gate=gate.tolist(), curve=((spatial - center) @ component).tolist(),
                                         **records[parcel])
                if parcel not in sample_ids[domain]:
                    continue
                draws = shared_draws(dates, parcel, args.seed, args.dates, args.repeats)
                if not len(draws):
                    continue
                indices = torch.as_tensor(np.flatnonzero(valid)[draws], device=inputs[0].device)
                short = tuple(item[row, indices] for item in inputs[:3])
                short = (*short, inputs[3][row:row+1].expand(len(draws), -1))
                _, _, short_info = infer(model, selector, stage, domain, short, shift, full=False)
                short_segments = short_info['segments'].cpu().numpy()
                short_gates = short_info['gate'][:, 0].cpu().numpy() >= .5
                trials[parcel] = dict(full=(dates, retained),
                    draws=[(dates[draw], gate_row[segment_row])
                           for draw, gate_row, segment_row in zip(draws, short_gates, short_segments)])
            if batch_index % 100 == 0:
                print(f'FOLLOWUP_REPORT|task={args.task}|run={route}|stage={name}|domain={domain}|seen={len(records)}/{len(dataset)}',
                      flush=True)
        if set(records) != set(dataset.get_parcel_indices()):
            raise ValueError(f'{route} {name} {domain} did not score all matched holdout parcels')
        results[domain] = dict(records=records, panels=panels, trials=trials, shift=shift)
    return results


def summarize(records, trials, counterpart=None, label=None):
    from sklearn.metrics import f1_score

    parcels = [parcel for parcel, row in records.items() if label is None or row['label'] == label]
    rows = [records[parcel] for parcel in parcels]
    all_rows = list(records.values())
    truth = [row['label'] for row in all_rows]
    score_labels = [label] if label is not None else sorted(set(truth))
    own_trials = [trials[parcel] for parcel in parcels if parcel in trials]
    metrics = dict(parcels=len(rows))
    for name in ('keep', 'full'):
        metrics[f'{name}_f1'] = (float(f1_score(truth, [row[name] for row in all_rows], labels=score_labels,
                                              average='macro', zero_division=0)) if rows else None)
    metrics.update(all_selected_rate=mean(row['all_selected'] for row in rows),
                   disjoint_selection_rate=mean(row['disjoint'] for row in rows),
                   observation_coverage=mean(row['coverage'] for row in rows),
                   mean_candidate_segments=mean(row['candidates'] for row in rows),
                   mean_selected_segments=mean(row['selected'] for row in rows),
                   stability_parcels=len(own_trials),
                   full_to_sampled_date_iou=mean(mean(sampled_iou(trial['full'], draw)
                       for draw in trial['draws']) for trial in own_trials),
                   sampled_date_iou_across_draws=mean(mean(sampled_iou(a, b)
                       for a, b in combinations(trial['draws'], 2)) for trial in own_trials),
                   before_after_full_date_iou=None, before_after_sampled_date_iou=None)
    if counterpart is not None:
        common_trials = [(trials[parcel], counterpart['trials'][parcel])
                         for parcel in parcels if parcel in trials and parcel in counterpart['trials']]
        same_draw, full_overlap = [], []
        for ours, theirs in common_trials:
            if (len(ours['draws']) != len(theirs['draws'])
                    or any(not np.array_equal(a[0], b[0]) for a, b in zip(ours['draws'], theirs['draws']))):
                raise ValueError('Before and after date draws differ for the same parcel')
            same_draw.append(mean(sampled_iou(a, b) for a, b in zip(ours['draws'], theirs['draws'])))
            full_overlap.append(sampled_iou(ours['full'], theirs['full']))
        metrics['before_after_full_date_iou'] = mean(full_overlap)
        metrics['before_after_sampled_date_iou'] = mean(same_draw)
    return metrics


def plot_class(path, title, series, classes):
    import datetime as dt
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(series), 4, figsize=(16, 2.7 * len(series) + 0.9),
                               sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    colours = {'source': '#216681', 'target': '#98531d'}
    x_offset = mdates.date2num(dt.date(1970, 1, 1)) - dt.date(1970, 1, 1).toordinal()
    for row, (run, panels) in enumerate(series.items()):
        for column, (domain, stage) in enumerate((('source', STAGES[0]), ('source', STAGES[1]),
                                                   ('target', STAGES[0]), ('target', STAGES[1]))):
            ax = axes[row, column]
            panel = panels[domain][stage]
            heading = f'{run} · {domain.title()} · {"Before UDA" if stage == STAGES[0] else "After UDA"}'
            if panel is None:
                ax.set_title(heading, loc='left', fontsize=9)
                ax.text(.5, .5, 'No held-out parcel', transform=ax.transAxes, ha='center', va='center')
                continue
            dates, curve = (np.asarray(panel[key]) for key in ('dates', 'curve'))
            dates = dates + x_offset
            edges = candidate_edges(dates, panel['segments'])
            grid, smooth = ifft_display(dates, curve)
            colour = colours[domain]
            ax.plot(grid, smooth, color=colour, lw=1.45)
            ax.scatter(dates, curve, color=colour, alpha=.46, s=9)
            for start, stop, kept in zip(edges[:-1], edges[1:], panel['gate']):
                ax.axvspan(start, stop, color=colour if kept else '#78818a', alpha=.78 if kept else .21,
                           ymin=.025, ymax=.105, lw=0)
            for edge in edges[1:-1]:
                ax.axvline(edge, color='#505960', lw=.65, ls='--', alpha=.59)
            counts = f'{panel["selected"]}/{panel["candidates"]} segments · {panel["coverage"]:.0%} of dates'
            prediction = f'Keep predicts {classes[panel["keep"]]}'
            ax.set_title(f'{heading}\nParcel {panel["parcel"]} · {counts}\n{prediction}', loc='left', fontsize=9)
            ax.margins(x=.035, y=.15)
            ax.grid(axis='y', alpha=.2)
    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
    axes[-1, -1].xaxis.set_major_locator(locator)
    axes[-1, -1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    figure.suptitle(title + '\nDashed lines mark candidate cuts. Dark bars mark retained segments. '
                    'Points are observations, and the iFFT curves are for display.', fontsize=12)
    figure.supylabel('Shared source-training PSE PC1')
    figure.supxlabel('Original observation date')
    figure.savefig(path, dpi=145)
    plt.close(figure)


def run_report(args):
    import torch

    routes = [read_route(args, run) for run in args.runs]
    reference = routes[0].stages[0].config
    classes = reference['classes']
    for route in routes:
        for stage in route.stages:
            for key in ('classes', 'closed_set', 'with_extra', 'combine_spring_and_winter'):
                if stage.config.get(key, False) != reference.get(key, False):
                    raise ValueError(f'Mismatched data protocol ({key}) at {stage.leaf}')
    source, target = TASK_DOMAINS[args.task]
    matched = matched_test_ids([(route.stages[0].splits, route.stages[1].splits, route.evaluation)
                                for route in routes], source, target)
    datasets = {side: build_dataset(domain, matched[domain], args, reference)
                for side, domain in (('source', source), ('target', target))}
    if any(not len(dataset) for dataset in datasets.values()):
        raise ValueError('Source and target require nonempty matched holdout sets')
    by_class = {side: chosen_ids(dataset, classes, args.seed, max(args.plots_per_class, args.stability_per_class))
                for side, dataset in datasets.items()}
    plot_ids = {side: {plot for pool in pools for plot in pool[:args.plots_per_class]}
                for side, pools in by_class.items()}
    sample_ids = {side: {plot for pool in pools for plot in pool[:args.stability_per_class]}
                  for side, pools in by_class.items()}
    output = args.root / 'report' / args.task
    image_dir = output / 'visualization'
    rows, class_rows, comparisons = [], [], {}
    with torch.inference_mode():
        projection, training_ids = project_training_features(routes, args)
        source_results = {}
        for route in routes:
            before, after = route.stages
            key = before.checkpoint.resolve()
            if key not in source_results:
                source_results[key] = evaluate_stage(route.run, before, STAGES[0], datasets, plot_ids,
                                                     sample_ids, projection, args)
            comparisons[route.run] = {
                STAGES[0]: source_results[key],
                STAGES[1]: evaluate_stage(route.run, after, STAGES[1], datasets, plot_ids, sample_ids, projection, args),
            }
            for name, stages in comparisons[route.run].items():
                for domain, result in stages.items():
                    counterpart = (comparisons[route.run][STAGES[0]][domain] if name == STAGES[1] else None)
                    prefix = dict(task=args.task, run=route.run, stage=name, domain=domain, model_shift_days=result['shift'])
                    rows.append(dict(**prefix, **summarize(result['records'], result['trials'], counterpart)))
                    for label, crop in enumerate(classes):
                        metrics = summarize(result['records'], result['trials'], counterpart, label)
                        class_rows.append(dict(**prefix, crop=crop, **metrics))
    image_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    for label, crop in enumerate(classes):
        safe = re.sub(r'[^A-Za-z0-9_-]+', '_', crop)
        for index in range(args.plots_per_class):
            ids = {side: pool[label][index] if index < len(pool[label]) else None
                   for side, pool in by_class.items()}
            if all(parcel is None for parcel in ids.values()):
                break
            series = {}
            for run, stages in comparisons.items():
                series[run] = {side: {name: (dict(parcel=parcel, **results[side]['panels'][parcel])
                                            if parcel is not None else None)
                                      for name, results in stages.items()} for side, parcel in ids.items()}
            filename = f'{label:02d}_{safe}_{index+1:02d}.png'
            plot_class(image_dir / filename, f'{args.task} · {crop}', series, classes)
            figures.append(dict(file=f'visualization/{filename}', crop=crop, parcel_ids=ids,
                                selections=series))
    save_csv(output / 'summary.csv', rows)
    save_csv(output / 'by_class.csv', class_rows)
    write_json(output / 'manifest.json', {
        'task': args.task,
        'domains': dict(source=source, target=target),
        'classes': classes,
        'matched_test_ids': {side: dataset.get_parcel_indices().tolist() for side, dataset in datasets.items()},
        'stability_candidate_ids': {side: sorted(ids) for side, ids in sample_ids.items()},
        'projection_source_training_ids': training_ids,
        'seed': args.seed,
        'dates_per_draw': args.dates,
        'draws_per_parcel': args.repeats,
        'metrics': {
            'f1': 'Full observations and all available pixels. Macro F1 over classes present in the common test set.',
            'coverage': 'Mean fraction of observations retained per parcel.',
            'disjoint_selection': 'More than one contiguous selected candidate run.',
            'temporal_shift': 'Unshifted before UDA and on the target. After UDA, source inference uses the final saved shift.',
            'date_iou': 'Jaccard of selected acquisition dates on shared observation support. Recompute candidates per draw. '
                        'Same seed and dates across runs and stages. Average trials per parcel, then average parcels. '
                        'Sparse stability excludes parcels with at most the draw size in observed dates.',
            'display': 'Calendar dates use metadata start date and original positions. The iFFT only smooths the display. '
                       'The first run before UDA is the reference for a common PCA fit on shared source training parcels.',
        },
        'runs': {route.run: dict(
            evaluation_split=str(route.evaluation_path), initialization_verified=route.initialization_verified,
            checkpoints={name: dict(path=str(stage.checkpoint), sha256=stage.sha256, split=str(stage.split_path))
                         for name, stage in zip(STAGES, route.stages)}) for route in routes},
        'figures': figures,
    })
    print(f'FOLLOWUP_REPORT_COMPLETE|task={args.task}|summary={output / "summary.csv"}|figures={len(figures)}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--task', required=True, choices=TASK_DOMAINS)
    parser.add_argument('--runs', nargs='+', choices=RUNS, required=True)
    parser.add_argument('--archive-source', type=Path, default=Path('outputs/timematch_segments_combinations_seed1/guarded'))
    parser.add_argument('--archive-uda', type=Path, default=Path('outputs/timematch_combination_shapelet_seed1/uda'))
    parser.add_argument('--s0-source', type=Path)
    parser.add_argument('--s0-uda', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--pca-parcels', type=int, default=64)
    parser.add_argument('--plots-per-class', type=int, default=1)
    parser.add_argument('--stability-per-class', type=int, default=6)
    parser.add_argument('--dates', type=int, default=30)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args(argv)
    if (args.s0_source is None) != (args.s0_uda is None):
        parser.error('--s0-source and --s0-uda must be provided together')
    if len(set(args.runs)) != len(args.runs):
        parser.error('--runs must contain distinct IDs')
    if (args.num_workers < 0 or args.seed < 0 or args.dates < 2 or args.repeats < 2
            or min(args.batch_size, args.pca_parcels, args.plots_per_class, args.stability_per_class) < 1):
        parser.error('Check batch and sampling counts, seed, and worker count')
    run_report(args)


if __name__ == '__main__':
    main()
