"""Visualize the final source Selector on the fixed phenology calendar."""

import argparse
import json
from pathlib import Path
import re

from analysis.phenology_explanation import DOMAINS


ROLE_COLORS = {'greenup': '#5a995c', 'peak': '#dc8c2e', 'greendown': '#598cb4'}
KEEP_COLOR = '#186b61'


def draw_view(ax, dates, values, keep, bounds, record):
    import numpy as np
    from analysis.segment_structure_visualization import ifft_display

    finite = np.isfinite(values)
    days, values = dates[finite], values[finite]
    if len(days):
        grid, curve = ifft_display(days, values, .20)
        ax.plot(grid, curve, color='#254767', lw=1.25, zorder=3)
        ax.scatter(days, values, color='#254767', alpha=.50, s=9, zorder=4)
    for role in record['roles']:
        ax.axvspan(role['start'], role['end'], color=ROLE_COLORS[role['role']],
                   alpha=.11 if role['quality'] == 'prior_weak' else .20, lw=0)
    for _, left, right in record['expected']:
        ax.axvspan(left, right, facecolor='none', edgecolor='.55', hatch='//', alpha=.27, lw=.6)
    for cut in record['removed']:
        ax.axvline(cut, color='.57', ls=':', lw=.8)
    for cut in record.get('network', record['cuts']):
        ax.axvline(cut, color='#18354e', ls='--', lw=.65, alpha=.67)
    for cut in record.get('pelt_added', ()):
        ax.axvline(cut, color='#ae4771', ls=':', lw=1.1, alpha=.85)
    original_ids = np.searchsorted(record['cuts'], dates, side='right')
    seen = set(original_ids)
    retained = set(original_ids[keep])
    edges = [bounds[0], *record['cuts'], bounds[1]]
    for k, (left, right) in enumerate(zip(edges, edges[1:])):
        ax.axvspan(left, right, ymin=.025, ymax=.080,
                   color=KEEP_COLOR if k in retained else '#9caebc',
                   alpha=.85 if k in retained else .33 if k in seen else .09)
    for cycle in record['cycles']:
        slot = f"C{cycle['slot']}" if cycle['slot'] else 'Cycle'
        quality = cycle['quality']
        suffix = {'prior_weak': ' prior + weak', 'prior_supported': ' prior', 'weak': ' weak'}.get(quality, '')
        ax.text(cycle['peak'], .97, slot + suffix, ha='center', va='top', fontsize=7,
                transform=ax.get_xaxis_transform())
    ax.set_xlim(*bounds)
    ax.grid(axis='y', alpha=.16)
    return len(retained), len(seen)


def plot_domain(leaf, directory, name, data_root, device):
    from types import SimpleNamespace
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import torch

    from analysis.followup_landmarks import panel
    from utils.followup_segmentation import sample_indices
    from utils.segment_event_uda import observed_ndvi
    from utils.segment_structure import structure_forward
    from utils.segment_training import new_models, sample_to_device
    from utils.source_segment_refinement import calendar_batch

    cfg = SimpleNamespace(**json.loads((leaf / 'resolved_config.json').read_text(encoding='utf-8')))
    cfg.data_root, cfg.device = data_root, device
    split = json.loads((leaf / 'split_indices.json').read_text(encoding='utf-8'))[cfg.source]['test']
    packet = torch.load(leaf / 'fold_0/model.pt', map_location=device, weights_only=False)
    structured = bool(getattr(cfg, 'structured_calendar', None))
    if (not packet.get('structured_calendar' if structured else 'phenology_cuts')
            or packet.get('completed_epochs') != cfg.epochs or packet['source'] != cfg.source):
        raise ValueError(f'Expected the completed phenology Source checkpoint in {leaf}')
    if structured:
        from utils.structured_phenology_calendar import selected_cuts

        calendar = json.loads(Path(cfg.structured_calendar).read_text(encoding='utf-8'))
        if packet['structured_pelt'] != cfg.structured_pelt or calendar['source_sha256'] != packet['original_source_checkpoint_sha256']:
            raise ValueError('Final checkpoint and plot calendar differ')
        test_records = {parcel: dict(row, cuts=selected_cuts(row, cfg.structured_pelt),
            pelt_added=row['pelt'] if cfg.structured_pelt else [], removed=[], cycles=[], roles=[], expected=[])
            for parcel, row in calendar['records']['test'].items()}
    else:
        calendar = json.loads((leaf / 'phenology_calendar.json').read_text(encoding='utf-8'))
        test_records = calendar['test_records']
    model, selector = new_models(cfg)
    model.load_state_dict(packet['state_dict'])
    selector.load_state_dict(packet['selector_state_dict'])
    model.eval()
    selector.eval()
    examples = {}
    with torch.no_grad():
        for sample in panel(cfg, cfg.source, set(split), limit=3):
            pixels, mask, dates, extra = sample_to_device(sample, device)
            for i, (parcel, label) in enumerate(zip(sample['parcel_index'].tolist(), sample['label'].tolist())):
                record = test_records[str(parcel)]
                real = mask[i].bool().any(-1).nonzero(as_tuple=True)[0]
                if not len(real):
                    raise ValueError(f'No observed dates for {name}/{parcel}')
                sampled = sample_indices(len(real), cfg.seq_length, cfg.seed, parcel, purpose='phenology-plot')
                views = []
                if structured:
                    edges = [float(dates[i, real[0]]), *record['network'], float(dates[i, real[-1]])]
                    record['roles'] = [dict(start=a, end=b, role=('greenup', 'peak', 'greendown')[j % 3],
                                            quality='network')
                                       for j, (a, b) in enumerate(zip(edges, edges[1:])) if record['network']]
                for inds in (real, real[sampled]):
                    x, valid, day = pixels[i:i+1, inds], mask[i:i+1, inds], dates[i:i+1, inds]
                    segment = calendar_batch(day, valid.bool().any(-1), [record['cuts']])
                    _, logits, info = structure_forward(model, selector, x, valid, day,
                        None if extra is None else extra[i:i+1], variant='inshape', deterministic=True,
                        full_loss=False, domain='source', segments_override=segment)
                    keep = info['gate'][:, 0].gather(1, segment.clamp_min(0)).bool() & (segment >= 0)
                    views.append((day[0].cpu().numpy(), observed_ndvi(x, valid)[0].cpu().numpy(),
                                  keep[0].cpu().numpy(),
                                  cfg.classes[int(logits[0].argmax())]))
                examples.setdefault(label, []).append((parcel, record, views))

    directory.mkdir(parents=True, exist_ok=True)
    handles = [Line2D([], [], color='#18354e', ls='--', label='Network cut' if structured else 'Final cut'),
               Line2D([], [], color='#ae4771' if structured else '.57', ls=':',
                      label='Local PELT cut' if structured else 'Removed PELT cut'),
               Patch(color=KEEP_COLOR, label='Kept'),
               Patch(color='#9caebc', alpha=.33, label='Rejected'),
               Patch(color='#9caebc', alpha=.09, label='No observations')]
    if not structured:
        handles.append(Patch(facecolor='none', edgecolor='.55', hatch='//', label='Prior only'))
    handles += [Patch(color=color, alpha=.23, label=role.title()) for role, color in ROLE_COLORS.items()]
    for label, samples in sorted(examples.items()):
        crop = cfg.classes[label]
        fig, axes = plt.subplots(len(samples), 2, figsize=(13, 2.55*len(samples)+.85), squeeze=False,
                                 sharex='row', sharey=True)
        for row, (parcel, record, views) in enumerate(samples):
            full = views[0][0]
            bounds = (full[0], full[-1]) if full[-1] > full[0] else (full[0]-.5, full[0]+.5)
            for column, (days, values, keep, prediction) in enumerate(views):
                ax = axes[row, column]
                kept, seen = draw_view(ax, days, values, keep, bounds, record)
                view = 'Full' if column == 0 else f'{len(days)} dates'
                ax.set_title(f'Parcel {parcel} | {view} | {kept}/{seen} kept | {prediction}', fontsize=9)
        fig.suptitle(f'{name} | {crop} | Source epoch {cfg.epochs}', y=.98)
        fig.supylabel('NDVI')
        fig.supxlabel('Observation day', y=.055)
        fig.legend(handles=handles, loc='lower center', ncol=9, fontsize=7)
        fig.tight_layout(rect=(.02, .085, 1., .95))
        path = directory / f'{label:02d}_{re.sub(r"[^A-Za-z0-9_-]+", "_", crop)}.png'
        fig.savefig(path, dpi=145)
        plt.close(fig)
        print(f'PHENOLOGY_PLOT|domain={name}|class={crop}|parcels={len(samples)}|path={path}', flush=True)
    missing = [crop for label, crop in enumerate(cfg.classes) if label not in examples]
    if missing:
        print(f'PHENOLOGY_PLOT_NO_HOLDOUT|domain={name}|classes={",".join(missing)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', type=Path, required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--domain', choices=DOMAINS, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    plot_domain(args.experiment_root / args.domain, args.experiment_root / 'visualization' / args.domain,
                args.domain, args.data_root, args.device)


if __name__ == '__main__':
    main()
