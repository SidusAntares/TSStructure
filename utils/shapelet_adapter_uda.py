"""Source Shapelet refresh and local Adapter supervision for Full TimeMatch."""

from collections import Counter
from copy import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from utils.guided_segment_refinement import match_shapelet
from utils.soft_top50 import frozen_batchnorm_only
from utils.source_segment_refinement import (
    SourceRefinement, calendar_batch, dtw, project, ranges_for, restore_bank,
    selector_state, serializable,
)


def path_mse(actual, reference, path):
    indices = torch.as_tensor(path, device=actual.device)
    return (actual[indices[:, 0]] - reference[indices[:, 1]]).square().mean()


def source_margin(logits, label):
    others = torch.arange(logits.shape[-1], device=logits.device) != label
    return logits[..., label] - logits[..., others].amax(-1)


class ShapeletAlignment:
    refresh_every = 5
    step_interval = 4
    max_targets = 8
    weight = .1
    residual_weight = .01

    def __init__(self, config, splits, fold):
        from dataset import PixelSetData
        from models.segment_selector import SegmentSelector
        from torchvision.transforms import Compose
        from transforms import Normalize, RandomSamplePixels, ToTensor

        folder = Path(config.shapelet_finetune_dir)
        self.checkpoint = folder / f'fold_{fold}/model.pt'
        packet = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        fine = json.loads((folder / 'resolved_config.json').read_text(encoding='utf-8'))
        original = Path(config.weights) / f'fold_{fold}/model.pt'
        original_sha = hashlib.sha256(original.read_bytes()).hexdigest()
        target_only = getattr(config, 'adapter_target_only', False)
        reference_only = getattr(config, 'shapelet_reference_only', False)
        reference_adapter = not (target_only and reference_only)
        if (packet.get('role') != 'source_structure' or packet.get('completed_epochs') != 28
                or packet.get('refinement_rounds') != 3
                or bool(packet.get('temporal_adapter', False)) != reference_adapter
                or not packet.get('global_shapelets') or packet.get('source') != config.source
                or packet.get('original_source_checkpoint_sha256') != original_sha
                or fine['classes'] != config.classes or fine['seed'] != config.seed):
            raise ValueError('Shapelet UDA needs the matching 28-epoch Source refinement checkpoint '
                             f'(Adapter enabled: {reference_adapter})')
        # This selector is restored immediately. Its initialization must not
        # advance TimeMatch's sampling RNG relative to the Adapter-only arm.
        with torch.random.fork_rng(devices=[]):
            self.selector = SegmentSelector(width=fine['selector_width'], heads=fine['selector_heads'],
                                            dropout=fine['selector_dropout'], protocol=packet['selector_protocol'])
        self.selector.load_state_dict(packet['selector_state_dict'])
        self.selector.to(config.device).eval().requires_grad_(False)
        cuts = {}
        with (folder / 'refinement/parcels.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                cuts[row['parcel']] = np.asarray(row['final'])
        fine_train = set(json.loads((folder / 'split_indices.json').read_text(
            encoding='utf-8'))[config.source]['train'])
        eligible = fine_train.intersection(splits[config.source]['train'])
        if not eligible or not eligible <= cuts.keys():
            raise ValueError('Source refinement cuts are missing for UDA reference parcels')
        reference = PixelSetData(config.data_root, config.source, config.classes,
            Compose([RandomSamplePixels(config.num_pixels), Normalize(), ToTensor()]),
            indices=eligible, closed_set=config.closed_set,
            combine_spring_and_winter=config.combine_spring_and_winter)
        ref_config = copy(config)
        ref_config.output_dir = config.fold_dir
        ref_config.shapelet_guided_merge = ref_config.global_shapelets = True
        ref_config.refinement_options = fine['refinement_options']
        self.reference = SourceRefinement(reference, ref_config)
        self.reference.cuts = cuts
        if not target_only and not reference_only:
            self.reference.bank = restore_bank(json.loads((folder / 'refinement/prototypes.json').read_text(
                encoding='utf-8')))
        self.min_size = fine['pelt_min_size']
        self.history = Path(config.fold_dir) / 'shapelet_uda.jsonl'
        self.refresh_stats = None
        print('SHAPELET_UDA_CONFIG|' + json.dumps(dict(
            refresh_every=self.refresh_every, step_interval=self.step_interval, max_targets=self.max_targets,
            weight=self.weight, residual_weight=self.residual_weight, reference_parcels=len(eligible),
            source_reference='pse' if target_only else 'pse_adapter',
            reference_only=reference_only,
            finetune_checkpoint_sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())), flush=True)

    @torch.no_grad()
    def begin_epoch(self, epoch, teacher):
        self.stats = Counter()
        if epoch % self.refresh_every == 0:
            self.refresh(epoch, teacher)

    @torch.no_grad()
    def refresh(self, epoch, teacher):
        self.reference.fit_bank(teacher, self.selector, with_radius=True)
        bank = self.reference.bank
        self.refresh_stats = self.audit_contribution(teacher)
        self.refresh_stats['epoch'] = epoch
        self.refresh_stats['prototypes'] = len(bank['global_prototypes'])
        self.refresh_stats['modes_by_class'] = {label: len(modes) for label, modes in bank['classes'].items()}
        path = self.reference.folder / f'uda_prototypes_epoch{epoch:02d}.json'
        path.write_text(json.dumps(serializable(bank)), encoding='utf-8')

    @torch.no_grad()
    def audit_contribution(self, teacher):
        ref = self.reference
        # Sample from the same reference cohort, but keep the audit bounded.
        rng = np.random.default_rng(ref.config.seed)
        indices = rng.permutation(ref.panel)[:48]
        records = []
        for ids, labels, dates, features in ref.views(teacher, indices, adapted=False):
            adapted = teacher.adapt_features(features, dates, domain='source')
            cuts = [ref.cuts[p] for p in ids]
            groups = calendar_batch(dates, torch.ones_like(dates, dtype=torch.bool), cuts)
            state = selector_state(teacher, self.selector, adapted, groups)
            selected = state['gate'][:, 0].bool().cpu().numpy()
            full = teacher.decoder(teacher.temporal_encoder(adapted, dates))
            for i, (parcel, label) in enumerate(zip(ids, labels)):
                spans = ranges_for(dates[i].cpu().numpy(), cuts[i])
                masks, segments = [], []
                unselected = [span for k, span in enumerate(spans) if not selected[i, k]]
                for k, (a, b) in enumerate(spans):
                    if not selected[i, k] or b-a == dates.shape[1]:
                        continue
                    mask = torch.ones_like(dates[i], dtype=torch.bool)
                    mask[a:b] = False
                    masks.append(mask)
                    segments.append((k, 'selected', b-a))
                    controls = [(left, right) for left, right in unselected if right-left >= b-a]
                    if controls:
                        left, right = min(controls, key=lambda span: abs(sum(span) - a - b))
                        start = (left + right - (b-a)) // 2
                        control = torch.ones_like(mask)
                        control[start:start+b-a] = False
                        masks.append(control)
                        segments.append((k, 'unselected_control', b-a))
                if not masks:
                    continue
                valid = torch.stack(masks)
                day = dates[i].expand(len(valid), -1)
                subset = teacher.adapt_features(features[i].expand(len(valid), -1, -1), day, valid, domain='source')
                without = teacher.decoder(teacher.temporal_encoder(
                    subset, day, valid_time=valid, return_attention_scores=True)[0])
                delta = (source_margin(full[i], label) - source_margin(without, label)).tolist()
                records.extend(dict(parcel=parcel, label=label, segment=k, kind=kind,
                                    observations=size, margin_drop=value)
                               for (k, kind, size), value in zip(segments, delta))
        values = [row['margin_drop'] for row in records if row['kind'] == 'selected']
        controls = {(row['parcel'], row['segment']): row['margin_drop']
                    for row in records if row['kind'] == 'unselected_control'}
        paired = [row['margin_drop'] - controls[row['parcel'], row['segment']]
                  for row in records if row['kind'] == 'selected' and
                  (row['parcel'], row['segment']) in controls]
        return dict(audited_parcels=len(indices), audited_segments=len(values),
                    mean_margin_drop=float(np.mean(values)) if values else None,
                    positive_rate=float(np.mean(np.asarray(values) > 0)) if values else None,
                    paired_controls=len(paired),
                    mean_advantage_over_control=float(np.mean(paired)) if paired else None,
                    contributions=records)

    def loss(self, student, teacher, inputs, labels, eligible, shift):
        indices = eligible.nonzero(as_tuple=True)[0][:self.max_targets]
        if not indices.numel():
            return next(student.adapter.parameters()).new_zeros(())
        pixels, mask, dates, extra = (x[indices] if x is not None else None for x in inputs)
        bank = self.reference.bank
        with torch.no_grad():
            raw = teacher.spatial_encoder(pixels, mask, extra)
            teacher_features = teacher.adapter(raw, dates)
            query = project(teacher_features.cpu().numpy(), bank)
            search_dates = (dates + shift).cpu().numpy()
            with frozen_batchnorm_only(student.spatial_encoder):
                raw = student.spatial_encoder(pixels, mask, extra)
        adapted = student.adapter(raw, dates)
        head_input = adapted.new_tensor(bank['basis']) / adapted.new_tensor(bank['scale'])[:, None]
        projected = (adapted - adapted.new_tensor(bank['mean'])) @ head_input.T
        losses = []
        self.stats['searched'] += len(indices)
        for i, label in enumerate(labels[indices].tolist()):
            candidates = []
            for prototype in bank['classes'].get(label, ()):
                match = match_shapelet(search_dates[i], query[i], prototype,
                                       self.min_size, self.reference.settings)
                if match is not None:
                    candidates.append((match.distance, -prototype['frequency'], match, prototype))
            if not candidates:
                continue
            _, _, match, prototype = min(candidates, key=lambda c: c[:3])
            shape = prototype['shape']
            _, path = dtw(query[i, match.start:match.stop], shape, return_path=True)
            distance2 = path_mse(projected[i, match.start:match.stop], adapted.new_tensor(shape), path)
            distance = (distance2 + 1e-12).sqrt()
            radius = prototype['radius']
            losses.append((distance - radius).clamp_min(0).square())
            measured = float(distance.detach())
            self.stats['distance_sum'] += measured
            self.stats['radius_sum'] += radius
            self.stats['above_radius'] += int(measured > radius)
        self.stats['matched'] += len(losses)
        alignment = torch.stack(losses).mean() if losses else adapted.new_zeros(())
        residual = (adapted - raw).square().mean()
        self.stats['alignment_batches'] += 1
        self.stats['alignment_loss_sum'] += float(alignment.detach())
        self.stats['residual_mse_sum'] += float(residual.detach())
        return alignment + self.residual_weight * residual

    def end_epoch(self, epoch, shift, teacher=None):
        stats = dict(epoch=epoch, target_to_source_shift=shift, **self.stats)
        if self.stats['matched']:
            stats['mean_distance'] = self.stats['distance_sum'] / self.stats['matched']
            stats['mean_radius'] = self.stats['radius_sum'] / self.stats['matched']
        if self.refresh_stats is not None:
            stats['refresh'] = self.refresh_stats
            self.refresh_stats = None
        if teacher is not None:
            self.refresh(epoch, teacher)
            stats['final_refresh'] = self.refresh_stats
            self.refresh_stats = None
        stats = serializable(stats)
        with self.history.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(stats) + '\n')
        print('SHAPELET_UDA|' + json.dumps(
            {k: v for k, v in stats.items() if k not in ('refresh', 'final_refresh')}), flush=True)
