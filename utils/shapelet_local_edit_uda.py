"""Local Shapelet feature augmentation for the original TimeMatch Student."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from analysis.shapelet_local_edit import aligned_prototype, choose_match, read_json, read_selected_segments, rebuild_bank
from analysis.timematch_diagnostic import sha256
from utils.source_segment_refinement import SETTINGS, dtw, project


def edit_sampled_features(features, dates, window_dates, aligned, bank, alpha):
    """Map a weak-view alignment to retained dates in the strong view."""
    indices = np.searchsorted(window_dates, dates).clip(max=len(window_dates)-1)
    inside = dates == window_dates[indices]
    delta = torch.zeros_like(features)
    count = int(inside.sum())
    if count:
        keep = torch.as_tensor(inside, device=features.device)
        original = features.detach()[keep].cpu().numpy()
        projected_difference = aligned[indices[inside]] - project(original, bank)
        delta[keep] = features.new_tensor(alpha * ((projected_difference * bank['scale']) @ bank['basis']))
    return delta, count


class LocalEditTraining:
    def __init__(self, config, splits, fold):
        from dataset import PixelSetData
        from torchvision.transforms import Compose
        from transforms import Normalize, RandomSamplePixels, ToTensor

        source_dir = Path(config.local_edit_refinement)
        fine = read_json(source_dir / 'resolved_config.json')
        original = Path(config.weights) / f'fold_{fold}/model.pt'
        if (fine['classes'] != config.classes or fine['source'] != config.source or fine.get('temporal_adapter')
                or not fine.get('global_shapelets') or fine['original_source_checkpoint_sha256'] != sha256(original)):
            raise ValueError('Local edit requires a global Shapelet refinement of the same unadapted Source model')
        self.selected = read_selected_segments(source_dir/'refinement', splits[config.source]['train'])
        self.dataset = PixelSetData(config.data_root, config.source, config.classes,
            Compose([RandomSamplePixels(config.num_pixels), Normalize(), ToTensor()]),
            indices=set(self.selected), closed_set=config.closed_set,
            combine_spring_and_winter=config.combine_spring_and_winter)
        self.cfg = dict(vars(config), pelt_min_size=fine['pelt_min_size'])
        self.settings = dict(SETTINGS, **fine['refinement_options'])
        self.output = Path(config.fold_dir) / 'local_edit_training.jsonl'
        self.bank = None

    def begin_epoch(self, epoch, teacher, device):
        self.counts = Counter()
        self.applied_by_class = Counter()
        if epoch % 5 == 0:
            self.bank = rebuild_bank(teacher, self.dataset, self.selected, self.cfg, self.settings, device,
                                     allow_empty=True)
            self.bank_epoch = epoch
            print(f'LOCAL_EDIT_BANK|epoch={epoch}|prototypes={len(self.bank["global_prototypes"])}', flush=True)

    @torch.no_grad()
    def delta(self, features, dates, teacher_features, weak_dates, top2, shift):
        delta = torch.zeros_like(features)
        applied = torch.zeros(len(features), dtype=torch.bool, device=features.device)
        self.counts['eligible'] += len(features)
        cap = min(self.cfg['local_edit_max_targets'], len(features))
        weak = teacher_features[:cap].cpu().numpy()
        weak_days = weak_dates[:cap].cpu().numpy()
        strong_days = dates[:cap].cpu().numpy()
        for i, labels in enumerate(top2[:cap].cpu().tolist()):
            self.counts['searched'] += 1
            query = project(weak[i], self.bank)
            choice, reason = choose_match(weak_days[i] + shift, query, labels, self.bank['classes'],
                                          self.cfg['local_edit_margin'], self.settings, self.cfg['pelt_min_size'])
            if choice is None:
                self.counts[reason] += 1
                continue
            label, match, prototype = choice
            if label != labels[0]:
                self.counts['disagreed_with_pseudo_label'] += 1
                continue
            start, stop = match.start, match.stop
            shape = prototype['shape']
            _, path = dtw(query[start:stop], shape, return_path=True)
            aligned = aligned_prototype(query[start:stop], shape, path)
            adjustment, points = edit_sampled_features(features[i], strong_days[i], weak_days[i, start:stop],
                                                        aligned, self.bank, self.cfg['local_edit_alpha'])
            if points < self.cfg['pelt_min_size']:
                self.counts['insufficient_retained_dates'] += 1
                continue
            delta[i] = adjustment
            applied[i] = True
            self.counts['applied'] += 1
            self.counts['points_edited'] += points
            self.applied_by_class[self.cfg['classes'][label]] += 1
        return delta, applied

    @torch.no_grad()
    def record_target_loss(self, logits, labels, applied, criterion):
        if applied.any():
            count = int(applied.sum())
            self.counts['edited_target_loss_sum'] += float(criterion(logits[applied], labels[applied])) * count
        plain = ~applied
        if plain.any():
            count = int(plain.sum())
            self.counts['plain_target_loss_sum'] += float(criterion(logits[plain], labels[plain])) * count
            self.counts['plain_loss_examples'] += count

    def end_epoch(self, epoch, shift):
        report = dict(self.counts, epoch=epoch, bank_epoch=self.bank_epoch, target_to_source_shift=int(shift),
                      applied_by_pseudo_class=dict(self.applied_by_class))
        for name, key in (('edited', 'applied'), ('plain', 'plain_loss_examples')):
            count = self.counts[key]
            report[f'mean_{name}_target_loss'] = self.counts[f'{name}_target_loss_sum'] / count if count else None
        with self.output.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(report) + '\n')
        print('LOCAL_EDIT_TRAINING|' + json.dumps(report), flush=True)
