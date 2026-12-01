"""Whole-combination retrieval and UDA supervision in the source calendar."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from utils.combination_shapelet import WHOLE_ROUTES, panel_loader
from utils.segment_combinations import forward as combination_forward
from utils.segment_structure import structure_forward
from utils.shapelet_hierarchy import CalendarReference, _keep_mask, alignment_penalty
from utils.source_segment_refinement import calendar_batch


WARMUP = 3
WEIGHT = .04
PATTERNS_PER_SIZE = 4
WITNESSES_PER_PATTERN = 12


class Match(NamedTuple):
    label: torch.Tensor
    distance: torch.Tensor
    gap: torch.Tensor


def combination_mask(segment_ids, selected):
    return torch.isin(segment_ids, segment_ids.new_tensor(selected))


def class_scores(query, bank, query_parcels=None, bank_parcels=None):
    vectors = F.normalize(query, dim=-1)
    distances = []
    for label, centres in enumerate(bank):
        if len(centres):
            dist = (1 - vectors @ centres.T).clamp_min(0)
            k = min(3, len(centres))
            if query_parcels is not None:
                dist = dist.masked_fill(query_parcels[:, None] == bank_parcels[label][None], torch.inf)
                nearest = dist.topk(k, largest=False).values
                finite = nearest.isfinite()
                value = nearest.masked_fill(~finite, 0).sum(1) / finite.sum(1).clamp_min(1)
                distances.append(value.masked_fill(~finite.any(1), torch.inf))
            else:
                distances.append(dist.topk(k, largest=False).values.mean(1))
        else:
            distances.append(vectors.new_full((len(vectors),), torch.inf))
    return torch.stack(distances, dim=1)


def match_combinations(query, bank):
    nearest = class_scores(query, bank).topk(2, largest=False)
    return Match(nearest.indices[:, 0], nearest.values[:, 0], nearest.values[:, 1]-nearest.values[:, 0])


def paired_admission(full, short, teacher_prob, radius, margin, confidence):
    peak, pseudo = teacher_prob.max(1)
    conflict = (peak > confidence) & (pseudo != full.label)
    stable = (full.label == short.label) & (full.gap >= margin[full.label]) & (short.gap >= margin[short.label])
    nearby = (full.distance <= radius[full.label]) & (short.distance <= radius[short.label])
    return stable & nearby & ~conflict, conflict


def project_keep(full_dates, full_keep, short_dates, valid):
    indices = torch.searchsorted(full_dates.contiguous(), short_dates.contiguous()).clamp_max(full_dates.size(1)-1)
    return valid & (full_dates.gather(1, indices) == short_dates) & full_keep.gather(1, indices)


def encode(encoder, features, dates, points):
    return encoder(features, dates, return_attention_scores=True, valid_time=points)[0]


class WholeShapeletUDA(CalendarReference):
    def __init__(self, config, splits):
        self.config, self.splits = config, splits
        self.aligned = config.combination_uda == WHOLE_ROUTES[1]
        self.cuts, self.stats = {}, defaultdict(Counter)
        self.parcels = defaultdict(lambda: defaultdict(set))
        self.prior = json.loads((Path(config.whole_prior)/'panel.json').read_text(encoding='utf-8'))
        if (self.prior['source'] != config.source or self.prior['target'] != config.target
                or self.prior['checkpoint_sha256'] != config.structure_checkpoint_sha256
                or self.prior['pelt_penalty'] != config.pelt_penalty
                or self.prior['pelt_min_size'] != config.pelt_min_size):
            raise ValueError('Whole-combination UDA requires the matching source Shapelet fit panel')

    def rank_fingerprint(self):
        cfg = self.config
        split = json.dumps({domain: {part: sorted(idx) for part, idx in parts.items()}
                            for domain, parts in self.splits.items()}, sort_keys=True)
        return dict(source=cfg.source, target=cfg.target, classes=list(cfg.classes), seed=cfg.seed,
                    pelt=(cfg.pelt_penalty, cfg.pelt_min_size, cfg.pelt_penalty_mode),
                    samples=(cfg.seq_length, cfg.num_pixels),
                    checkpoint=cfg.structure_checkpoint_sha256,
                    prior=hashlib.sha256((Path(cfg.whole_prior)/'panel.json').read_bytes()).hexdigest(),
                    split=hashlib.sha256(split.encode()).hexdigest())

    def _load_rank_bundle(self, path, selector):
        from utils.whole_shapelet_rank import RankingReplay

        cfg = self.config
        packet = torch.load(path, map_location='cpu', weights_only=True)
        if packet['fingerprint'] != self.rank_fingerprint():
            raise ValueError('Ranking bundle was prepared on a different checkpoint, data split or calendar profile')
        for name in ('bank', 'bank_parcels'):
            setattr(self, name, tuple(x.to(cfg.device) for x in packet[name]))
        self.radius = packet['radius'].to(cfg.device)
        self.margin = packet['margin'].to(cfg.device)
        self.expected_initial_shift = packet['shift']
        for name in ('whole_prototypes.json', 'whole_calibration.json'):
            (Path(cfg.fold_dir)/name).write_text(packet[name], encoding='utf-8')
        if cfg.whole_rank_experiment in ('source', 'both'):
            selector.rank.load_state_dict(packet['rank'])
        if cfg.whole_rank_experiment in ('uda', 'both'):
            self.replay = RankingReplay(packet['replay'], cfg.device, cfg.seed)

    def attach(self, teacher):
        super().attach(teacher)
        self.ema_teacher = teacher

    def _full_keep(self, inputs, segments=None):
        cfg = self.config
        _, _, info = structure_forward(self.reference, self.selector, *inputs,
            variant='inshape', full_loss=False, deterministic=True, domain='target',
            penalty=cfg.pelt_penalty, min_size=cfg.pelt_min_size, penalty_mode=cfg.pelt_penalty_mode,
            segments_override=segments, combination_uda=cfg.combination_uda)
        return info['raw_features'], _keep_mask(info)

    @torch.no_grad()
    def begin_epoch(self, epoch, selector):
        self.active = epoch >= WARMUP
        self.selector = selector
        if epoch:
            return
        if getattr(self.config, 'whole_rank_bundle', None):
            self._load_rank_bundle(self.config.whole_rank_bundle, selector)
            return
        from analysis.shapelet_prior_catalog import build_catalog
        from utils.segment_training import sample_to_device

        cfg = self.config
        source_split = self.splits[cfg.source]
        fit = set(self.prior['source_training']) & set(source_split['train'])
        validation = set(self.prior['source_validation']) & set(source_split['val'])
        if not fit or not validation or fit & validation:
            raise ValueError('Source combination fit and calibration require disjoint nonempty parcels')
        loader = panel_loader(cfg, {cfg.source: {'train': fit}}, cfg.source, 'train', len(fit))
        print(f'WHOLE_COMBINATION_CATALOG|fit_parcels={len(fit)}', flush=True)
        catalog = build_catalog(self.reference, selector, cfg, loader, include_witnesses=True)
        self._fit_prototypes(catalog)
        loader = panel_loader(cfg, {cfg.source: {'val': validation}}, cfg.source, 'val', len(validation))
        observed = defaultdict(list)
        for sample in loader:
            inputs = sample_to_device(sample, cfg.device)
            raw, keep = self._full_keep(inputs)
            matched = match_combinations(encode(self.reference.temporal_encoder, raw, inputs[2], keep), self.bank)
            for y, guess, dist, gap in zip(sample['label'].tolist(), matched.label.tolist(),
                                          matched.distance.tolist(), matched.gap.tolist()):
                if y == guess:
                    observed[y].append((dist, gap))
        pooled = [row for rows in observed.values() for row in rows]
        if not pooled:
            raise ValueError('Source calibration did not recover any true category')
        thresholds = []
        for y, crop in enumerate(cfg.classes):
            use_local = len(observed[y]) >= 8
            distance, gap = np.asarray(observed[y] if use_local else pooled).T
            thresholds.append(dict(crop=crop, correct_source_calibration=len(observed[y]),
                scope='class' if use_local else 'pooled_source', radius=float(np.quantile(distance, .90)),
                margin=max(.01, float(np.quantile(gap, .10)))))
        self.radius = torch.tensor([r['radius'] for r in thresholds], device=cfg.device)
        self.margin = torch.tensor([r['margin'] for r in thresholds], device=cfg.device)
        (Path(cfg.fold_dir)/'whole_calibration.json').write_text(json.dumps(thresholds, indent=2), encoding='utf-8')

    def _fit_prototypes(self, catalog):
        cfg = self.config
        vectors, metadata = defaultdict(list), []
        for y, patterns in sorted(catalog['patterns'].items()):
            for size in (2, 3):
                choices = sorted((p for p in patterns if p['parts'] == size and p['support'] >= 3),
                                 key=lambda p: (-p['support'], p['id']))[:PATTERNS_PER_SIZE]
                for pattern in choices:
                    witnesses = catalog['witnesses'][y, pattern['keys']]
                    ordered = sorted(witnesses)
                    indices = np.linspace(0, len(ordered)-1, min(WITNESSES_PER_PATTERN, len(ordered)), dtype=int)
                    candidates = defaultdict(list)
                    for index in indices:
                        parcel = ordered[index]
                        selected = witnesses[parcel]
                        _, _, dates, feats, segments, _ = catalog['panel'][parcel]
                        windows = [(int(dates[segments == i][0]), int(dates[segments == i][-1])) for i in selected]
                        points = combination_mask(torch.as_tensor(segments, device=cfg.device), selected)
                        times = torch.as_tensor(dates[None], device=cfg.device)
                        value = torch.as_tensor(feats[None], device=cfg.device)
                        z = encode(self.reference.temporal_encoder, value, times, points[None])[0]
                        layout = 'adjacent' if np.all(np.diff(selected) == 1) else 'separated'
                        candidates[layout].append((parcel, windows, z))
                    for layout, records in candidates.items():
                        normalized = F.normalize(torch.stack([r[2] for r in records]), dim=-1)
                        index = int((normalized @ normalized.T).mean(1).argmax())
                        parcel, windows, _ = records[index]
                        vectors[y].append(normalized[index])
                        metadata.append(dict(crop=cfg.classes[y], pattern=pattern['id'], support=pattern['support'],
                            parts=size, layout=layout, parcel=parcel, windows=windows))
        if len(vectors) < 2:
            raise ValueError('Whole-combination retrieval requires prototypes from multiple source classes')
        exemplar = next(iter(vectors.values()))[0]
        self.bank = tuple(torch.stack(vectors[y]) if vectors[y] else exemplar.new_empty((0, len(exemplar)))
                          for y in range(cfg.num_classes))
        self.bank_parcels = tuple(torch.as_tensor([p['parcel'] for p in metadata if p['crop'] == crop],
                                                device=cfg.device, dtype=torch.long) for crop in cfg.classes)
        (Path(cfg.fold_dir)/'whole_prototypes.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print('WHOLE_COMBINATION_BANK|' + json.dumps(dict(zip(cfg.classes, map(len, self.bank)))), flush=True)

    @torch.no_grad()
    def _match(self, weak, strong, full_raw, full_keep):
        valid = strong[1].bool().any(-1)
        visible = project_keep(weak[2], full_keep, strong[2], valid)
        sufficient = visible.sum(1) >= 3
        short_keep = torch.where(sufficient[:, None], visible, valid)
        encoder = self.reference.temporal_encoder
        full = match_combinations(encode(encoder, full_raw, weak[2]+self.shift, full_keep), self.bank)
        short_vector = encode(encoder, self.spatial(strong), strong[2]+self.shift, short_keep)
        short = match_combinations(short_vector, self.bank)
        return full, short, visible, sufficient, short_vector

    @torch.no_grad()
    def _record(self, labels, teacher_probs, full, short, admitted, conflict, visible):
        teacher = teacher_probs.argmax(1)
        for parcel, row in zip(self.batch_parcels, zip(labels.tolist(), teacher.tolist(), full.label.tolist(),
                short.label.tolist(), admitted.tolist(), conflict.tolist(), visible.tolist())):
            truth, pseudo, match, repeat, keep, dispute, observed = row
            flags = dict(seen=True, admitted=keep, correct=keep and match == truth, retrieved_correct=match == truth,
                         gradient_enabled=keep and self.aligned and self.active,
                         stable=match == repeat and observed, conflict=dispute, conflict_match_correct=dispute and match == truth,
                         conflict_teacher_correct=dispute and pseudo == truth,
                         teacher_meadow=self.config.classes[pseudo] == 'meadow',
                         teacher_meadow_match_correct=self.config.classes[pseudo] == 'meadow' and match == truth)
            for key, enabled in flags.items():
                if enabled:
                    self.stats[truth][key] += 1
                    if key in ('seen', 'admitted', 'correct', 'gradient_enabled'):
                        self.parcels[truth][key].add(parcel)

    def loss(self, student, teacher, target_info, target_logits, weak, strong,
             high, teacher_probs, shift, diagnostic_labels, step):
        if not hasattr(self, 'shift'):
            self.shift = int(getattr(self, 'expected_initial_shift', shift))
            if self.shift != shift:
                print(f'WHOLE_COMBINATION_CALENDAR|paired_shift={self.shift}|initial_timematch_shift={shift}', flush=True)
        cfg = self.config
        with torch.no_grad():
            segments = calendar_batch(weak[2], weak[1].bool().any(-1), self.weak_cuts)
            raw = self.weak_raw
            _, _, chosen = combination_forward(self.reference, self.selector, raw, weak[2], segments)
            keep = _keep_mask(chosen)
            full, short, mask, visible, short_vector = self._match(weak, strong, raw, keep)
            admitted, conflict = paired_admission(full, short, teacher_probs, self.radius, self.margin,
                                                  cfg.pseudo_threshold)
            admitted &= visible
            self._record(diagnostic_labels, teacher_probs, full, short, admitted, conflict, visible)
        if not self.active or not self.aligned or not bool(admitted.any()):
            return teacher_probs.new_zeros(())
        valid = strong[1][admitted].bool().any(-1)
        dates = strong[2][admitted]+self.shift
        pixels = strong[0][admitted]
        pixel_mask = strong[1][admitted]
        extra = strong[3][admitted] if strong[3] is not None else None
        modes = [(module, module.training) for module in student.spatial_encoder.modules()]
        try:
            student.spatial_encoder.eval()
            with torch.no_grad():
                current = student.spatial_encoder(pixels, pixel_mask, extra)
        finally:
            for module, training in modes:
                module.training = training
        transformed = student.adapt_features(current, dates, valid, domain='target')
        embeddings = F.normalize(encode(self.reference.temporal_encoder, transformed, dates, mask[admitted]), dim=-1)
        targets = full.label[admitted]
        reference = F.normalize(short_vector[admitted], dim=-1)
        penalties = []
        for label in targets.unique().tolist():
            group = targets == label
            centres = self.bank[label]
            fixed = (1-reference[group] @ centres.T).topk(min(3, len(centres)), largest=False)
            weights = (-fixed.values / .10).softmax(1)
            distances = 1 - (embeddings[group, None] * centres[fixed.indices]).sum(-1)
            rivals = torch.cat([c for y, c in enumerate(self.bank) if y != label], dim=0)
            impostor = (reference[group] @ rivals.T).argmax(1)
            negative = 1 - (embeddings[group] * rivals[impostor]).sum(1)
            penalties.append(alignment_penalty((distances*weights).sum(1), negative))
        return WEIGHT * torch.cat(penalties).sum()/len(teacher_probs)

    def rank_supervision(self, weak, strong, labels, high, diagnostic_labels, step):
        from utils.whole_shapelet_rank import target_rank_loss

        result = target_rank_loss(self, weak, strong, labels, high, step)
        if result is None:
            zero = weak[0].new_zeros(())
            return zero, zero
        source_loss, target_loss, rows, pairs = result
        if len(rows):
            truth = diagnostic_labels.to(rows.device)[rows].tolist()
            correct = (diagnostic_labels.to(rows.device)[rows] == labels[rows]).tolist()
            for crop, size, good in zip(truth, pairs.sum((1, 2)).tolist(), correct):
                self.stats[crop]['rank_target_evaluated'] += 1
                self.stats[crop]['rank_target_pairs'] += size
                self.stats[crop]['rank_target_supervised'] += size > 0
                self.stats[crop]['rank_target_correct'] += size > 0 and good
        return source_loss, target_loss

    def end_epoch(self, epoch):
        classes = {self.config.classes[y]: dict(counts, **{f'unique_{k}': len(ids)
                    for k, ids in self.parcels[y].items()}) for y, counts in sorted(self.stats.items())}
        with (Path(self.config.fold_dir)/'whole_coverage.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(epoch=epoch, active=self.active, fixed_shift=self.shift, classes=classes))+'\n')
        print(f'WHOLE_COMBINATION_COVERAGE|epoch={epoch}|accepted={sum(r.get("admitted", 0) for r in classes.values())}',
              flush=True)
        self.stats.clear()
        self.parcels.clear()
