"""Evidence-ordered alignment pilot with a frozen source geometry and prototype space."""

from collections import Counter, defaultdict
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from analysis.shapelet_prior_catalog import WindowMatcher, mask_logits
from analysis.shapelet_prior_core import interval_masks, points_mask, rival_result
from utils.combination_shapelet import HIERARCHY_ROUTES, panel_loader
from utils.segment_combinations import CombinationProbe
from utils.segment_structure import segment_pelt, structure_forward
from utils.shapelet_adapter_uda import path_mse
from utils.source_segment_refinement import SETTINGS, calendar_batch, calendar_cuts, dtw, project


ROUTES = dict(zip(HIERARCHY_ROUTES, range(len(HIERARCHY_ROUTES))))
WARMUP = 3
LOCAL_LIMIT = 8
WEIGHTS = {'view': .02, 'class': .04, 'single': .08, 'multi': .10}


def component_visibility(weak_dates, short_dates, windows, minimum=3):
    result = []
    for left, right in windows:
        a, b = np.searchsorted(short_dates, [weak_dates[left], weak_dates[right-1]], side='left')
        b = int(np.searchsorted(short_dates, weak_dates[right-1], side='right'))
        result.append((int(a), b) if len(np.unique(short_dates[a:b])) >= minimum else None)
    return tuple(result)


def exclusive_levels(tier, high, class_ready, local):
    result = []
    for i, (eligible, ready) in enumerate(zip(high.tolist(), class_ready.tolist())):
        if tier == 0:
            result.append('none' if eligible else 'view')
        elif not ready:
            result.append('view')
        else:
            result.append(local.get(i, 'class') if tier >= 2 else 'class')
    return result


def class_distances(query, centres, labels):
    if len(centres) < 2 or any(not len(x) for x in centres):
        raise ValueError('Class comparison needs source centres for each shared source label')
    z = F.normalize(query, dim=-1)
    distances = torch.stack([(1-z @ centre.to(z).T).amin(1) for centre in centres], dim=1)
    y = torch.as_tensor(labels, device=query.device)
    positive = distances.gather(1, y[:, None]).squeeze(1)
    negative = distances.scatter(1, y[:, None], torch.inf).amin(1)
    return positive, negative


def alignment_penalty(same, rival):
    return same + .5 * (same-rival+.05).clamp_min(0.)


def read_prior(path, config):
    root = Path(path)
    panel = json.loads((root/'panel.json').read_text(encoding='utf-8'))
    source = root/'selector_source'
    packet = json.loads((source/'prototype_catalog.json').read_text(encoding='utf-8'))
    if (panel['source'] != config.source or panel['target'] != config.target
            or panel['checkpoint_sha256'] != config.structure_checkpoint_sha256
            or packet['classes'] != config.classes):
        raise ValueError('The prior must use the same source checkpoint, class order and domain pair')
    verified = {}
    with (source/'prototype_by_class.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if (row['domain'], row['view'], row['policy']) != ('source', 'full', 'budget_local'):
                continue
            comparable = int(row['unique_comparable_parcels'] or 0)
            quality = float(row['win_rate_given_comparable'] or 0)
            if int(row['parts']) == 1 and comparable >= 10 and quality > .50 and float(row['overall_margin_mean'] or 0) > 0:
                verified[row['pattern']] = (int(row['same_class_wins']), comparable)
            if int(row['parts']) == 2 and int(row['unique_qualified_parcels'] or 0) >= 10:
                verified[row['pattern']] = (int(row['unique_qualified_parcels']), comparable)
    modes = defaultdict(dict)
    for prototype in packet['global_prototypes']:
        for name, info in prototype['class_stats'].items():
            for mode in info['modes']:
                key = int(prototype['id']), int(mode['mode'])
                modes[int(name)][key] = dict(mode, shape=np.asarray(prototype['shape'], dtype=np.float32))
    patterns, positives = defaultdict(list), defaultdict(list)
    for p in packet['patterns']:
        label = int(p['id'].split(':')[0])
        if p['support'] < SETTINGS['min_support_count'] or p['parts'] not in (1, 2):
            continue
        p['keys'] = tuple(map(tuple, p['keys']))
        patterns[label].append(p)
        if p['id'] in verified:
            positives[label].append(p)
    # Limit the per-step search; the larger source bank remains available for rival comparisons.
    accepted = {label: {size: sorted((p for p in group if p['parts'] == size),
                                   key=lambda p: (-verified[p['id']][0], -p['support'], p['id']))[:8]
                        for size in (1, 2)} for label, group in positives.items()}
    bank = dict(modes=dict(modes), patterns=dict(patterns), evaluated=dict(patterns),
                projection={k: np.asarray(v, dtype=np.float32) for k, v in packet['projection'].items()})
    return bank, accepted, panel


def _keep_mask(info):
    return info['gate'][:, 0].gather(1, info['segments'].clamp_min(0)).bool() & info['valid_time']


def _centres(features, clusters=3):
    x = F.normalize(features, dim=-1)
    centre = x[(x @ F.normalize(x.mean(0), dim=0)).argmax()][None]
    for _ in range(1, min(clusters, max(1, len(x)//4))):
        next_id = (x @ centre.T).amax(1).argmin()
        centre = torch.cat((centre, x[next_id][None]), 0)
    for _ in range(4):
        owners = (x @ centre.T).argmax(1)
        centre = torch.stack([F.normalize(x[owners == i].mean(0), dim=0) if bool((owners == i).any())
                              else centre[i] for i in range(len(centre))])
    return centre


class CalendarReference:
    def attach(self, teacher):
        self.reference = deepcopy(teacher).requires_grad_(False).eval()

    @torch.no_grad()
    def spatial(self, inputs):
        pixels, mask, _, extra = inputs
        return self.reference.spatial_encoder(pixels, mask, extra)

    @torch.no_grad()
    def anchors(self, weak, raw, parcels=None):
        _, mask, dates, _ = weak
        valid = mask.bool().any(-1)
        missing = list(range(len(dates))) if parcels is None else [
            i for i, parcel in enumerate(parcels) if parcel not in self.cuts]
        new = {}
        if missing:
            cfg = self.config
            labels = segment_pelt(raw[missing], valid[missing], cfg.pelt_penalty,
                                  cfg.pelt_min_size, cfg.pelt_penalty_mode)
            for i, row in zip(missing, labels.cpu().numpy()):
                real = row >= 0
                new[i] = calendar_cuts(dates[i].cpu().numpy()[real], row[real])
            if parcels is not None:
                self.cuts.update({parcels[i]: cut for i, cut in new.items()})
        return [new[i] for i in range(len(dates))] if parcels is None else [self.cuts[p] for p in parcels]

    @torch.no_grad()
    def prepare_target(self, weak, strong, parcels, keep):
        self.batch_parcels = parcels
        self.weak_raw = self.spatial(weak)
        self.weak_cuts = self.anchors(weak, self.weak_raw, parcels)
        self.segments = calendar_batch(strong[2][keep], strong[1][keep].bool().any(-1),
                                       [self.weak_cuts[i] for i in keep.nonzero(as_tuple=True)[0].tolist()])

    @torch.no_grad()
    def evaluate_segments(self, inputs):
        cuts = self.anchors(inputs, self.spatial(inputs))
        return calendar_batch(inputs[2], inputs[1].bool().any(-1), cuts)


class ShapeletHierarchy(CalendarReference):
    def __init__(self, config, splits):
        self.config, self.splits = config, splits
        self.tier = ROUTES[config.combination_uda]
        self.bank, self.positive, self.prior = read_prior(config.hierarchy_prior, config)
        self.cuts = {}
        self.stats = defaultdict(Counter)
        self.parcels = defaultdict(lambda: defaultdict(set))

    @torch.no_grad()
    def begin_epoch(self, epoch, selector):
        from utils.segment_training import sample_to_device
        self.active = epoch >= WARMUP
        if epoch:
            return
        config = self.config
        fine = json.loads((Path(config.structure_checkpoint).parent.parent/'split_indices.json').read_text())
        ids = set(fine[config.source]['train']) & set(self.splits[config.source]['train'])
        loader = panel_loader(config, {config.source: {'train': ids}}, config.source, 'train', 128)
        blocks = defaultdict(list)
        all_blocks = defaultdict(list)
        for sample in loader:
            inputs = sample_to_device(sample, config.device)
            _, keep, info = structure_forward(self.reference, selector, *inputs, variant='inshape',
                penalty=config.pelt_penalty, min_size=config.pelt_min_size,
                penalty_mode=config.pelt_penalty_mode, combination_uda=config.combination_uda,
                domain='source', full_loss=False, deterministic=True)
            latent = self.reference.temporal_encoder(info['features'], inputs[2],
                return_attention_scores=True, valid_time=_keep_mask(info))[0]
            for x, y, predicted in zip(latent, sample['label'].tolist(), keep.argmax(1).tolist()):
                all_blocks[y].append(x)
                if y == predicted:
                    blocks[y].append(x)
        if any(not all_blocks[i] for i in range(config.num_classes)):
            raise ValueError('A shared class is missing from the source prototype panel')
        # A class without source-correct examples is reported and cannot assign coarse guidance.
        self.supported = torch.tensor([len(blocks[i]) >= 3 for i in range(config.num_classes)],
                                      device=config.device)
        self.centres = tuple(_centres(torch.stack(blocks[i] if blocks[i] else all_blocks[i]))
                             for i in range(config.num_classes))
        metadata = [dict(crop=name, source_examples=len(all_blocks[i]), source_correct=len(blocks[i]),
                         class_usable=bool(self.supported[i]), singles=len(self.positive.get(i, {}).get(1, ())),
                         pairs=len(self.positive.get(i, {}).get(2, ()))) for i, name in enumerate(config.classes)]
        (Path(config.fold_dir)/'hierarchy_prototypes.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    @torch.no_grad()
    def member(self, weak_date, weak_raw, cuts, short_date, short_raw, label, rivals, anchor, tier):
        from utils.source_segment_refinement import calendar_labels
        fe = self.bank['projection']
        weak_shape, short_shape = project(weak_raw, fe), project(short_raw, fe)
        weak_query = WindowMatcher(weak_date, weak_shape, self.bank)
        short_query = WindowMatcher(short_date, short_shape, self.bank)
        windows = tuple(interval_masks(weak_date, calendar_labels(weak_date, cuts))[2])
        candidates, singles, reasons = [], [], Counter()
        support = self.positive.get(label, {})
        if not support.get(1) and (tier < 3 or not support.get(2)):
            reasons['no_local_source_prototype'] += 1
        for size in ((2, 1) if tier == 3 else (1,)):
            for pattern in support.get(size, ()):
                match = weak_query.match(label, pattern, windows, len(weak_date))
                if match is None:
                    reasons['no_weak_match'] += 1
                    continue
                visible = component_visibility(weak_date, short_date, match[1])
                if any(part is None for part in visible):
                    reasons['missing_short_component'] += 1
                parts = [(key, window) for key, window in zip(pattern['keys'], visible) if window is not None]
                if len(parts) == size:
                    candidates.append((size, parts, 'joint' if size == 2 else 'standalone'))
                if size == 2:
                    origin = 'pair_missing_component' if len(parts) < 2 else 'pair_single_fallback'
                    singles.extend((1, [p], origin) for p in parts)
        candidates += singles
        scored = {}
        for size, parts, origin in candidates:
            keys, positions = map(tuple, zip(*parts))
            if (keys, positions) in scored:
                continue
            scores = []
            for key, (a, b) in parts:
                shape = self.bank['modes'][label][key]['shape']
                scores.append(dtw(short_shape[a:b], shape))
            if max(scores) > SETTINGS['dtw_limit']:
                reasons['short_shape_rejected'] += 1
                continue
            distance = float(np.mean(scores))
            rival_cost, rival_label, _, rival_keys = short_query.rivals(rivals, positions, details=True)
            status = rival_result(distance, rival_cost)
            if status != 'same_class_wins':
                reasons[status] += 1
                continue
            scored[keys, positions] = (size, distance, keys, positions, rival_label, rival_keys, origin)
        if not scored:
            return None, reasons
        # Validate the actual short-view classifier evidence on the frozen source backbone.
        valid = torch.ones((1, len(short_date)), dtype=torch.bool, device=self.config.device)
        time = torch.as_tensor(short_date[None], device=valid.device)
        feature = torch.as_tensor(short_raw[None], device=valid.device)
        probe = CombinationProbe(self.reference, feature, time, valid)
        masks = {anchor.tobytes(): anchor}
        for _, _, _, positions, _, _, _ in scored.values():
            chosen = points_mask(positions, len(short_date))
            masks[chosen.tobytes()] = chosen
            for w in positions:
                single = points_mask((w,), len(short_date))
                masks[single.tobytes()] = single
        z = mask_logits(probe, 0, list(masks.values()), valid[0])
        margins = dict(zip(masks, z[:, label] - np.delete(z, label, axis=1).max(1)))
        for entry in sorted(scored.values(), key=lambda e: (-e[0], e[1])):
            size, _, keys, positions, rival_label, rival_keys, origin = entry
            chosen = points_mask(positions, len(short_date))
            margin = margins[chosen.tobytes()]
            parts = [margins[points_mask((w,), len(short_date)).tobytes()] for w in positions]
            if (margin <= 0 or (size == 2 and margin <= max(parts))
                    or margin + .25 < margins[anchor.tobytes()]):
                reasons['short_classifier_rejected'] += 1
                continue
            reasons['accepted_'+origin] += 1
            return (size, keys, positions, rival_label, rival_keys, short_shape), reasons
        return None, reasons

    def loss(self, student, teacher, target_info, target_logits, weak, strong,
             high, teacher_probs, shift, diagnostic_labels, step):
        cfg = self.config
        device = teacher_probs.device
        target_labels = teacher_probs.argmax(1)
        rows = high.nonzero(as_tuple=True)[0]
        ready = torch.zeros_like(high)
        if target_info is not None and target_logits is not None:
            ready[rows] = (self.supported[target_labels[rows]]
                           & (target_logits.detach().argmax(1) == target_labels[rows]))
        tier = self.tier if self.active else 0
        local = {}
        if self.active:
            short_valid = strong[1].bool().any(-1)
            short_reference = self.spatial(strong)
        if tier >= 2 and target_info is not None:
            chosen = ready.nonzero(as_tuple=True)[0]
            if len(chosen):
                # Rotate positions in the accepted batch across steps.
                chosen = chosen.roll(-(step * LOCAL_LIMIT) % len(chosen))[:LOCAL_LIMIT]
            selected = _keep_mask(target_info)
            row_index = {i: j for j, i in enumerate(rows.tolist())}
            for i in chosen.tolist():
                y = int(target_labels[i])
                rival_scores = teacher_probs[i].clone()
                rival_scores[y] = -torch.inf
                rivals = rival_scores.topk(min(2, cfg.num_classes-1)).indices.tolist()
                w = weak[1][i].bool().any(-1)
                s = short_valid[i]
                stat = self.stats[int(diagnostic_labels[i])]
                stat['local_searched'] += 1
                match, reasons = self.member(
                    weak[2][i, w].cpu().numpy()+shift, self.weak_raw[i, w].cpu().numpy(),
                    np.asarray(self.weak_cuts[i])+shift, strong[2][i, s].cpu().numpy()+shift,
                    short_reference[i, s].cpu().numpy(), y, rivals,
                    selected[row_index[i], s].cpu().numpy(), tier)
                stat.update(reasons)
                if match:
                    local[i] = match
        levels = (exclusive_levels(tier, ready, ready,
                                   {i: 'multi' if m[0] == 2 else 'single' for i, m in local.items()})
                  if self.active else ['none']*len(ready))
        for i, (truth, label, level, is_ready) in enumerate(zip(
                diagnostic_labels.tolist(), target_labels.tolist(), levels, ready.tolist())):
            stat = self.stats[truth]
            parcel = self.batch_parcels[i]
            self.parcels[truth]['seen'].add(parcel)
            self.parcels[truth][level].add(parcel)
            stat['seen'] += 1
            stat['teacher_high'] += bool(high[i])
            stat['class_ready'] += is_ready
            stat[level] += 1
            if level in ('class', 'single', 'multi'):
                self.parcels[truth]['class_guided'].add(parcel)
                stat['class_guided'] += 1
                stat['class_correct'] += truth == label
        if not self.active:
            return teacher_probs.new_zeros(())

        raw = short_reference.clone()
        if target_info is not None:
            raw[rows] = target_info['raw_features'].detach()
        transformed = student.adapt_features(raw.detach(), strong[2], short_valid, domain='target')
        losses = []
        vrows = [i for i, name in enumerate(levels) if name == 'view']
        if vrows:
            wdates, sdates = weak[2][vrows], strong[2][vrows]
            idx = torch.searchsorted(wdates.contiguous(), sdates.contiguous()).clamp_max(wdates.size(1)-1)
            visible = (wdates.gather(1, idx) == sdates) & short_valid[vrows]
            with torch.no_grad():
                weak_transformed = teacher.adapt_features(self.weak_raw[vrows], wdates,
                    weak[1][vrows].bool().any(-1), domain='target')
                anchor = weak_transformed.gather(1, idx[..., None].expand(-1, -1, transformed.size(-1)))
            distance = (transformed[vrows] - anchor).square().mean(-1)
            per_parcel = (distance * visible).sum(1) / visible.sum(1).clamp_min(1)
            losses.append(WEIGHTS['view'] * per_parcel.sum())
            for i, has_dates in zip(vrows, visible.any(1).tolist()):
                self.stats[int(diagnostic_labels[i])]['view_with_shared_dates'] += has_dates

        coarse = [i for i, name in enumerate(levels) if name == 'class']
        if coarse:
            positions = torch.full((len(levels),), -1, device=device, dtype=torch.long)
            positions[rows] = torch.arange(len(rows), device=device)
            keep = _keep_mask(target_info)[positions[coarse]]
            y = target_labels[coarse]
            z = self.reference.temporal_encoder(transformed[coarse], strong[2][coarse],
                return_attention_scores=True, valid_time=keep)[0]
            losses.append(WEIGHTS['class'] * alignment_penalty(*class_distances(z, self.centres, y)).sum())
        if local:
            bank = self.bank
            rotation = transformed.new_tensor(bank['projection']['basis']) / transformed.new_tensor(
                bank['projection']['scale'])[:, None]
            mean = transformed.new_tensor(bank['projection']['mean'])
            projected = (transformed-mean) @ rotation.T
            for i, (size, keys, positions, rival_label, rival_keys, shape) in local.items():
                fragments = []
                summaries = []
                label = int(target_labels[i])
                z = projected[i, short_valid[i]]
                for key, rival_key, (a, b) in zip(keys, rival_keys, positions):
                    positive = bank['modes'][label][key]['shape']
                    negative = bank['modes'][rival_label][rival_key]['shape']
                    _, ppath = dtw(shape[a:b], positive, return_path=True)
                    _, npath = dtw(shape[a:b], negative, return_path=True)
                    same = path_mse(z[a:b], z.new_tensor(positive), ppath)
                    rival = path_mse(z[a:b], z.new_tensor(negative), npath)
                    fragments.append(alignment_penalty(same, rival))
                    summaries.append((z[a:b].mean(0), z.new_tensor(positive).mean(0)))
                tier_key = 'multi' if size == 2 else 'single'
                alignment = torch.stack(fragments).mean()
                if size == 2:
                    (first, ref_first), (second, ref_second) = summaries
                    alignment = alignment + .25 * ((second-first)-(ref_second-ref_first)).square().mean()
                losses.append(WEIGHTS[tier_key] * alignment)
        self.weak_raw = None
        return torch.stack(losses).sum()/len(levels) if losses else teacher_probs.new_zeros(())

    def end_epoch(self, epoch):
        config = self.config
        # Rows retain actual target labels only for diagnostics, separate from pseudo-label routing.
        series = {config.classes[y]: dict(c, **{f'unique_{level}': len(ids)
                                               for level, ids in self.parcels[y].items()})
                  for y, c in sorted(self.stats.items())}
        row = dict(epoch=epoch, active=self.active, classes=series)
        with (Path(config.fold_dir)/'hierarchy_coverage.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row) + '\n')
        print(f'HIERARCHY_COVERAGE|epoch={epoch}|samples={sum(x["seen"] for x in series.values())}', flush=True)
        self.stats.clear()
        self.parcels.clear()
