"""Source-only structure finetuning and opt-in structure-guided TimeMatch UDA.

The content-only variant adapts INSHAPE's segment selection to the same PSE-LTAE
predictor as the attention variant. It is not a reproduction of InceptionTime.
"""
import csv
import hashlib
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from models.stclassifier import PseLTae
from models.segment_selector import SegmentSelector
from utils.segment_structure import structure_forward
from utils.focal_loss import FocalLoss


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_to_device(sample, device):
    return tuple(sample[key].to(device) if key in sample else None
                 for key in ('pixels', 'valid_pixels', 'positions', 'extra'))


def structure_statistics(info, *, include_regions=False):
    stats = {key: float(info[key].detach().float().mean())
             for key in ('selected_count', 'candidate_count', 'coverage', 'fallback_rate')}
    event = info.get('combination', {}).get('event')
    if 'empty_probability' in info:
        stats['empty_probability'] = float(info['empty_probability'].mean())
    if include_regions or 'empty_probability' in info or event is not None:
        gate = info['gate'][:, 0].detach().bool()
        starts = gate[:, :1].long().sum(-1) + (gate[:, 1:] & ~gate[:, :-1]).sum(-1)
        stats['separated_rate'] = float((starts > 1).float().mean())
        if include_regions:
            stats['selected_regions'] = float(starts.float().mean())
    if event is not None:
        for key, value in event.items():
            stats[key+'_rate'] = float(value.float().mean())
    return stats


def weighted_sparse_loss(config, info):
    loss = config.sparse_weight * info['sparse_loss']
    if 'empty_loss' in info:
        loss = loss + config.empty_scan_weight * info['empty_loss']
    return loss


def write_history(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_refinement_training(adapt=5, guided=False):
    from utils.source_segment_refinement import SourceRefinement

    if not callable(getattr(SourceRefinement, 'refine_round_step', None)):
        raise RuntimeError('Sync utils/source_segment_refinement.py before running staged refinement')
    if adapt == 3 or guided:
        from utils.refinement_probe import RefinementProbe
        return RefinementProbe


def train_source_structure_epochs(model, selector, loader, config, writer=None, refinement=None,
                                  safety_val_loader=None, *, source_calendar=None):
    consistency_weight = getattr(config, 'consistency_weight', None)
    necessity_weight = getattr(config, 'necessity_weight', 0.)
    delete_weight = getattr(config, 'iterative_delete_weight', 0.)
    delete_stop = getattr(config, 'delete_stop', False)
    combinations = getattr(config, 'segment_combinations', False)
    if combinations:
        from utils.segment_combinations import summarize_diagnostics
    if delete_stop:
        from utils.segment_delete_stop import proposal_ratio
    if delete_weight:
        from utils.segment_iterative_supervision import iterative_supervision
    if necessity_weight:
        from utils.segment_necessity import source_necessity
    if consistency_weight is not None:
        from utils.segment_consistency import source_consistency
    if not len(loader):
        raise ValueError('No complete source batches for structure finetuning')
    ltae_only = getattr(config, 'finetune_ltae_only', False)
    rounds = getattr(config, 'refinement_rounds', 0)
    frozen = (model.spatial_encoder, model.decoder) if ltae_only or refinement is not None else ()
    freeze = getattr(config, 'finetune_freeze', None)
    if freeze == 'pse':
        frozen = (model.spatial_encoder,)
    elif freeze == 'classifier':
        frozen = (model.decoder,)
    for module in frozen:
        module.requires_grad_(False)
    if refinement is not None:
        from utils.source_segment_refinement import SETTINGS
        refinement.initialize(model)
    optimizer = torch.optim.Adam([{'params': (p for p in model.parameters() if p.requires_grad)},
        {'params': selector.parameters(), 'lr': config.selector_lr}],
        lr=config.lr, weight_decay=config.weight_decay)
    schedule_epochs = getattr(config, 'source_schedule_epochs', config.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, schedule_epochs*len(loader))
    criterion, history = FocalLoss(gamma=config.focal_loss_gamma), []
    for epoch in range(config.epochs):
        model.train()
        for module in frozen:
            module.eval()
        selector.train()
        rows = []
        combination_rows = []
        for sample in loader:
            pixels, mask, dates, extra = sample_to_device(sample, config.device)
            labels = sample['label'].to(config.device)
            options = {}
            if delete_stop:
                options.update(delete_stop_labels=labels, delete_stop_ratio=proposal_ratio(epoch+1))
            if combinations:
                options['combination_labels'] = labels
            calendar = source_calendar if source_calendar is not None else refinement
            if calendar is not None:
                segments = calendar.labels(sample['parcel_index'], sample['positions'],
                                           sample['valid_pixels'].bool().any(-1))
                options['segments_override'] = segments.to(config.device)
            _, keep, info = structure_forward(model, selector, pixels, mask, dates, extra,
                variant=config.variant, full_loss=False, unified=True, penalty=config.pelt_penalty,
                min_size=config.pelt_min_size, penalty_mode=config.pelt_penalty_mode, **options)
            keep_loss = criterion(keep, labels)
            consistency_stats = {}
            if delete_stop:
                policy = info['delete_stop']
                loss = keep_loss + policy['stop_loss'] + policy['delete_loss']
                if 'safety_loss' in policy:
                    loss = loss + policy['safety_loss']
                consistency_stats = {key: float(value.detach()) if torch.is_tensor(value) else value
                                     for key, value in policy.items()}
                consistency_stats['proposal_ratio'] = proposal_ratio(epoch+1)
            elif combinations:
                result = info['combination']
                loss = keep_loss + result['proposal_loss'] + result['ranking_loss']
                consistency_stats = {
                    key: float(result[key].detach())
                    for key in ('proposal_loss', 'ranking_loss', 'train_full_fallback')
                }
                if getattr(config, 'followup_three_loss', False):
                    from utils.followup_selector import three_loss
                    auxiliary, metrics = three_loss(info, dates, keep, labels)
                    loss = loss + auxiliary
                    consistency_stats.update(metrics)
                combination_rows.append({key: value.cpu() for key, value in result['diagnostic'].items()})
            else:
                loss = keep_loss + weighted_sparse_loss(config, info)
            if consistency_weight is not None:
                probabilities_info = info if consistency_weight else {
                    **info, 'probabilities': info['probabilities'].detach()}
                consistency, matches = source_consistency(probabilities_info, dates, keep.detach(), labels)
                if consistency_weight:
                    loss = loss + consistency_weight * consistency
                consistency_stats = dict(consistency=float(consistency.detach()), consistency_matches=matches)
            if necessity_weight:
                necessity, pairs = source_necessity(model, info, dates, labels)
                loss = loss + necessity_weight * necessity
                consistency_stats.update(necessity=float(necessity.detach()), necessity_pairs=pairs)
            if delete_weight:
                deletion, signals = iterative_supervision(model, info, dates, labels)
                loss = loss + delete_weight * deletion
                consistency_stats.update(iterative_delete=float(deletion.detach()), **signals)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite source structure loss')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            rows.append(dict(total=float(loss.detach()), keep=float(keep_loss.detach()),
                sparse=0. if delete_stop or combinations else float(info['sparse_loss'].detach()),
                **structure_statistics(info, include_regions=bool(getattr(config, 'structured_calendar', None))),
                **consistency_stats))
        record = dict(epoch=epoch+1, variant=config.variant,
                      **{key: sum(row[key] for row in rows)/len(rows) for key in rows[0]})
        if combinations:
            values = {key: torch.cat([row[key] for row in combination_rows]) for key in combination_rows[0]}
            record.update(summarize_diagnostics(values))
        history.append(record)
        write_history(Path(config.fold_dir)/'structure_finetuning.csv', history)
        print('STRUCTURE_FINETUNE|' + json.dumps(record), flush=True)
        if writer:
            for key, value in record.items():
                if isinstance(value, (float, int)):
                    writer.add_scalar('structure_finetune/'+key, value, epoch+1)
        if refinement is not None:
            if rounds:
                refinement.refine_round_step(model, selector, epoch+1)
            elif epoch+1 == SETTINGS['update_epoch']:
                refinement.update(model, selector)
    refinement_record = {}
    if refinement is not None:
        if rounds and len(refinement.round_history) != 2 * rounds:
            raise RuntimeError('Source training did not complete the requested refinement schedule')
        refinement.finish(model, selector)
        if rounds:
            refinement_record.update(refinement_rounds=rounds, refinement_round_history=refinement.round_history,
                                     refinement_adapt_epochs=config.refinement_adapt_epochs)
            if getattr(config, 'shapelet_guided_merge', False):
                refinement_record.update(shapelet_guided_merge=True, refinement_options=config.refinement_options,
                                         refinement_epoch_plan=config.refinement_epoch_plan)
            if getattr(config, 'global_shapelets', False):
                refinement_record['global_shapelets'] = True
            if getattr(config, 'temporal_adapter', False):
                refinement_record['temporal_adapter'] = True
        else:
            refinement_record['refinement_snapshot_sha256'] = hashlib.sha256(
                (refinement.folder / 'update_epoch10.pt').read_bytes()).hexdigest()
    if getattr(config, 'delete_stop_safety', False):
        from utils.segment_delete_stop_calibration import calibrate
        if safety_val_loader is None:
            raise ValueError('Deletion safety requires a separate Source validation loader')
        config.delete_safety_threshold = selector.safety_threshold = calibrate(model, selector, safety_val_loader, config)
        write_resolved(config)
    torch.save(dict(state_dict=model.state_dict(), selector_state_dict=selector.state_dict(),
                    role='source_structure', completed_epochs=config.epochs, variant=config.variant,
                    classification_path='keep_only_unified',
                    selector_protocol=getattr(config, 'selector_protocol', 'legacy'),
                    pelt_penalty=config.pelt_penalty,
                    sparse_weight=config.sparse_weight,
                    empty_scan_weight=getattr(config, 'empty_scan_weight', 0.),
                    consistency_weight=consistency_weight,
                    necessity_weight=necessity_weight,
                    iterative_delete_weight=delete_weight,
                    delete_stop=delete_stop,
                    segment_combinations=combinations,
                    combination_guarded=getattr(config, 'combination_guarded', False),
                    followup_three_loss=getattr(config, 'followup_three_loss', False),
                    delete_stop_safety=getattr(config, 'delete_stop_safety', False),
                    delete_safety_threshold=getattr(config, 'delete_safety_threshold', None),
                    finetune_ltae_only=ltae_only,
                    finetune_freeze=freeze,
                    phenology_cuts=getattr(config, 'phenology_cuts', False),
                    structured_calendar=bool(getattr(config, 'structured_calendar', None)),
                    structured_pelt=getattr(config, 'structured_pelt', False),
                    segment_refine=refinement is not None,
                    source_init=getattr(config, 'source_init', 'checkpoint'),
                    source=config.source, original_source_checkpoint_sha256=config.original_source_checkpoint_sha256,
                    **refinement_record),
               Path(config.fold_dir)/'model.pt')
    return history


class StructureRuntime:
    def __init__(self, config, selector, splits=None):
        from utils.combination_shapelet import ALIGN_ROUTES, HIERARCHY_ROUTES, TRUE_ROUTES, WHOLE_ROUTES, ShapeletCombinationUDA
        self.config, self.selector = config, selector
        self.combination_uda = getattr(config, 'combination_uda', None)
        self.whole_train_ranker = (self.combination_uda in WHOLE_ROUTES
                                   and getattr(config, 'whole_rank_experiment', None) in ('uda', 'both'))
        self.view_rank = self.landmarks = self.followup_calendar = None
        if getattr(config, 'followup_rank', False):
            from utils.followup_selector import TargetViewRanking
            self.view_rank = TargetViewRanking(config)
        if getattr(config, 'followup_cuts', None):
            from utils.followup_segmentation import FollowupCalendar
            self.followup_calendar = FollowupCalendar(config)
        if getattr(config, 'followup_landmark', None):
            from utils.followup_landmarks import LandmarkAlignment
            self.landmarks = LandmarkAlignment(config, splits)
        self.train_ranker = (self.combination_uda == 'shapelet_rank' or self.whole_train_ranker
                             or self.view_rank is not None)
        self.target_truth = self.combination_uda in TRUE_ROUTES
        self.alignment = ShapeletCombinationUDA(config, splits) if self.combination_uda in ALIGN_ROUTES else None
        self.hierarchy = None
        self.whole = None
        if self.combination_uda in HIERARCHY_ROUTES:
            from utils.shapelet_hierarchy import ShapeletHierarchy
            self.hierarchy = ShapeletHierarchy(config, splits)
        if self.combination_uda in WHOLE_ROUTES:
            from utils.whole_shapelet_uda import WholeShapeletUDA
            self.whole = WholeShapeletUDA(config, splits)
        self.calendar_alignment = self.whole or self.hierarchy
        self.calendar = self.calendar_alignment or self.followup_calendar
        self.validation_loader = None
        self.history, self.rows, self.statistics = [], [], {}
        self.reset_step()

    def attach(self, student, teacher):
        self.student, self.teacher = student, teacher
        self.selector.to(next(student.parameters()).device).train()
        if self.combination_uda:
            self.selector.requires_grad_(False).eval()
        if self.train_ranker:
            self.selector.rank.requires_grad_(True)
        if self.calendar is not None:
            self.calendar.attach(teacher)
        self.teacher_selector = None
        if getattr(self.config, 'teacher_keep', False):
            self.teacher_selector = (self.selector if self.combination_uda else
                                     deepcopy(self.selector).requires_grad_(False).eval())

    @torch.no_grad()
    def teacher_classification(self, pixels, mask, positions, extra):
        _, keep, info = structure_forward(
            self.teacher, self.teacher_selector, pixels, mask, positions, extra,
            variant=self.config.variant, deterministic=True, penalty=self.config.pelt_penalty,
            min_size=self.config.pelt_min_size, penalty_mode=self.config.pelt_penalty_mode)
        return keep, structure_statistics(info)

    @torch.no_grad()
    def update_teacher_selector(self, decay):
        if self.combination_uda:
            return
        for ema, current in zip(self.teacher_selector.parameters(), self.selector.parameters()):
            ema.lerp_(current, 1. - decay)
        for ema, current in zip(self.teacher_selector.buffers(), self.selector.buffers()):
            ema.copy_(current)

    def reset_step(self):
        self.full_source = self.keep_source = self.source_info = self.target_info = None
        self.statistics = {}

    def classification(self, pixels, mask, positions, extra, domain='source', applied_shift=0):
        _, keep, info = structure_forward(self.student, self.selector, pixels, mask, positions, extra,
            variant=self.config.variant, full_loss=False, unified=True,
            penalty=self.config.pelt_penalty, min_size=self.config.pelt_min_size,
            penalty_mode=self.config.pelt_penalty_mode, combination_uda=self.combination_uda,
            domain=domain, combination_rank=(self.view_rank is not None or
                                             domain == 'target' and self.combination_uda == 'shapelet_rank'),
            segments_override=self.calendar.segments
            if self.calendar is not None and domain == 'target' else None)
        self.statistics.update({domain+'/'+key: value for key, value in structure_statistics(info).items()})
        if domain == 'source':
            self.keep_source, self.source_info = keep, info
        else:
            self.target_info = info
        return keep

    def source_loss(self, criterion, labels):
        keep = criterion(self.keep_source, labels)
        self.statistics.update(source_keep=float(keep.detach()))
        return keep

    def sparse_loss(self):
        if self.combination_uda:
            return self.keep_source.new_zeros(())
        loss = weighted_sparse_loss(self.config, self.source_info)
        self.statistics['sparse'] = float(self.source_info['sparse_loss'].detach())
        if self.target_info is not None:
            loss = loss + weighted_sparse_loss(self.config, self.target_info)
            self.statistics['sparse'] += float(self.target_info['sparse_loss'].detach())
        return loss

    def record_step(self, source_loss, target_loss, confidence, pseudo_mask):
        self.rows.append(dict(self.statistics, source_classification=float(source_loss.detach()),
            target_classification=float(target_loss), teacher_confidence=float(confidence.mean()),
            pseudo_coverage=float(pseudo_mask.float().mean())))

    def begin_epoch(self, epoch):
        if self.alignment is not None:
            self.alignment.begin_epoch(epoch, self.teacher, self.selector)
        if self.calendar_alignment is not None:
            self.calendar_alignment.begin_epoch(epoch, self.selector)
        if self.view_rank is not None:
            self.view_rank.begin_epoch(epoch)
        if self.landmarks is not None:
            self.landmarks.begin_epoch(epoch)

    def combination_loss(self, step, inputs, labels, teacher_probs, shift):
        if self.alignment is None or self.target_info is None or step % 4:
            return self.keep_source.new_zeros(())
        rival = teacher_probs.clone().scatter_(1, labels[:, None], -1.).argmax(1)
        loss, pairs = self.alignment.loss(self.student, self.teacher, self.target_info, inputs,
                                         labels, rival, shift, self.train_ranker)
        self.statistics.update(combination_aux=float(loss.detach()), ranking_pairs=pairs)
        return loss

    def end_epoch(self, epoch, shift):
        if self.alignment is not None:
            self.alignment.end_epoch(epoch)
        if self.calendar_alignment is not None:
            self.calendar_alignment.end_epoch(epoch)
        if self.landmarks is not None:
            self.landmarks.end_epoch(epoch)
        if self.view_rank is not None:
            with (Path(self.config.fold_dir) / 'view_rank_coverage.jsonl').open('a', encoding='utf-8') as out:
                print(json.dumps(dict(epoch=epoch, by_class={
                    crop: dict(evaluated=v[0], supervised=v[1], correct=v[2])
                    for crop, v in self.view_rank.counts.items()})), file=out)
        keys = sorted(set().union(*(row.keys() for row in self.rows)))
        record = dict(epoch=epoch, variant=self.config.variant, target_to_source_shift=shift,
            **{key: sum(row.get(key, 0.) for row in self.rows)/len(self.rows) for key in keys})
        self.history.append(record)
        write_history(Path(self.config.fold_dir)/'structure_uda.csv', self.history)
        print('STRUCTURE_UDA|' + json.dumps(record), flush=True)
        self.rows.clear()

    def capture(self, epoch):
        if self.validation_loader is None or epoch not in (0, 5, 20):
            return
        device = next(self.student.parameters()).device
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        py_state, np_state = random.getstate(), np.random.get_state()
        modes = [(module, module.training) for module in self.student.modules()]
        try:
            with torch.random.fork_rng(devices=devices):
                evaluate_structure(self.student, self.selector, self.validation_loader, self.config,
                                   self.config.target, 0, epoch=epoch)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            for module, training in modes:
                module.training = training


def prepare(config, source_only=False):
    from train import prepare_data_protocol, create_train_val_test_folds
    config = deepcopy(config)
    config.original_weights = config.weights
    if source_only:
        config.target = config.source
    seed_all(config.seed)
    config.fold_dir = str(Path(config.output_dir)/'fold_0')
    indices, _ = prepare_data_protocol(config)
    protocol_file = 'closed_set_protocol.json' if config.closed_set else 'original_data_protocol.json'
    original_protocol = json.loads((Path(config.original_weights)/protocol_file).read_text())
    if config.classes != original_protocol['classes']:
        raise ValueError('Original Source classifier class order differs from current data protocol')
    if not config.closed_set and ('unknown' not in config.classes or original_protocol['source'] != config.source):
        raise ValueError('Original dataset runs require the matching source tile and its unknown class')
    splits = create_train_val_test_folds([config.source, config.target], config.num_folds,
        indices, config.val_ratio, config.test_ratio)[0]
    original = Path(config.original_weights)/'fold_0/model.pt'
    config.original_source_checkpoint_sha256 = hashlib.sha256(original.read_bytes()).hexdigest()
    with (Path(config.output_dir)/'split_indices.json').open('w') as stream:
        json.dump({domain: {part: sorted(ids) for part, ids in split.items()}
                   for domain, split in splits.items()}, stream)
    return config, splits


def write_resolved(config):
    with (Path(config.output_dir)/'resolved_config.json').open('w') as stream:
        json.dump(vars(config), stream, indent=2)


def new_models(config):
    from utils.combination_shapelet import SHAPELET_ROUTES, WHOLE_ROUTES
    route = getattr(config, 'combination_uda', None)
    transform = route in SHAPELET_ROUTES
    model = PseLTae(input_dim=config.input_dim, num_classes=config.num_classes,
                   with_extra=config.with_extra,
                   temporal_adapter=transform or getattr(config, 'temporal_adapter', False),
                   adapter_target_only=(transform and route not in WHOLE_ROUTES
                                        and not getattr(config, 'followup_shared', False))).to(config.device)
    if getattr(config, 'segment_combinations', False):
        from models.segment_combinations import CombinationSelector
        return model, CombinationSelector(config.selector_width, config.selector_heads,
                                          config.selector_dropout,
                                           guarded=getattr(config, 'combination_guarded', False),
                                           three_loss=getattr(config, 'followup_three_loss', False)).to(config.device)
    if getattr(config, 'delete_stop', False):
        from models.segment_delete_stop import DeleteStopSelector
        return model, DeleteStopSelector(config.selector_width, config.selector_heads, config.selector_dropout,
            safety=getattr(config, 'delete_stop_safety', False),
            safety_threshold=getattr(config, 'delete_safety_threshold', .50)).to(config.device)
    selector = SegmentSelector(width=config.selector_width, heads=config.selector_heads,
                               dropout=config.selector_dropout,
                               protocol=getattr(config, 'selector_protocol', 'legacy')).to(config.device)
    return model, selector


def finetune_structure(config):
    from dataset import PixelSetData, create_train_loader, create_evaluation_loaders
    from torchvision.transforms import Compose
    from transforms import RandomSamplePixels, RandomSampleTimeSteps, Normalize, ToTensor
    from torch.utils.tensorboard import SummaryWriter
    config, splits = prepare(config, source_only=True)
    write_resolved(config)
    model, selector = new_models(config)
    checkpoint = Path(config.weights)/'fold_0/model.pt'
    if getattr(config, 'source_init', 'checkpoint') != 'scratch':
        model.load_state_dict(torch.load(checkpoint, map_location=config.device, weights_only=False)['state_dict'])
    print('SOURCE_INITIALIZATION|'+json.dumps(dict(source_init=getattr(config, 'source_init', 'checkpoint'),
        source_checkpoint_loaded=getattr(config, 'source_init', 'checkpoint') != 'scratch', epochs=config.epochs)), flush=True)
    transform = Compose([RandomSamplePixels(config.num_pixels), RandomSampleTimeSteps(config.seq_length),
                         Normalize(), ToTensor()])
    dataset = PixelSetData(config.data_root, config.source, config.classes, transform,
        indices=splits[config.source]['train'], closed_set=config.closed_set, combine_spring_and_winter=False)
    loader = create_train_loader(dataset, config.batch_size, config.num_workers)
    calendar = None
    if getattr(config, 'phenology_cuts', False):
        from analysis.followup_landmarks import panel
        from utils.phenology_cuts import SourcePhenologyCalendar

        calendar = SourcePhenologyCalendar(config)
        calendar.prepare(model, panel(config, config.source, splits[config.source]['train']), fit=True)
    elif getattr(config, 'structured_calendar', None):
        from utils.structured_phenology_calendar import StructuredPhenologyCalendar
        calendar = StructuredPhenologyCalendar(config, splits)
    refinement = None
    if getattr(config, 'segment_refine', False):
        from utils.source_segment_refinement import SourceRefinement
        reference = PixelSetData(config.data_root, config.source, config.classes,
            Compose([RandomSamplePixels(config.num_pixels), Normalize(), ToTensor()]),
            indices=splits[config.source]['train'], closed_set=True, combine_spring_and_winter=False)
        refinement = SourceRefinement(reference, config)
        guided = getattr(config, 'shapelet_guided_merge', False)
        if getattr(config, 'refinement_rounds', 0) and (config.refinement_adapt_epochs == 3 or guided):
            RefinementProbe = validate_refinement_training(config.refinement_adapt_epochs, guided)
            validation = PixelSetData(config.data_root, config.source, config.classes, reference.transform,
                indices=splits[config.source]['val'], closed_set=True, combine_spring_and_winter=False)
            refinement.probe = RefinementProbe(validation, config, refinement.folder)
    writer = SummaryWriter(log_dir=config.tensorboard_log_dir)
    try:
        validation = None
        if getattr(config, 'delete_stop_safety', False):
            validation, _ = create_evaluation_loaders(config.source, splits, config, sample_pixels_val=False)
        train_source_structure_epochs(model, selector, loader, config, writer, refinement, validation,
                                      source_calendar=calendar)
    finally:
        writer.close()
    packet = torch.load(Path(config.fold_dir)/'model.pt', map_location=config.device, weights_only=False)
    if packet['completed_epochs'] != config.epochs or packet['role'] != 'source_structure':
        raise ValueError('Testing requires the completed final source structure checkpoint')
    if getattr(config, 'segment_combinations', False) and (
            packet.get('segment_combinations') is not True
            or packet.get('combination_guarded', False) != getattr(config, 'combination_guarded', False)):
        raise ValueError('Testing requires the matching final combination Selector checkpoint')
    if getattr(config, 'delete_stop_safety', False) and (
            packet.get('delete_stop_safety') is not True
            or packet.get('delete_safety_threshold') != config.delete_safety_threshold):
        raise ValueError('Final safety checkpoint must contain its validation-selected threshold')
    model.load_state_dict(packet['state_dict'])
    selector.load_state_dict(packet['selector_state_dict'])
    if getattr(config, 'phenology_cuts', False):
        calendar.prepare(model, panel(config, config.source, splits[config.source]['test']), fit=False)
    _, test_loader = create_evaluation_loaders(config.source, splits, config, config.sample_pixels_val)
    evaluate_structure(model, selector, test_loader, config, config.source, 0, source_calendar=calendar)


def run_structure_uda(config):
    from timematch import train_timematch
    from dataset import create_evaluation_loaders
    from torch.utils.tensorboard import SummaryWriter
    config, splits = prepare(config)
    model, selector = new_models(config)
    initial_path = Path(config.structure_checkpoint)
    initial = torch.load(initial_path, map_location=config.device, weights_only=False)
    required_epochs = getattr(config, 'source_training_epochs', 20)
    if (initial.get('role') != 'source_structure' or initial.get('completed_epochs') != required_epochs
        or initial.get('source_init', 'checkpoint') != ('scratch' if required_epochs == 100 else 'checkpoint')
        or initial.get('classification_path') != 'keep_only_unified'
        or initial.get('selector_protocol', 'legacy') != getattr(config, 'selector_protocol', 'legacy')
        or initial.get('segment_refine', False) != getattr(config, 'segment_refine', False)
        or initial.get('variant') != config.variant or initial.get('source') != config.source
        or initial.get('original_source_checkpoint_sha256') != config.original_source_checkpoint_sha256):
        raise ValueError('UDA requires its own final Source checkpoint with matching route, epochs and protocol')
    if initial_path.name != 'model.pt' or initial_path.parent.name != 'fold_0':
        raise ValueError('Expected structure checkpoint in <finetune>/fold_0/model.pt')
    if getattr(config, 'combination_uda', None) and (
            initial.get('segment_combinations') is not True or initial.get('combination_guarded') is not True
            or initial.get('pelt_penalty') != config.pelt_penalty):
        raise ValueError('Combination UDA requires the final guarded Source checkpoint with matching PELT settings')
    if initial.get('consistency_weight') != getattr(config, 'consistency_weight', None):
        raise ValueError('Source consistency weight does not match the UDA configuration')
    if initial.get('followup_three_loss', False) != getattr(config, 'followup_three_loss', False):
        raise ValueError('The source proposal regularizers must match the selected UDA arm')
    if initial.get('necessity_weight', 0.) != getattr(config, 'necessity_weight', 0.):
        raise ValueError('Source necessity weight does not match the experiment configuration')
    if getattr(config, 'pelt_scan', False) and initial.get('pelt_penalty') != config.pelt_penalty:
        raise ValueError('The PELT scan requires Source and UDA to use the same penalty')
    if (getattr(config, 'sparse_scan_weight', None) is not None or
            getattr(config, 'count_scan_weight', None) is not None) and (
            initial.get('sparse_weight') != config.sparse_weight or initial.get('pelt_penalty') != config.pelt_penalty
            or initial.get('empty_scan_weight', 0.) != getattr(config, 'empty_scan_weight', 0.)):
        raise ValueError('The sparsity weight scan requires Source and UDA to use matching settings')
    from timematch import load_timematch_source_weights
    from utils.combination_shapelet import WHOLE_ROUTES
    shared_init = config.combination_uda in WHOLE_ROUTES or getattr(config, 'followup_shared', False)
    if shared_init and any(key.startswith('adapter.') for key in initial['state_dict']):
        raise ValueError('Shared combination UDA starts with a fresh identity transform')
    load_timematch_source_weights(model, initial['state_dict'], allow_shared_init=shared_init)
    selector.load_state_dict(initial['selector_state_dict'])
    config.weights = str(initial_path.parent.parent)
    config.structure_checkpoint_sha256 = hashlib.sha256(initial_path.read_bytes()).hexdigest()
    # Historical Source training shuffles [source,source], while UDA shuffles
    # [source,target]. Preserve both archived protocols, but evaluate Source only
    # on parcels held out across both stages (Target's test set is unchanged).
    fine_splits = json.loads((initial_path.parent.parent/'split_indices.json').read_text())
    evaluation_splits = deepcopy(splits)
    evaluation_splits[config.source]['test'] &= set(fine_splits[config.source]['test'])
    with (Path(config.output_dir)/'evaluation_split_indices.json').open('w') as stream:
        json.dump({domain: {part: sorted(ids) for part, ids in split.items()}
                   for domain, split in evaluation_splits.items()}, stream)
    config.source_evaluation_protocol = 'intersection of historical Source/fine and UDA held-out test parcels'
    write_resolved(config)
    config._structure_runtime = StructureRuntime(config, selector, splits)
    if (config._structure_runtime.combination_uda in ('baseline', 'event')
            or config._structure_runtime.landmarks is not None):
        config._structure_runtime.validation_loader, _ = create_evaluation_loaders(
            config.target, splits, config, sample_pixels_val=False)
    path = Path(config.fold_dir)/'model.pt'
    writer = SummaryWriter(log_dir=config.tensorboard_log_dir)
    try:
        train_timematch(model, config, writer, None, torch.device(config.device), str(path), 0, splits)
    finally:
        writer.close()
    final = torch.load(path, map_location=config.device, weights_only=False)
    if final.get('role') != 'student' or final.get('completed_epochs') != 20:
        raise ValueError('Final testing requires the completed epoch20 Student')
    model.load_state_dict(final['state_dict'])
    selector.load_state_dict(final['selector_state_dict'])
    with (Path(config.fold_dir)/'tested_checkpoint.json').open('w') as stream:
        json.dump(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            role='student', completed_epochs=20, variant=config.variant,
            structure_initial_sha256=config.structure_checkpoint_sha256,
            original_source_checkpoint_sha256=config.original_source_checkpoint_sha256), stream, indent=2)
    for domain, shift in ((config.source, final['source_to_target_shift']), (config.target, 0)):
        _, test_loader = create_evaluation_loaders(domain, evaluation_splits, config, config.sample_pixels_val)
        evaluate_structure(model, selector, test_loader, config, domain, shift)
    if config._structure_runtime.hierarchy is not None:
        from analysis.shapelet_hierarchy_report import heldout
        heldout(config._structure_runtime.hierarchy, model, selector, splits)
    if config._structure_runtime.whole is not None:
        from analysis.whole_shapelet_report import heldout
        heldout(config._structure_runtime.whole, model, final['target_to_source_shift'])
        if getattr(config, 'whole_rank_experiment', None):
            from analysis.whole_shapelet_rank_experiment import audit, val_domains
            runtime = config._structure_runtime.whole
            audit(runtime, selector, Path(config.fold_dir)/'candidates_after_uda.csv', val_domains(runtime))


@torch.no_grad()
def evaluate_structure(model, selector, loader, config, domain, shift, *, epoch=None, source_calendar=None):
    from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
    seed_all(config.seed+1000)
    model.eval()
    selector.eval()
    evaluated_epoch = config.epochs if epoch is None else epoch
    log = 'STRUCTURE_TEST' if epoch is None else 'STRUCTURE_VAL'
    print(f'{log}_START|variant={config.variant}|domain={domain}|checkpoint_epoch={evaluated_epoch}', flush=True)
    full_rows, keep_rows, labels, statistics = [], [], [], []
    delete_stop = getattr(config, 'delete_stop', False)
    combination_policy = getattr(config, 'combination_uda', None)
    combinations = getattr(config, 'segment_combinations', False) and combination_policy is None
    combination_rows = []
    batch_sizes = []
    policy_totals = dict(eligible=0, unsafe=0, early=0, all_selected=0, separated=0, regions=0,
                         accepted_feasible=0, raw_top1_unsafe=0, gated_top1_unsafe=0,
                         veto_feasible=0, accepted_without_safe=0)
    deletion_study = bool(getattr(config, 'iterative_delete_weight', 0.))
    totals = dict(all_selected=0, regions=0, separated=0, delete_eligible=0, delete_verified=0)
    if deletion_study:
        from utils.segment_iterative_supervision import iterative_supervision
    deletion_study = bool(getattr(config, 'iterative_delete_weight', 0.))
    totals = dict(all_selected=0, regions=0, separated=0, delete_eligible=0, delete_verified=0)
    if deletion_study:
        from utils.segment_iterative_supervision import iterative_supervision
    for index, sample in enumerate(loader):
        pixels, mask, dates, extra = sample_to_device(sample, config.device)
        policy_options = (dict(delete_stop_labels=sample['label'].to(config.device), delete_stop_diagnose=True)
                          if delete_stop else {})
        if combinations:
            policy_options['combination_labels'] = sample['label'].to(config.device)
        if combination_policy:
            policy_options['combination_uda'] = combination_policy
        runtime = getattr(config, '_structure_runtime', None)
        calendar = getattr(runtime, 'calendar', None)
        if calendar is not None and domain == config.target:
            inputs = pixels, mask, dates, extra
            if getattr(runtime, 'followup_calendar', None) is not None:
                policy_options['segments_override'] = calendar.evaluate_segments(inputs, sample['parcel_index'].tolist())
            else:
                policy_options['segments_override'] = calendar.evaluate_segments(inputs)
        if source_calendar is not None:
            policy_options['segments_override'] = source_calendar.labels(
                sample['parcel_index'], sample['positions'], sample['valid_pixels'].bool().any(-1)
            ).to(config.device)
        full, keep, info = structure_forward(model, selector, pixels, mask, dates+shift, extra,
            variant=config.variant, deterministic=True, full_loss=True,
            penalty=config.pelt_penalty, min_size=config.pelt_min_size,
            penalty_mode=config.pelt_penalty_mode, domain='source' if domain == config.source else 'target',
            **policy_options)
        full_rows.append(full.cpu())
        keep_rows.append(keep.cpu())
        labels.extend(sample['label'].tolist())
        statistics.append(structure_statistics(info, include_regions=bool(getattr(config, 'structured_calendar', None))))
        batch_sizes.append(len(sample['label']))
        if combinations:
            combination_rows.append({key: value.cpu() for key, value in info['combination']['diagnostic'].items()})
        if delete_stop:
            for key, value in info['delete_stop'].items():
                policy_totals[key] += value
            policy_totals['all_selected'] += int(info['all_selected'].sum())
            policy_totals['regions'] += int(info['regions'].sum())
            policy_totals['separated'] += int((info['regions'] > 1).sum())
        if deletion_study:
            gate = info['gate'][:, 0].bool()
            starts = gate[:, 0].long() + (gate[:, 1:] & ~gate[:, :-1]).sum(1)
            totals['regions'] += int(starts.sum())
            totals['separated'] += int((starts > 1).sum())
            totals['all_selected'] += int((gate.sum(1) == info['candidate_count']).sum())
            _, signals = iterative_supervision(model, info, dates+shift, sample['label'].to(config.device))
            for key, value in signals.items():
                totals[key] += value
        if deletion_study:
            gate = info['gate'][:, 0].bool()
            starts = gate[:, 0].long() + (gate[:, 1:] & ~gate[:, :-1]).sum(1)
            totals['regions'] += int(starts.sum())
            totals['separated'] += int((starts > 1).sum())
            totals['all_selected'] += int((gate.sum(1) == info['candidate_count']).sum())
            _, signals = iterative_supervision(model, info, dates+shift, sample['label'].to(config.device))
            for key, value in signals.items():
                totals[key] += value
        if index % 10 == 0:
            print(f'{log}_PROGRESS|domain={domain}|batches={index+1}/{len(loader)}', flush=True)
    if not labels:
        raise ValueError('Empty structure final test loader')
    truth = np.asarray(labels)
    arrays = dict(labels=truth, full=torch.cat(full_rows).numpy(), keep=torch.cat(keep_rows).numpy())
    report = dict(domain=domain, variant=config.variant, shift=shift, completed_epochs=evaluated_epoch,
        structure_statistics={key: sum(row[key] for row in statistics)/len(statistics) for key in statistics[0]})
    if source_calendar is not None:
        key = 'structured_calendar' if getattr(config, 'structured_calendar', None) else 'phenology_cuts'
        report[key] = source_calendar.summary['test']
        report['structure_statistics'] = {key: float(np.average([row[key] for row in statistics], weights=batch_sizes))
                                          for key in statistics[0]}
    if combination_policy:
        report['structure_statistics'] = {key: float(np.average([row[key] for row in statistics], weights=batch_sizes))
                                          for key in statistics[0]}
    if combinations:
        from utils.segment_combinations import summarize_diagnostics
        values = {key: torch.cat([row[key] for row in combination_rows]) for key in combination_rows[0]}
        diagnostic = summarize_diagnostics(values)
        report['combination_diagnostic'] = diagnostic
        report['combination_by_class'] = {
            name: summarize_diagnostics({key: tensor[truth == label] for key, tensor in values.items()})
            for label, name in enumerate(config.classes) if (truth == label).any()
        }
        print('COMBINATION_TEST|' + json.dumps(diagnostic), flush=True)
    if delete_stop:
        n = len(truth)
        eligible = policy_totals['eligible']
        diagnostic = dict(samples=n, eligible=eligible, all_selected_rate=policy_totals['all_selected']/n,
                          mean_regions=policy_totals['regions']/n, separated_rate=policy_totals['separated']/n,
                          overdeleted_rate=policy_totals['unsafe']/eligible if eligible else None,
                          premature_stop_rate=policy_totals['early']/eligible if eligible else None)
        if getattr(config, 'delete_stop_safety', False):
            comparable = policy_totals['accepted_feasible']
            diagnostic.update(safety_threshold=config.delete_safety_threshold,
                              comparable_actions=comparable,
                              raw_top1_unsafe_rate=policy_totals['raw_top1_unsafe']/comparable if comparable else None,
                              gated_top1_unsafe_rate=policy_totals['gated_top1_unsafe']/comparable if comparable else None,
                              veto_when_safe_exists=policy_totals['veto_feasible'],
                              accepted_when_no_safe_exists=policy_totals['accepted_without_safe'])
        report['delete_stop_diagnostic'] = diagnostic
        print('DELETE_STOP_TEST|' + json.dumps(diagnostic), flush=True)
    if deletion_study:
        report['selection_diagnostic'] = dict(
            test_parcels=len(truth), all_selected_rate=totals['all_selected']/len(truth),
            mean_regions=totals['regions']/len(truth), separated_rate=totals['separated']/len(truth),
            delete_eligible=totals['delete_eligible'],
            remaining_deletions_per_eligible=(totals['delete_verified']/totals['delete_eligible']
                                              if totals['delete_eligible'] else None))
    if deletion_study:
        report['selection_diagnostic'] = dict(
            test_parcels=len(truth), all_selected_rate=totals['all_selected']/len(truth),
            mean_regions=totals['regions']/len(truth), separated_rate=totals['separated']/len(truth),
            delete_eligible=totals['delete_eligible'],
            remaining_deletions_per_eligible=(totals['delete_verified']/totals['delete_eligible']
                                              if totals['delete_eligible'] else None))
    for name in ('full', 'keep'):
        predictions = arrays[name].argmax(-1)
        text = classification_report(truth, predictions, labels=list(range(config.num_classes)),
                                     target_names=config.classes, zero_division=0)
        report[name] = dict(accuracy=float(accuracy_score(truth, predictions)),
            macro_f1=float(f1_score(truth, predictions, average='macro', zero_division=0)),
            classification_report=classification_report(truth, predictions, labels=list(range(config.num_classes)),
                target_names=config.classes, output_dict=True, zero_division=0),
            confusion_matrix=confusion_matrix(truth, predictions, labels=list(range(config.num_classes))).tolist())
        print(f"{log}|variant={config.variant}|domain={domain}|input={name}|accuracy={report[name]['accuracy']:.6f}|macro_f1={report[name]['macro_f1']:.6f}", flush=True)
        print(text, flush=True)
    prefix = domain.replace('/', '_')
    if epoch is not None:
        with (Path(config.fold_dir)/f'val_epoch{epoch:02d}_{prefix}.json').open('w') as stream:
            json.dump(report, stream, indent=2)
        return report
    with (Path(config.fold_dir)/f'test_{prefix}.json').open('w') as stream:
        json.dump(report, stream, indent=2)
    np.savez_compressed(Path(config.fold_dir)/f'logits_{prefix}.npz', **arrays)
    return report
