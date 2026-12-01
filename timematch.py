from torch.utils.data.sampler import WeightedRandomSampler
import sklearn.metrics
from collections import Counter
from copy import deepcopy
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils import data
from torchvision import transforms
from tqdm import tqdm

from dataset import PixelSetData
from evaluation import validation
from transforms import (
    Normalize,
    RandomSamplePixels,
    RandomSampleTimeSteps,
    ToTensor,
    RandomTemporalShift,
    Identity,
)
from utils.focal_loss import FocalLoss
from utils.head_evidence import (
    SourceEvidenceTracker,
    relative_logit_contributions,
)
from utils.train_utils import (
    AverageMeter,
    cycle,
    progress_bar_disabled,
    to_cuda,
)


def _check_temporal_index_range(model, positions, applied_shift, tag):
    if positions.numel() == 0:
        return

    temporal_encoder = model.temporal_encoder
    min_pos = int(positions.min().item())
    max_pos = int(positions.max().item())
    min_idx = min_pos + applied_shift + temporal_encoder.max_temporal_shift
    max_idx = max_pos + applied_shift + temporal_encoder.max_temporal_shift
    table_size = temporal_encoder.positional_enc.num_embeddings

    if min_idx < 0 or max_idx >= table_size:
        raise ValueError(
            f"{tag} temporal indices out of range: "
            f"positions=[{min_pos}, {max_pos}], shift={applied_shift}, "
            f"embedding_indices=[{min_idx}, {max_idx}], table_size={table_size}. "
            "This usually means an extra temporal shift was applied on top of TimeMatch "
            "alignment or the positional encoding range is inconsistent with the dataset dates."
        )


def load_timematch_source_weights(student, weights, *, allow_shared_init=False):
    if (getattr(student, 'adapter_target_only', False) or allow_shared_init) and not any(
            name.startswith('adapter.') for name in weights):
        adapter_weights = {f'adapter.{name}': value for name, value in student.adapter.state_dict().items()}
        student.load_state_dict({**weights, **adapter_weights})
        return 'uda_identity'
    student.load_state_dict(weights)
    return 'checkpoint' if getattr(student, 'adapter', None) is not None else 'off'


def train_timematch(student, config, writer, val_loader, device, best_model_path, fold_num, splits,
                    *, shapelet_alignment=None, local_edit=None):
    diagnostic = None
    if getattr(config, 'diagnostic_dir', None):
        from utils.timematch_diagnostic import StudentDiagnostic
        diagnostic = StudentDiagnostic(config, splits)
    source_loader, target_loader_no_aug, target_loader = get_data_loaders(splits, config, config.balance_source)

    # Setup model
    pretrained_path = f"{config.weights}/fold_{fold_num}"
    if shapelet_alignment is not None and not getattr(config, 'shapelet_reference_only', False):
        pretrained_path = str(shapelet_alignment.checkpoint.parent)
    pretrained_weights = torch.load(f"{pretrained_path}/model.pt", weights_only=False)["state_dict"]
    from utils.combination_shapelet import WHOLE_ROUTES
    adapter_initialization = load_timematch_source_weights(student, pretrained_weights,
        allow_shared_init=(getattr(config, 'combination_uda', None) in WHOLE_ROUTES
                           or getattr(config, 'followup_shared', False)))
    if getattr(student, 'adapter', None) is not None:
        print(f'UDA_INITIALIZATION|checkpoint={pretrained_path}/model.pt|adapter={adapter_initialization}', flush=True)
    if getattr(student, 'adapter_target_only', False) and not config.domain_specific_bn:
        raise ValueError('Target-only Adapter routing requires separate source and target passes')
    teacher = deepcopy(student)
    student.to(device)
    teacher.to(device)
    imputation = getattr(config, '_imputation_runtime', None)
    structure = getattr(config, '_structure_runtime', None)
    if structure is not None:
        if imputation is not None or not config.domain_specific_bn or getattr(config, 'evidence_mode', 'off') != 'off':
            raise ValueError('Structure UDA requires domain-specific BN without imputation or head evidence')
        structure.attach(student, teacher)
    if imputation is not None:
        if not config.domain_specific_bn or getattr(config, 'evidence_mode', 'off') != 'off':
            raise ValueError('Imputation experiment requires domain-specific BN and evidence_mode=off')
        imputation.attach(student, teacher)

    evidence_mode = getattr(config, "evidence_mode", "off")
    if evidence_mode not in ("off", "positive", "positive_rank"):
        raise ValueError(f"Unknown evidence mode: {evidence_mode}")
    use_evidence = evidence_mode != "off"
    evidence_tracker = None
    evidence_options = {}
    if use_evidence:
        if not hasattr(student, "forward_with_head_evidence"):
            raise ValueError("Head evidence requires the PSE-LTAE model")
        evidence_tracker = SourceEvidenceTracker(
            num_classes=config.num_classes,
            num_heads=student.temporal_encoder.attention_heads.n_head,
            device=device,
            min_count=config.evidence_source_min_count,
            min_positive_rate=config.evidence_source_positive_rate,
            min_source_contribution=config.evidence_source_min_contribution,
            rank_gap=config.evidence_source_rank_gap,
        )
        evidence_options = dict(
            structure=getattr(config, 'evidence_structure', 'interval'),
            intervention=getattr(config, 'evidence_intervention', 'mean'),
            gate=getattr(config, 'evidence_gate', 0.5),
            top_fraction=config.evidence_top_fraction,
            coverage=config.evidence_coverage,
            min_observations=config.evidence_min_observations,
            min_outside=config.evidence_min_outside,
        )

    def student_forward(pixels, valid_pixels, positions, extra, domain='source', applied_shift=0):
        if structure is not None:
            return structure.classification(pixels, valid_pixels, positions, extra, domain, applied_shift), None, None
        if imputation is not None:
            return imputation.classification(pixels, valid_pixels, positions, extra, domain, applied_shift), None, None
        if use_evidence:
            return student.forward_with_head_evidence(
                pixels, valid_pixels, positions, extra, **evidence_options
            )
        if getattr(student, 'adapter_target_only', False):
            return student.forward(pixels, valid_pixels, positions, extra, domain=domain), None, None
        return student.forward(pixels, valid_pixels, positions, extra), None, None

    # Training setup
    global_step, best_f1 = 0, 0
    if config.use_focal_loss:
        criterion = FocalLoss(gamma=config.focal_loss_gamma)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    steps_per_epoch = config.steps_per_epoch

    parameters = student.parameters() if imputation is None else [
        {'params': student.parameters()},
        {'params': imputation.imputer.parameters(), 'lr': config.imputer_lr,
         'weight_decay': config.imputer_weight_decay}]
    if structure is not None and (not structure.combination_uda or structure.train_ranker):
        parameters = [{'params': student.parameters()},
                      {'params': filter(lambda p: p.requires_grad, structure.selector.parameters()),
                       'lr': config.selector_lr}]
    optimizer = torch.optim.Adam(parameters, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs * steps_per_epoch, eta_min=0)

    source_iter = iter(cycle(source_loader))
    target_iter = iter(cycle(target_loader))
    min_shift, max_shift = -config.max_temporal_shift, config.max_temporal_shift
    target_to_source_shift = 0

    # To evaluate how well we estimate class distribution
    log_target_labels = getattr(config, 'log_target_labels', True)
    teacher_keep = structure is not None and getattr(config, 'teacher_keep', False)
    combination_uda = getattr(structure, 'combination_uda', None)
    monitor_pseudo_labels = log_target_labels or teacher_keep or bool(combination_uda)
    if log_target_labels:
        target_labels = target_loader_no_aug.dataset.get_labels()
        actual_class_distr = estimate_class_distribution(target_labels, config.num_classes)

    # estimate an initial guess for shift using Inception Score
    if config.estimate_shift:
        shift_estimator = 'IS' if config.shift_estimator == 'AM' else config.shift_estimator
        target_to_source_shift = estimate_temporal_shift(
            teacher,
            target_loader_no_aug,
            device,
            min_shift=min_shift,
            max_shift=max_shift,
            sample_size=config.sample_size,
            shift_estimator=shift_estimator,
            progress_bar=getattr(config, "progress_bar", "auto"),
            log_target_labels=log_target_labels,
        )
        if target_to_source_shift >= 0:
            min_shift = 0
        else:
            max_shift = 0

        # Use estimated shift to get initial pseudo labels
        pseudo_softmaxes = get_pseudo_labels(
            teacher,
            target_loader_no_aug,
            device,
            target_to_source_shift,
            n=None,
            progress_bar=getattr(config, "progress_bar", "auto"),
        )
        all_pseudo_labels = torch.max(pseudo_softmaxes, dim=1)[1]

    source_to_target_shift = 0
    for epoch in range(config.epochs):
        progress_bar = tqdm(
            range(steps_per_epoch),
            desc=f"TimeMatch Epoch {epoch + 1}/{config.epochs}",
            disable=progress_bar_disabled(
                getattr(config, "progress_bar", "auto")
            ),
        )
        loss_meter = AverageMeter()

        if config.estimate_shift:
            estimated_class_distr = estimate_class_distribution(all_pseudo_labels, config.num_classes)
            if log_target_labels:
                writer.add_scalar("train/kl_d", kl_divergence(actual_class_distr, estimated_class_distr), epoch)
            target_to_source_shift = estimate_temporal_shift(teacher,
                    target_loader_no_aug, device, estimated_class_distr,
                    min_shift=min_shift, max_shift=max_shift, sample_size=config.sample_size,
                    shift_estimator=config.shift_estimator,
                    progress_bar=getattr(config, "progress_bar", "auto"),
                    log_target_labels=log_target_labels)
            if epoch == 0:
                if config.shift_source:
                    source_to_target_shift = -target_to_source_shift
                else:
                    source_to_target_shift = 0
                min_shift, max_shift = min(target_to_source_shift, 0), max(0, target_to_source_shift)
            writer.add_scalar("train/temporal_shift", target_to_source_shift, epoch)

        if diagnostic is not None and epoch == 0:
            diagnostic.capture(0, student, source_to_target_shift, target_to_source_shift)
        if combination_uda and epoch == 0:
            structure.capture(0)

        student.train()
        teacher.eval()  # don't update BN or use dropout for teacher
        if structure is not None:
            structure.begin_epoch(epoch)
        if local_edit is not None:
            local_edit.begin_epoch(epoch, teacher, device)
        if shapelet_alignment is not None:
            shapelet_alignment.begin_epoch(epoch, teacher)
        if imputation is not None:
            imputation.target_probe_shift = target_to_source_shift

        all_labels, all_pseudo_labels, all_pseudo_mask = [], [], []
        for step in progress_bar:
            sample_source, (sample_target_weak, sample_target_strong) = next(source_iter), next(target_iter)

            # Get pseudo labels from teacher
            pixels_t_weak, mask_t_weak, position_t_weak, extra_t_weak = to_cuda(sample_target_weak, device)
            with torch.no_grad():
                shifted_weak_dates = position_t_weak + target_to_source_shift
                if teacher_keep:
                    teacher_logits, teacher_stats = structure.teacher_classification(
                        pixels_t_weak, mask_t_weak, shifted_weak_dates, extra_t_weak)
                elif local_edit is None:
                    teacher_logits = teacher.forward(pixels_t_weak, mask_t_weak, shifted_weak_dates, extra_t_weak)
                else:
                    weak_features = teacher.spatial_encoder(pixels_t_weak, mask_t_weak, extra_t_weak)
                    teacher_logits = teacher.decoder(teacher.temporal_encoder(weak_features, shifted_weak_dates))
                teacher_preds = F.softmax(teacher_logits, dim=1)
            pseudo_conf, pseudo_targets = torch.max(teacher_preds, dim=1)
            pseudo_mask = pseudo_conf > config.pseudo_threshold
            if structure is not None and structure.target_truth:
                pseudo_targets = sample_target_weak['label'].to(device)
                pseudo_mask = torch.ones_like(pseudo_mask)
            num_pseudo = int(pseudo_mask.sum().item())
            if imputation is not None:
                imputation.statistics = {}
            if structure is not None:
                structure.reset_step()
                if teacher_keep:
                    structure.statistics.update({'teacher/'+k: v for k, v in teacher_stats.items()})

            # Update student on shifted source data and pseudo-labeled target data
            pixels_s, mask_s, position_s, extra_s = to_cuda(sample_source, device)
            source_labels = sample_source['label'].cuda(device, non_blocking=True)
            pixels_t, mask_t, position_t, extra_t = to_cuda(sample_target_strong, device)
            calendar = getattr(structure, 'calendar', None)
            landmarks = getattr(structure, 'landmarks', None)
            view_rank = getattr(structure, 'view_rank', None)
            if calendar is not None or landmarks is not None or view_rank is not None:
                weak_inputs = (pixels_t_weak, mask_t_weak, position_t_weak, extra_t_weak)
                strong_inputs = (pixels_t, mask_t, position_t, extra_t)
            if calendar is not None:
                calendar.prepare_target(weak_inputs, strong_inputs, sample_target_weak['parcel_index'].tolist(),
                                         pseudo_mask)
            if landmarks is not None:
                landmarks.prepare_target(sample_target_weak['parcel_index'].tolist())
            logits_target = None
            evidence_source_logits = None
            evidence_target_logits = None
            target_head_valid = None
            loss_target = 0.0
            if config.domain_specific_bn:
                _check_temporal_index_range(student, position_s, source_to_target_shift, "source")
                logits_source, evidence_source_logits, source_head_valid = student_forward(
                    pixels_s, mask_s, position_s + source_to_target_shift, extra_s,
                    applied_shift=source_to_target_shift
                )
                if num_pseudo >= 2:  # at least 2 examples required for BN
                    _check_temporal_index_range(student, position_t[pseudo_mask], 0, "target")
                    if local_edit is None:
                        logits_target, evidence_target_logits, target_head_valid = student_forward(
                            pixels_t[pseudo_mask], mask_t[pseudo_mask],
                            position_t[pseudo_mask], extra_t[pseudo_mask], domain='target'
                        )
                    else:
                        dates = position_t[pseudo_mask]
                        features = student.spatial_encoder(pixels_t[pseudo_mask], mask_t[pseudo_mask],
                                                           extra_t[pseudo_mask])
                        runner_up = teacher_preds[pseudo_mask].topk(2, dim=1).indices[:, 1]
                        top2 = torch.stack((pseudo_targets[pseudo_mask], runner_up), dim=1)
                        delta, applied = local_edit.delta(features, dates, weak_features[pseudo_mask],
                                                          position_t_weak[pseudo_mask], top2,
                                                          target_to_source_shift)
                        logits_target = student.decoder(student.temporal_encoder(features + delta, dates))
                        local_edit.record_target_loss(logits_target, pseudo_targets[pseudo_mask], applied, criterion)
            else:
                _check_temporal_index_range(student, position_s, source_to_target_shift, "source")
                if num_pseudo > 0:
                    selected_pixels_t = pixels_t[pseudo_mask]
                    selected_mask_t = mask_t[pseudo_mask]
                    selected_position_t = position_t[pseudo_mask]
                    selected_extra_t = extra_t[pseudo_mask]

                    _check_temporal_index_range(student, selected_position_t, 0, "target")

                    pixels = torch.cat([pixels_s, selected_pixels_t], dim=0)
                    mask = torch.cat([mask_s, selected_mask_t], dim=0)
                    position = torch.cat(
                        [position_s + source_to_target_shift, selected_position_t],
                        dim=0,
                    )
                    extra = torch.cat([extra_s, selected_extra_t], dim=0)

                    logits, evidence_logits, head_valid = student_forward(
                        pixels, mask, position, extra
                    )
                    source_batch_size = pixels_s.shape[0]
                    logits_source = logits[:source_batch_size]
                    logits_target = logits[source_batch_size:]
                    if use_evidence:
                        evidence_source_logits = evidence_logits[:source_batch_size]
                        evidence_target_logits = evidence_logits[source_batch_size:]
                        source_head_valid = head_valid[:source_batch_size]
                        target_head_valid = head_valid[source_batch_size:]
                else:
                    logits_source, evidence_source_logits, source_head_valid = student_forward(
                        pixels_s,
                        mask_s,
                        position_s + source_to_target_shift,
                        extra_s,
                    )
                    logits_target = None

            loss_source = criterion(logits_source, source_labels)
            if structure is not None:
                loss_source = structure.source_loss(criterion, source_labels)
            if logits_target is not None:
                loss_target = criterion(logits_target, pseudo_targets[pseudo_mask])
            loss = loss_source + config.trade_off * loss_target
            if shapelet_alignment is not None and step % shapelet_alignment.step_interval == 0:
                loss = loss + shapelet_alignment.weight * shapelet_alignment.loss(
                    student, teacher, (pixels_t_weak, mask_t_weak, position_t_weak, extra_t_weak),
                    pseudo_targets, pseudo_mask, target_to_source_shift)
            if structure is not None:
                loss = loss + structure.sparse_loss()
                if structure.alignment is not None:
                    selected_extra = extra_t[pseudo_mask] if extra_t is not None else None
                    loss = loss + structure.combination_loss(
                        step, (pixels_t[pseudo_mask], mask_t[pseudo_mask], position_t[pseudo_mask], selected_extra),
                        pseudo_targets[pseudo_mask], teacher_preds[pseudo_mask], target_to_source_shift)
                if structure.calendar_alignment is not None:
                    auxiliary = calendar.loss(student, teacher, structure.target_info, logits_target,
                        weak_inputs, strong_inputs, pseudo_mask, teacher_preds, target_to_source_shift,
                        sample_target_weak['label'], step)
                    loss = loss + auxiliary
                    name = 'whole_shapelet_aux' if structure.whole is not None else 'hierarchy_aux'
                    structure.statistics[name] = float(auxiliary.detach())
                    if structure.whole_train_ranker:
                        from utils.whole_shapelet_rank import RANK_WEIGHT
                        rank_source, rank_target = calendar.rank_supervision(weak_inputs, strong_inputs,
                            pseudo_targets, pseudo_mask, sample_target_weak['label'], step)
                        loss = loss + RANK_WEIGHT * (rank_source + rank_target)
                        structure.statistics['rank_source'] = float(rank_source.detach())
                        structure.statistics['rank_target'] = float(rank_target.detach())
                if landmarks is not None:
                    auxiliary = landmarks.loss(student, weak_inputs, strong_inputs, pseudo_mask, pseudo_targets,
                        teacher_preds, structure.target_info, target_to_source_shift, sample_target_weak['label'], step)
                    loss = loss + auxiliary
                    structure.statistics['landmark_aux'] = float(auxiliary.detach())
                if view_rank is not None:
                    source_inputs = pixels_s, mask_s, position_s + source_to_target_shift, extra_s
                    auxiliary = view_rank.loss(teacher, structure.source_info, structure.target_info,
                        source_inputs, weak_inputs, strong_inputs, pseudo_mask, source_labels, pseudo_targets,
                        sample_target_weak['label'], target_to_source_shift, step)
                    loss = loss + auxiliary
                    structure.statistics['view_rank_aux'] = float(auxiliary.detach())
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite structure TimeMatch loss')
                structure.record_step(loss_source, loss_target, pseudo_conf, pseudo_mask)
            if imputation is not None:
                recovery_source = imputation.recovery(sample_source, 'source', source_to_target_shift, device)
                recovery_target = imputation.recovery(sample_target_strong, 'target', 0, device)
                loss = loss + config.reconstruction_weight*(recovery_source+recovery_target)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite imputed TimeMatch loss')
                imputation.record_step(loss_source, loss_target, pseudo_conf, pseudo_mask)

            if use_evidence:
                source_contributions = relative_logit_contributions(
                    evidence_source_logits, source_labels
                )
                # Freeze source class-head roles once transfer begins. The
                # target loss cannot redefine what counts as source evidence.
                if global_step < config.evidence_warmup_steps:
                    evidence_tracker.update(
                        source_labels, source_contributions, source_head_valid
                    )
                positive_loss = loss.new_zeros(())
                ranking_loss = loss.new_zeros(())
                active_heads = 0
                if (evidence_target_logits is not None
                        and global_step >= config.evidence_warmup_steps):
                    target_contributions = relative_logit_contributions(
                        evidence_target_logits, pseudo_targets[pseudo_mask]
                    )
                    positive_loss, ranking_loss, active_heads = evidence_tracker.losses(
                        target_contributions, target_head_valid,
                        pseudo_targets[pseudo_mask], pseudo_conf[pseudo_mask],
                        positive_margin=config.evidence_positive_margin,
                        ranking_margin=config.evidence_ranking_margin,
                    )
                    loss = loss + config.evidence_positive_weight * positive_loss
                    if evidence_mode == "positive_rank":
                        loss = loss + config.evidence_rank_weight * ranking_loss

            # compute loss and backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            update_ema_variables(student, teacher, config.ema_decay)
            if teacher_keep:
                structure.update_teacher_selector(config.ema_decay)

            # Metrics
            loss_meter.update(loss.item())
            progress_bar.set_postfix(loss=f"{loss_meter.avg:.3f}")
            if monitor_pseudo_labels:
                all_labels.extend(sample_target_weak['label'].tolist())
            all_pseudo_labels.extend(pseudo_targets.tolist())
            all_pseudo_mask.extend(pseudo_mask.tolist())

            if step % config.log_step == 0:
                writer.add_scalar("train/loss", loss_meter.val, global_step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("train/target_updates", len(torch.nonzero(pseudo_mask)), global_step)
                if structure is not None:
                    for key, value in structure.statistics.items():
                        writer.add_scalar('structure/'+key, value, global_step)
                if imputation is not None:
                    writer.add_scalar('imputation/source_classification', float(loss_source.detach()), global_step)
                    writer.add_scalar('imputation/target_classification', float(loss_target), global_step)
                    for key, value in imputation.statistics.items():
                        writer.add_scalar('imputation/'+key, value, global_step)
                if use_evidence:
                    writer.add_scalar("evidence/positive_loss", positive_loss.item(), global_step)
                    writer.add_scalar("evidence/ranking_loss", ranking_loss.item(), global_step)
                    writer.add_scalar("evidence/active_target_heads", active_heads, global_step)
                    _, reliable_heads = evidence_tracker.source_roles()
                    writer.add_scalar("evidence/source_class_heads", reliable_heads.sum().item(), global_step)

            global_step += 1

        progress_bar.close()

        # Evaluate pseudo labels
        all_labels, all_pseudo_labels, all_pseudo_mask = np.array(all_labels), np.array(all_pseudo_labels), np.array(all_pseudo_mask)
        pseudo_count = all_pseudo_mask.sum()
        if monitor_pseudo_labels:
            conf_pseudo_f1 = sklearn.metrics.f1_score(all_labels[all_pseudo_mask], all_pseudo_labels[all_pseudo_mask], average='macro', zero_division=0)
            print(f"Teacher pseudo label F1 {conf_pseudo_f1:.3f} (n={pseudo_count})")
            writer.add_scalar("train/pseudo_f1", conf_pseudo_f1, epoch)
            writer.add_scalar("train/pseudo_count", pseudo_count, epoch)
            writer.add_scalar("train/pseudo_f1", conf_pseudo_f1, epoch)
        else:
            print(f'Teacher confident pseudo labels n={pseudo_count} (true-label monitoring disabled)')
        if teacher_keep:
            pseudo_correct = int((all_labels[all_pseudo_mask] == all_pseudo_labels[all_pseudo_mask]).sum())
            print(f'TEACHER_KEEP_PSEUDO|epoch={epoch+1}|accepted={pseudo_count}|total={len(all_pseudo_mask)}'
                  f'|correct={pseudo_correct}|accuracy={pseudo_correct/max(1, pseudo_count):.6f}', flush=True)
        if combination_uda:
            by_class = {}
            for label, name in enumerate(config.classes):
                current = all_labels == label
                accepted = current & all_pseudo_mask
                by_class[name] = dict(total=int(current.sum()), accepted=int(accepted.sum()),
                                     correct=int((accepted & (all_pseudo_labels == label)).sum()))
            print('COMBINATION_UDA_PSEUDO|' + json.dumps(dict(epoch=epoch+1, total=len(all_pseudo_mask),
                accepted=int(pseudo_count), macro_f1=float(conf_pseudo_f1), by_class=by_class)), flush=True)
        writer.add_scalar("train/pseudo_count", pseudo_count, epoch)
        if local_edit is not None:
            local_edit.end_epoch(epoch+1, target_to_source_shift)
        if structure is not None:
            structure.end_epoch(epoch+1, target_to_source_shift)
        if imputation is not None:
            imputation.end_epoch(epoch+1, target_to_source_shift)
        if shapelet_alignment is not None:
            final_teacher = teacher if epoch+1 == config.epochs else None
            shapelet_alignment.end_epoch(epoch+1, target_to_source_shift, final_teacher)

        if config.run_validation:
            if config.output_student:
                student.eval()
                best_f1 = validation(best_f1, None, config, criterion, device, epoch, student, val_loader, writer)
            else:
                teacher.eval()
                best_f1 = validation(best_f1, None, config, criterion, device, epoch, teacher, val_loader, writer)

        if diagnostic is not None:
            diagnostic.capture(epoch + 1, student, source_to_target_shift, target_to_source_shift)
        if combination_uda:
            structure.capture(epoch + 1)

    # Always export the final model; validation never selects the test weights.
    if config.output_student:
        packet = {'state_dict': student.state_dict(), 'role': 'student', 'completed_epochs': config.epochs}
        if getattr(student, 'adapter', None) is not None:
            packet.update(adapter_target_only=student.adapter_target_only,
                          source_to_target_shift=source_to_target_shift,
                          target_to_source_shift=target_to_source_shift)
        if structure is not None:
            packet.update(selector_state_dict=structure.selector.state_dict(),
                          source_to_target_shift=source_to_target_shift,
                          target_to_source_shift=target_to_source_shift, variant=config.variant,
                          structure_initial_sha256=config.structure_checkpoint_sha256,
                          original_source_checkpoint_sha256=config.original_source_checkpoint_sha256)
            if teacher_keep:
                packet['teacher_selector_state_dict'] = structure.teacher_selector.state_dict()
        if imputation is not None:
            packet.update(imputer_state_dict=imputation.imputer.state_dict(),
                          source_to_target_shift=source_to_target_shift,
                          target_to_source_shift=target_to_source_shift,
                          imputer_initial_sha256=config.imputer_checkpoint_sha256,
                          source_checkpoint_sha256=config.source_checkpoint_sha256, variant=config.variant)
        torch.save(packet, best_model_path)
    else:
        torch.save({'state_dict': teacher.state_dict()}, best_model_path)

def estimate_class_distribution(labels, num_classes):
    return np.bincount(labels, minlength=num_classes) / len(labels)

def kl_divergence(actual, estimated):
    return np.sum(actual * (np.log(actual + 1e-5) - np.log(estimated + 1e-5)))

@torch.no_grad()
def update_ema_variables(model, ema, decay=0.99):
    for ema_v, model_v in zip(ema.state_dict().values(), model.state_dict().values()):
        ema_v.copy_(decay * ema_v + (1. - decay) * model_v)


def get_data_loaders(splits, config, balance_source=True):
    weak_aug = transforms.Compose([
        RandomSamplePixels(config.num_pixels),
        Normalize(),
        ToTensor(),
    ])

    strong_aug = transforms.Compose([
            RandomSamplePixels(config.num_pixels),
            RandomSampleTimeSteps(config.seq_length),
            RandomTemporalShift(
                max_shift=config.max_shift_aug,
                p=config.shift_aug_p,
            ) if config.with_shift_aug else Identity(),
            Normalize(),
            ToTensor(),
    ])

    source_dataset = PixelSetData(config.data_root, config.source,
            config.classes, strong_aug,
            indices=splits[config.source]['train'],
            closed_set=config.closed_set,
            combine_spring_and_winter=config.combine_spring_and_winter,)

    if balance_source:
        source_labels = source_dataset.get_labels()
        freq = Counter(source_labels)
        class_weight = {x: 1.0 / freq[x] for x in freq}
        source_weights = [class_weight[x] for x in source_labels]
        sampler = WeightedRandomSampler(source_weights, len(source_labels))
        print("using balanced loader for source")
        source_loader = data.DataLoader(
            source_dataset,
            num_workers=config.num_workers,
            pin_memory=True,
            sampler=sampler,
            batch_size=config.batch_size,
            drop_last=True,
        )
    else:
        source_loader = data.DataLoader(
            source_dataset,
            num_workers=config.num_workers,
            pin_memory=True,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=True,
        )

    target_dataset = PixelSetData(config.data_root, config.target,
            config.classes, None,
            indices=splits[config.target]['train'],
            closed_set=config.closed_set,
            combine_spring_and_winter=config.combine_spring_and_winter)

    strong_dataset = deepcopy(target_dataset)
    strong_dataset.transform = strong_aug
    weak_dataset = deepcopy(target_dataset)
    weak_dataset.transform = weak_aug
    target_dataset_weak_strong = TupleDataset(weak_dataset, strong_dataset)

    no_aug_dataset = deepcopy(target_dataset)
    no_aug_dataset.transform = weak_aug
    # For shift estimation
    target_loader_no_aug = data.DataLoader(
        no_aug_dataset,
        num_workers=config.num_workers,
        batch_size=config.batch_size,
        shuffle=True,
    )

    # For mean teacher training
    generator = None
    if getattr(config, 'followup_landmark', None):
        generator = torch.Generator().manual_seed(config.seed)
    target_loader_weak_strong = data.DataLoader(
        target_dataset_weak_strong,
        num_workers=config.num_workers,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
        generator=generator,
    )

    print(f'size of source dataset: {len(source_dataset)} ({len(source_loader)} batches)')
    print(f'size of target dataset: {len(target_dataset)} ({len(target_loader_weak_strong)} batches)')

    return source_loader, target_loader_no_aug, target_loader_weak_strong


class TupleDataset(data.Dataset):
    def __init__(self, dataset1, dataset2):
        super().__init__()
        self.weak = dataset1
        self.strong = dataset2
        assert len(dataset1) == len(dataset2)
        self.len = len(dataset1)

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        return (self.weak[index], self.strong[index])


@torch.no_grad()
def estimate_temporal_shift(
    model,
    target_loader,
    device,
    class_distribution=None,
    min_shift=-60,
    max_shift=60,
    sample_size=100,
    shift_estimator='IS',
    progress_bar='auto',
    log_target_labels=True,
):
    if shift_estimator == 'ACC' and not log_target_labels:
        raise ValueError('ACC shift estimation requires true target labels')
    shifts = list(range(min_shift, max_shift + 1))
    model.eval()
    if sample_size is None:
        sample_size = len(target_loader)

    target_iter = iter(target_loader)
    shift_softmaxes, labels = [], []
    for _ in tqdm(
        range(sample_size),
        desc=f'Estimating shift between [{min_shift}, {max_shift}]',
        disable=progress_bar_disabled(progress_bar),
    ):
        sample = next(target_iter)
        if log_target_labels:
            labels.extend(sample['label'].tolist())
        pixels, valid_pixels, positions, extra = to_cuda(sample, device)
        spatial_feats = model.spatial_encoder.forward(pixels, valid_pixels, extra)
        if getattr(model, 'adapter', None) is not None:
            # The Adapter depends on relative dates, so a uniform shift can be
            # applied after computing its output once for all candidates.
            spatial_feats = model.adapt_features(spatial_feats, positions, domain='target')
        shift_logits = torch.stack([model.decoder(model.temporal_encoder(spatial_feats, positions + shift)) for shift in shifts], dim=1)
        shift_probs = F.softmax(shift_logits, dim=2)
        shift_softmaxes.append(shift_probs)
    shift_softmaxes = torch.cat(shift_softmaxes).cpu().numpy()  # (N, n_shifts, n_classes)
    shift_predictions = np.argmax(shift_softmaxes, axis=2)  # (N, n_shifts)
    if log_target_labels:
        labels = np.array(labels)
        shift_acc_scores = [(labels == predictions).mean() for predictions in np.moveaxis(shift_predictions, 0, 1)]
        print(f"Most accurate shift {shifts[np.argmax(shift_acc_scores)]} with {np.max(shift_acc_scores):.3f}")

    p_yx = shift_softmaxes # (N, n_shifts, n_classes)
    p_y = shift_softmaxes.mean(axis=0)  # (n_shifts, n_classes)


    if shift_estimator == 'IS':
        inception_score = np.mean(np.sum(p_yx * (np.log(p_yx + 1e-5) - np.log(p_y[np.newaxis] + 1e-5)), axis=2), axis=0)  # (n_shifts)

        shift_indices_ranked = np.argsort(inception_score)[::-1]  # max is best
        best_shift_idx = shift_indices_ranked[0]
        best_shift = shifts[best_shift_idx]
        detail = f" with accuracy {shift_acc_scores[best_shift_idx]:.3f}" if log_target_labels else ''
        print(f"Best Inception Score shift {best_shift}{detail}")
        return best_shift

    elif shift_estimator == 'ENT':
        entropy_score = -np.mean(np.sum(p_yx * np.log(p_yx + 1e-5), axis=2), axis=0)  # (n_shifts)
        shift_indices_ranked = np.argsort(entropy_score)  # min is best
        best_shift_idx = shift_indices_ranked[0]
        best_shift = shifts[best_shift_idx]
        detail = f" with accuracy {shift_acc_scores[best_shift_idx]:.3f}" if log_target_labels else ''
        print(f"Best Entropy Score shift {best_shift}{detail}")
        return best_shift

    elif shift_estimator == 'AM':
        assert class_distribution is not None, 'Target class distribution required to compute AM score'

        # estimate class distribution
        one_hot_p_y = np.zeros_like(p_y)
        for i in range(len(shifts)):
            one_hot = np.zeros((shift_softmaxes.shape[0], shift_softmaxes.shape[-1]))  # (n, classes)
            one_hot[np.arange(one_hot.shape[0]), shift_predictions[:, i]] = 1
            one_hot_p_y[i] = one_hot.mean(axis=0)

        c_train = class_distribution
        # kl_d = np.sum(c_train * (np.log(c_train + 1e-5) - np.log(p_y + 1e-5)), axis=1) # soft class distr
        kl_d = np.sum(c_train * (np.log(c_train + 1e-5) - np.log(one_hot_p_y + 1e-5)), axis=1)
        entropy = np.mean(np.sum(-p_yx * np.log(p_yx + 1e-5), axis=2), axis=0)
        am = kl_d + entropy
        shift_indices_ranked = np.argsort(am)  # min is best
        best_shift_idx = shift_indices_ranked[0]
        best_shift = shifts[best_shift_idx]
        detail = f" with accuracy {shift_acc_scores[best_shift_idx]:.3f}" if log_target_labels else ''
        print(f"Best AM Score shift {best_shift}{detail}")

        return best_shift
    elif shift_estimator == 'ACC':  # for upperbound comparison
        shift_indices_ranked = np.argsort(shift_acc_scores)[::-1]  # max is best
        return shifts[np.argmax(shift_acc_scores)]
    else:
        raise NotImplementedError




@torch.no_grad()
def get_pseudo_labels(
    model,
    data_loader,
    device,
    best_shift,
    n=500,
    progress_bar='auto',
):
    model.eval()
    pseudo_softmaxes = []
    indices = []
    for i, sample in enumerate(
        tqdm(
            data_loader,
            desc="Computing pseudo labels",
            disable=progress_bar_disabled(progress_bar),
        )
    ):
        if n is not None and i == n:
            break
        indices.extend(sample["index"].tolist())

        pixels, valid_pixels, positions, extra = to_cuda(sample, device)
        logits = model.forward(pixels, valid_pixels, positions + best_shift, extra)
        probs = F.softmax(logits, dim=1).cpu()
        pseudo_softmaxes.extend(probs.tolist())

    indices = torch.as_tensor(indices)
    pseudo_softmaxes = torch.as_tensor(pseudo_softmaxes)
    pseudo_softmaxes = pseudo_softmaxes[torch.argsort(indices)]

    return pseudo_softmaxes
