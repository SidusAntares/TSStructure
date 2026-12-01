"""Isolated source-only structure finetuning and segment-selected TimeMatch UDA."""
import argparse
import hashlib
import json
import math
from pathlib import Path

TILES = ('austria/33UVP/2017', 'france/30TXT/2017',
         'france/31TCJ/2017', 'denmark/32VNH/2017')


def boolean(value):
    if value.lower() in ('true', '1', 'yes'):
        return True
    if value.lower() in ('false', '0', 'no'):
        return False
    raise argparse.ArgumentTypeError('expected true or false')


def build_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('finetune', 'joint_source', 'uda'))
    parser.add_argument('--teacher_keep', action='store_true',
                        help='Use deterministic EMA Selector for UDA teacher pseudo labels; shift estimation stays Full')
    parser.add_argument('--source_training_epochs', type=int, choices=(20, 100), default=20)
    parser.add_argument('--variant', required=True, choices=('inshape', 'attention', 'attention_shared'))
    parser.add_argument('--source', required=True, choices=TILES)
    parser.add_argument('--target', required=True, choices=TILES)
    parser.add_argument('--weights', required=True, help='Historical Original Source leaf containing fold_0/model.pt')
    parser.add_argument('--structure_checkpoint', help='Own variant/task finetune/fold_0/model.pt, required for UDA')
    parser.add_argument('--finetune_ltae_only', action='store_true',
                        help='Train LTAE and Selector while freezing PSE and classifier')
    parser.add_argument('--finetune_freeze', choices=('pse', 'classifier'),
                        help='Freeze just one module during source structure finetuning')
    parser.add_argument('--segment_context', action='store_true',
                        help='Apply one self-attention layer across candidate segment embeddings')
    parser.add_argument('--segment_refine', action='store_true',
                        help='Use class-guided calendar boundaries during source finetuning')
    parser.add_argument('--phenology_cuts', action='store_true',
                        help='Use full-observation NDVI role boundaries and source crop priors during finetuning')
    parser.add_argument('--structured_calendar', help='Fixed epoch-10 network date cuts for Source finetuning')
    parser.add_argument('--structured_pelt', action='store_true',
                        help='Include RBF-PELT additions inside network rise and fall phases')
    parser.add_argument('--refinement_rounds', type=int, default=0,
                        help='Number of alternating Split and Merge rounds in Source finetuning')
    parser.add_argument('--refinement_adapt_epochs', type=int, default=None,
                        help='Epochs of Source training after each Split and after each Merge')
    parser.add_argument('--shapelet_guided_merge', action='store_true')
    parser.add_argument('--temporal_adapter', action='store_true')
    parser.add_argument('--global_shapelets', action='store_true',
                        help='Share Shapelet medoids across source classes and match with class-specific calendar modes')
    parser.add_argument('--refinement_warmup_epochs', type=int)
    parser.add_argument('--refinement_split_epochs', type=int)
    parser.add_argument('--refinement_merge_epochs', type=int)
    options = dict(top_k=2, dtw_limit=1., min_support=.20, reference_per_class=128, split_budget=2,
                   boundary_slack=7, merge_max_points=24, merge_max_span=90, merge_max_gap=24,
                   merge_coverage_cost=.10, merge_tolerance=.01)
    parser.add_argument('--refinement_guided_merge_min_segments', type=int, choices=(2, 3))
    parser.add_argument('--refinement_protect_shapelet_boundaries', action='store_true')
    for name, value in options.items():
        parser.add_argument('--refinement_'+name, type=type(value), default=None)
    parser.add_argument('--output_dir', required=True, help='Exact new stage leaf; existing directories are refused')
    parser.add_argument('--experiment_name')
    parser.add_argument('--tensorboard_log_dir')
    parser.add_argument('--data_root', default='/data/user/dataset/timematch_data')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--model', choices=('pseltae',), default='pseltae')
    parser.add_argument('--progress_bar', choices=('auto', 'on', 'off'), default='off')
    integers = dict(seed=1, num_workers=8, epochs=20, steps_per_epoch=500, batch_size=128,
        seq_length=30, num_pixels=64, input_dim=10, num_folds=1, num_blocks=100,
        log_step=10, max_shift_aug=60, sample_size=100, max_temporal_shift=60,
        pelt_min_size=3, selector_width=64, selector_heads=4, selector_layers=1)
    floats = dict(lr=1e-4, weight_decay=1e-4, selector_lr=1e-4, keep_weight=1.,
        sparse_weight=.01, pelt_penalty=.8, reinmax_tau=1., selector_dropout=0., focal_loss_gamma=1.,
        val_ratio=.1, test_ratio=.2, shift_aug_p=1., pseudo_threshold=.9,
        ema_decay=.9999, trade_off=2.)
    booleans = dict(closed_set=True, sample_pixels_val=True, combine_spring_and_winter=False,
        with_extra=False, with_shift_aug=False, balance_source=True, use_focal_loss=True,
        estimate_shift=True, shift_source=True, domain_specific_bn=True, run_validation=False,
        log_target_labels=False, strict_final_student=True, output_student=True)
    for name, value in integers.items():
        parser.add_argument('--' + name, type=int, default=value)
    for name, value in floats.items():
        parser.add_argument('--' + name, type=float, default=value)
    for name, value in booleans.items():
        parser.add_argument('--' + name, type=boolean, default=value)
    parser.add_argument('--shift_estimator', choices=('AM',), default='AM')
    parser.add_argument('--evidence_mode', choices=('off',), default='off')
    parser.add_argument('--pelt_penalty_mode', choices=('absolute',), default='absolute')
    scan_options = parser.add_mutually_exclusive_group()
    scan_options.add_argument('--pelt_scan', action='store_true', help='Vary only the PELT penalty for AT1→DK1')
    scan_options.add_argument('--sparse_scan_weight', type=float,
                              help='Set only the Selector coverage weight for AT1→DK1')
    scan_options.add_argument('--count_scan_weight', type=float,
                              help='Use an expected selected-segment count penalty with this weight for AT1→DK1')
    parser.add_argument('--empty_scan_weight', type=float, default=0.,
                        help='Penalize the probability of selecting no segments in a count scan')
    parser.add_argument('--consistency_weight', type=float, default=None,
                        help='Source finetune same-class Selector consistency weight (zero runs the control)')
    parser.add_argument('--necessity_weight', type=float, default=0.,
                        help='Source finetune leave-one-segment-out Selector supervision weight')
    parser.add_argument('--iterative_delete_weight', type=float, default=0.)
    parser.add_argument('--delete_stop', action='store_true')
    parser.add_argument('--delete_stop_safety', action='store_true')
    parser.add_argument('--segment_combinations', action='store_true',
                        help='Fit bounded full-mask proposals and a shared ranker on the source domain')
    parser.add_argument('--combination_guarded', action='store_true',
                        help='Keep a broad proposal and an explicit separated option within the bounded pool')
    from utils.combination_shapelet import HIERARCHY_ROUTES, SHAPELET_ROUTES, WHOLE_ROUTES
    parser.add_argument('--combination_uda', choices=('baseline', 'event', *SHAPELET_ROUTES),
                        help='Run Keep UDA with a frozen guarded Selector and an optional equal-budget event mask')
    parser.add_argument('--hierarchy_prior', help='Source-only prototype validation artifacts for the hierarchy pilot')
    parser.add_argument('--whole_prior', help='Source fit and validation panel for whole-combination retrieval')
    parser.add_argument('--whole_rank_experiment', choices=('prepare', 'baseline', 'source', 'uda', 'both'))
    parser.add_argument('--whole_rank_bundle', help='Frozen prototype bank, source ranker and labelled replay from preparation')
    parser.add_argument('--whole_rank_initial_shift', type=int, help='Archived initial target-to-source shift for the paired audit')
    parser.add_argument('--followup_three_loss', action='store_true',
                        help='Add the fixed Count, Empty and Consistency losses to guarded source proposals')
    parser.add_argument('--followup_cuts', choices=('view', 'fixed_sample', 'full', 'consensus'),
                        help='Target PELT policy with a common frozen source encoder')
    parser.add_argument('--followup_shared', action='store_true',
                        help='Use the same identity-initialized temporal layer on both domains')
    parser.add_argument('--followup_rank', action='store_true',
                        help='Train only the combination ranker with view-stability supervision in UDA')
    parser.add_argument('--followup_landmark', choices=('control', 'peak', 'valley', 'change', 'peak_valley'))
    parser.add_argument('--followup_landmark_bank', help='Frozen source and target landmark references')
    parser.add_argument('--dry_run', action='store_true')
    cfg = parser.parse_args(argv)
    if cfg.teacher_keep and (cfg.stage != 'uda' or cfg.variant != 'inshape'
                             or (cfg.source_training_epochs != 100 and not cfg.combination_uda)
                             or not cfg.closed_set):
        parser.error('--teacher_keep requires closed-set joint Source INSHAPE or guarded combination UDA')
    overrides = {}
    for name, default in options.items():
        value = vars(cfg).pop('refinement_'+name)
        if value is not None:
            overrides[name] = value
    if cfg.refinement_adapt_epochs is None:
        cfg.refinement_adapt_epochs = 3 if cfg.shapelet_guided_merge else 5
    min_segments = vars(cfg).pop('refinement_guided_merge_min_segments')
    protect_boundaries = vars(cfg).pop('refinement_protect_shapelet_boundaries')
    if min_segments is not None:
        overrides['guided_merge_min_segments'] = min_segments
    if protect_boundaries:
        overrides['protect_shapelet_boundaries'] = True
    epoch_overrides = [vars(cfg).pop('refinement_'+phase+'_epochs')
                       for phase in ('warmup', 'split', 'merge')]
    if cfg.refinement_rounds < 0 or cfg.refinement_adapt_epochs < 1:
        parser.error('Refinement rounds must be nonnegative and adaptation epochs positive')
    if cfg.global_shapelets and not cfg.shapelet_guided_merge:
        parser.error('--global_shapelets requires --shapelet_guided_merge')
    if ((cfg.shapelet_guided_merge and not cfg.refinement_rounds)
            or (not cfg.shapelet_guided_merge and (overrides or any(v is not None for v in epoch_overrides)))):
        parser.error('Guided refinement options require --shapelet_guided_merge and --refinement_rounds')
    if cfg.shapelet_guided_merge:
        epoch_defaults = (10, cfg.refinement_adapt_epochs, cfg.refinement_adapt_epochs)
        cfg.refinement_epoch_plan = [default if value is None else value
                                     for default, value in zip(epoch_defaults, epoch_overrides)]
        if min(cfg.refinement_epoch_plan) < 1:
            parser.error('All refinement phase lengths must be positive')
        cfg.refinement_options = dict(options, **overrides)
        for key, value in cfg.refinement_options.items():
            minimum = 1 if key in ('top_k', 'reference_per_class', 'merge_max_points') else 0
            if not math.isfinite(value) or value < minimum or (key == 'min_support' and value > 1):
                parser.error(f'Invalid --refinement_{key}: {value}')
    elif (cfg.refinement_rounds > 3 or cfg.refinement_adapt_epochs not in (3, 5)
          or (cfg.refinement_rounds == 3 and cfg.refinement_adapt_epochs != 3)):
        parser.error('Historical refinement supports up to 3 rounds with 3 or 5 adaptation epochs')
    if cfg.refinement_rounds:
        if cfg.stage != 'finetune':
            parser.error('--refinement_rounds requires --stage finetune')
        cfg.segment_refine = True
    elif cfg.refinement_adapt_epochs != 5:
        parser.error('--refinement_adapt_epochs requires --refinement_rounds')
    if cfg.temporal_adapter and not (cfg.stage == 'finetune' and cfg.refinement_rounds and cfg.global_shapelets):
        parser.error('--temporal_adapter requires global Shapelet source refinement')
    if cfg.source == cfg.target and not (cfg.iterative_delete_weight or cfg.delete_stop or cfg.structured_calendar
                                         or cfg.segment_combinations or cfg.phenology_cuts):
        parser.error('specify the downstream source/target pair; finetuning uses source only internally')
    if cfg.stage == 'uda' and not cfg.structure_checkpoint:
        parser.error('UDA requires --structure_checkpoint from its own final source finetuning')
    if cfg.stage != 'uda' and cfg.structure_checkpoint:
        parser.error('finetune starts from --weights and does not accept --structure_checkpoint')
    if cfg.finetune_ltae_only and cfg.stage != 'finetune':
        parser.error('--finetune_ltae_only requires --stage finetune')
    if cfg.finetune_freeze and (cfg.stage != 'finetune' or cfg.finetune_ltae_only
                               or cfg.segment_refine or cfg.segment_context):
        parser.error('--finetune_freeze requires plain source finetuning and cannot be combined with --finetune_ltae_only')
    if cfg.segment_context and (cfg.variant != 'inshape' or cfg.stage == 'joint_source'
                                or cfg.source_training_epochs != 20 or cfg.finetune_ltae_only):
        parser.error('--segment_context requires the matched inshape finetune/UDA route')
    if cfg.segment_refine and (cfg.variant != 'inshape' or cfg.stage == 'joint_source'
                              or cfg.source_training_epochs != 20 or cfg.finetune_ltae_only
                              or cfg.segment_context):
        parser.error('--segment_refine requires the pure INSHAPE finetune/UDA route')
    if cfg.phenology_cuts and (
        cfg.stage != 'finetune' or cfg.variant != 'inshape' or not cfg.closed_set
        or not cfg.finetune_ltae_only or cfg.segment_refine or cfg.segment_combinations
        or cfg.delete_stop or cfg.segment_context or cfg.pelt_scan
        or cfg.sparse_scan_weight is not None or cfg.count_scan_weight is not None
        or cfg.consistency_weight is not None or cfg.iterative_delete_weight or cfg.necessity_weight
    ):
        parser.error('--phenology_cuts requires closed-set plain INSHAPE finetuning with --finetune_ltae_only')
    if cfg.structured_pelt and not cfg.structured_calendar:
        parser.error('--structured_pelt requires --structured_calendar')
    if cfg.structured_calendar and (
        cfg.stage != 'finetune' or cfg.source != cfg.target or cfg.variant != 'inshape' or not cfg.closed_set
        or cfg.phenology_cuts or cfg.segment_refine or cfg.delete_stop or cfg.segment_context
        or cfg.finetune_ltae_only or cfg.finetune_freeze or cfg.followup_three_loss
        or cfg.pelt_scan or cfg.sparse_scan_weight is not None or cfg.count_scan_weight is not None
        or cfg.consistency_weight is not None or cfg.iterative_delete_weight or cfg.necessity_weight
    ):
        parser.error('--structured_calendar requires closed-set source finetuning with a trainable classifier')
    # The approved run is a fixed matched comparison; refuse silent protocol drift.
    fixed = dict(integers, **floats, **booleans)
    if cfg.delete_stop_safety and not cfg.delete_stop:
        parser.error('--delete_stop_safety requires --delete_stop')
    if cfg.combination_guarded and not cfg.segment_combinations:
        parser.error('--combination_guarded requires --segment_combinations')
    if cfg.combination_uda and not (cfg.segment_combinations and cfg.combination_guarded
                                    and cfg.stage == 'uda' and cfg.source != cfg.target):
        parser.error('--combination_uda requires guarded combination UDA across distinct domains')
    if cfg.combination_uda in SHAPELET_ROUTES and cfg.teacher_keep:
        parser.error('Shapelet combination UDA requires the Full teacher')
    if bool(cfg.hierarchy_prior) != (cfg.combination_uda in HIERARCHY_ROUTES):
        parser.error('--hierarchy_prior is required for the hierarchy routes')
    if cfg.hierarchy_prior and (cfg.with_shift_aug or not cfg.domain_specific_bn):
        parser.error('Hierarchy UDA uses unshifted paired target views and domain-specific batches')
    if bool(cfg.whole_prior) != (cfg.combination_uda in WHOLE_ROUTES):
        parser.error('--whole_prior is required for whole-combination UDA')
    if cfg.whole_prior and (cfg.with_shift_aug or not cfg.domain_specific_bn or not cfg.estimate_shift):
        parser.error('Whole-combination UDA requires paired raw dates, shift estimation and domain-specific batches')
    if cfg.whole_rank_experiment:
        if cfg.combination_uda != WHOLE_ROUTES[1]:
            parser.error('Ranking comparison requires the whole-combination alignment route')
        if cfg.whole_rank_experiment == 'prepare':
            if (cfg.whole_rank_bundle or cfg.whole_rank_initial_shift is None
                    or abs(cfg.whole_rank_initial_shift) > cfg.max_temporal_shift):
                parser.error('Ranking preparation requires only an in-range --whole_rank_initial_shift')
        elif not cfg.whole_rank_bundle or cfg.whole_rank_initial_shift is not None:
            parser.error('Ranking UDA arms require only --whole_rank_bundle')
    elif cfg.whole_rank_bundle or cfg.whole_rank_initial_shift is not None:
        parser.error('Ranking options require --whole_rank_experiment')
    if cfg.followup_three_loss and (not cfg.combination_guarded
            or (cfg.stage == 'uda' and cfg.combination_uda != 'shapelet_base')):
        parser.error('--followup_three_loss requires guarded combination source training or combination A UDA')
    if any((cfg.followup_cuts, cfg.followup_shared, cfg.followup_rank, cfg.followup_landmark)):
        if cfg.stage != 'uda' or cfg.combination_uda != 'shapelet_base' or cfg.teacher_keep:
            parser.error('Follow-up UDA interventions require combination A with the Full Teacher')
        if sum(map(bool, (cfg.followup_cuts, cfg.followup_shared, cfg.followup_rank, cfg.followup_landmark))) > 1:
            parser.error('Compare the cut, routing, rank and alignment interventions separately')
        if cfg.followup_rank and not cfg.followup_three_loss:
            parser.error('View ranking uses the combination three-loss source checkpoint')
        if cfg.followup_three_loss and not cfg.followup_rank:
            parser.error('Cut, routing and alignment ablations use the archived combination A checkpoint')
    if bool(cfg.followup_landmark) != bool(cfg.followup_landmark_bank):
        parser.error('Landmark alignment requires a matching --followup_landmark_bank')
    combination_stage = ((cfg.stage == 'finetune' and cfg.source == cfg.target)
                         or (cfg.stage == 'uda' and cfg.combination_uda is not None))
    if cfg.segment_combinations and not (cfg.closed_set and combination_stage
            and cfg.variant == 'inshape' and cfg.source_training_epochs == 20
            and not (cfg.delete_stop or cfg.segment_refine or cfg.segment_context or cfg.finetune_ltae_only
                     or cfg.finetune_freeze or cfg.pelt_scan or cfg.iterative_delete_weight
                     or cfg.necessity_weight or cfg.empty_scan_weight)
            and all(x is None for x in (cfg.count_scan_weight, cfg.sparse_scan_weight, cfg.consistency_weight))):
        parser.error('--segment_combinations requires closed-set source finetune or guarded combination UDA')
    if cfg.delete_stop and not (cfg.closed_set and cfg.stage == 'finetune' and cfg.variant == 'inshape'
            and cfg.source == cfg.target and cfg.source_training_epochs == 20 and not (cfg.segment_context
            or cfg.segment_refine or cfg.finetune_ltae_only or cfg.finetune_freeze or cfg.pelt_scan
            or cfg.iterative_delete_weight or cfg.necessity_weight or cfg.empty_scan_weight)
            and all(x is None for x in (cfg.count_scan_weight, cfg.sparse_scan_weight, cfg.consistency_weight))):
        parser.error('--delete_stop requires a dedicated closed-set source-only finetune')
    delete_study = bool(cfg.iterative_delete_weight)
    if (not math.isfinite(cfg.iterative_delete_weight) or cfg.iterative_delete_weight < 0
            or (delete_study and not (cfg.closed_set and cfg.stage == 'finetune'
                and cfg.variant == 'inshape' and cfg.source_training_epochs == 20
                and cfg.consistency_weight == .15 and not (cfg.segment_context or cfg.segment_refine
                or cfg.finetune_ltae_only or cfg.finetune_freeze or cfg.necessity_weight
                or cfg.pelt_scan or cfg.sparse_scan_weight is not None)
                and (cfg.count_scan_weight, cfg.empty_scan_weight) in ((None, 0.), (.20, .40))))):
        parser.error('Iterative deletion requires the matched closed-set source finetune study')
    for name in ('log_step',):
        fixed.pop(name)
    if not cfg.closed_set:
        if (cfg.variant != 'inshape' or cfg.source == cfg.target or cfg.stage == 'joint_source'
                or cfg.source_training_epochs != 20 or cfg.segment_context or cfg.segment_refine
                or cfg.refinement_rounds or cfg.finetune_ltae_only or cfg.finetune_freeze
                or cfg.pelt_scan or cfg.sparse_scan_weight is not None):
            parser.error('Original dataset runs require plain INSHAPE finetune/UDA across distinct tiles')
        fixed.update(closed_set=False)
    if cfg.pelt_scan or cfg.sparse_scan_weight is not None or cfg.count_scan_weight is not None:
        allowed = {('austria/33UVP/2017', 'denmark/32VNH/2017')}
        if cfg.consistency_weight is not None and cfg.count_scan_weight is not None:
            allowed.add(('france/30TXT/2017', 'france/31TCJ/2017'))
            if (cfg.count_scan_weight, cfg.empty_scan_weight, cfg.consistency_weight) == (.20, .40, .15):
                allowed.add(('denmark/32VNH/2017', 'austria/33UVP/2017'))
            if not cfg.closed_set:
                allowed.update((s, t) for s in TILES for t in TILES if s != t)
        if delete_study:
            allowed.add((cfg.source, cfg.target))
        if ((cfg.source, cfg.target) not in allowed
                or cfg.variant != 'inshape' or cfg.stage == 'joint_source' or cfg.source_training_epochs != 20
                or cfg.segment_context or cfg.segment_refine
                or (cfg.finetune_ltae_only and cfg.consistency_weight is None)):
            parser.error('Unsupported INSHAPE scan task or training route for this data protocol')
    if cfg.pelt_scan:
        if not math.isfinite(cfg.pelt_penalty) or cfg.pelt_penalty <= 0:
            parser.error('--pelt_scan requires a finite positive --pelt_penalty')
        fixed.pop('pelt_penalty')
    if cfg.sparse_scan_weight is not None and (
            not math.isfinite(cfg.sparse_scan_weight) or cfg.sparse_scan_weight <= 0):
        parser.error('--sparse_scan_weight must be finite and positive')
    if cfg.count_scan_weight is not None and (
            not math.isfinite(cfg.count_scan_weight) or cfg.count_scan_weight <= 0):
        parser.error('--count_scan_weight must be finite and positive')
    if (not math.isfinite(cfg.empty_scan_weight) or cfg.empty_scan_weight < 0
            or (cfg.empty_scan_weight > 0 and cfg.count_scan_weight is None)):
        parser.error('--empty_scan_weight must be finite, nonnegative and paired with --count_scan_weight')
    dk1_fr2_original = (not cfg.closed_set and
                        (cfg.source, cfg.target) == ('denmark/32VNH/2017', 'france/31TCJ/2017'))
    sparse_consistency = (dk1_fr2_original or delete_study) and cfg.count_scan_weight is None
    if cfg.consistency_weight is not None and (not math.isfinite(cfg.consistency_weight)
            or cfg.consistency_weight < 0 or (not sparse_consistency
            and (cfg.count_scan_weight != .20 or cfg.empty_scan_weight <= 0))):
        parser.error('--consistency_weight requires Count 0.20 with positive Empty, or the DK1→FR2 original-data sparsity route')
    if (not math.isfinite(cfg.necessity_weight) or cfg.necessity_weight < 0
            or (cfg.necessity_weight and (not dk1_fr2_original or cfg.consistency_weight != .15))):
        parser.error('Nonzero necessity requires DK1→FR2 original data and consistency 0.15')
    for name, expected in fixed.items():
        value = getattr(cfg, name)
        if isinstance(value, float) and not math.isfinite(value):
            parser.error(f'{name} must be finite')
        if value != expected:
            parser.error(f'matched segment experiment requires {name}={expected}')
    if cfg.log_step <= 0:
        parser.error('log_step must be positive')
    if cfg.refinement_rounds:
        cfg.epochs = cfg.source_training_epochs = 10 + 2 * cfg.refinement_adapt_epochs * cfg.refinement_rounds
        if cfg.shapelet_guided_merge:
            warmup, split_epochs, merge_epochs = cfg.refinement_epoch_plan
            round_epochs = split_epochs + merge_epochs
            cfg.epochs = cfg.source_training_epochs = warmup + round_epochs * cfg.refinement_rounds
            cfg.source_schedule_epochs = warmup + round_epochs * max(4, cfg.refinement_rounds)
        else:
            cfg.source_schedule_epochs = 28 if cfg.refinement_adapt_epochs == 3 else 30
    cfg.mode = None
    cfg.selector_protocol = 'inshape_drop_proxy_detached_v1' if cfg.variant == 'inshape' else 'legacy'
    if cfg.segment_context:
        cfg.selector_protocol = 'inshape_drop_proxy_context_v1'
    if cfg.variant == 'attention_shared':
        cfg.selector_protocol = 'inshape_attention_coverage_v1'
    if cfg.variant in ('inshape', 'attention_shared'):
        cfg.selector_width, cfg.selector_dropout, cfg.reinmax_tau = 32, .1, 1.3
        cfg.sparse_weight = 3. if cfg.sparse_scan_weight is None else cfg.sparse_scan_weight
    if cfg.count_scan_weight is not None:
        cfg.selector_protocol = ('inshape_drop_proxy_count_empty_v1' if cfg.empty_scan_weight
                                 else 'inshape_drop_proxy_count_v1')
        cfg.sparse_weight = cfg.count_scan_weight
    cfg.source_init = 'scratch' if cfg.stage == 'joint_source' else 'checkpoint'
    if cfg.stage == 'uda' and cfg.source_training_epochs == 100:
        cfg.source_init = 'scratch'
    if cfg.stage == 'uda' and cfg.source_training_epochs == 100:
        cfg.source_init = 'scratch'
    if cfg.stage == 'joint_source':
        if cfg.variant != 'inshape':
            parser.error('Joint Source comparison requires restored INSHAPE')
        cfg.epochs, cfg.lr, cfg.selector_lr, cfg.source_training_epochs = 100, .001, .0005, 100
    cfg.m1 = cfg.eval = cfg.overall = cfg.train_on_target = False
    cfg.method = 'timematch'
    cfg.experiment_name = cfg.experiment_name or Path(cfg.output_dir).name
    cfg.tensorboard_log_dir = cfg.tensorboard_log_dir or str(Path(cfg.output_dir) / 'tensorboard')
    cfg.structure_protocol = dict(source_full_weight=0., source_keep_weight=1.,
        classification_path='keep_only_unified', sparse_updates='Selector only; no PSE/LTAE/Classifier',
        sparsity='mean per-head expected segment count', target='one Keep pseudo Focal loss',
        teacher='weak original observations, EMA PSE-LTAE classifier; no Teacher selector',
        segmentation=f'PELT RBF on feature-zscored content, median-positive bandwidth, '
                     f'absolute penalty={cfg.pelt_penalty}, minimum {cfg.pelt_min_size}',
        selection='ReinMax tau=1', optimizer='Adam', scheduler='CosineAnnealingLR',
        selector='shared CLS Transformer; length fraction in both variants; attention adds detached mass and enrichment',
        finetune='20 full source epochs, fixed final checkpoint',
        uda='20 epochs x 500 steps, fixed final joint Student and selector',
        imputation=False)
    if cfg.variant in ('inshape', 'attention_shared'):
        cfg.structure_protocol.update(selector='pure content CLS Transformer; one shared segment gate; initial bias p=0.8',
            sparsity='sampled pre-repair observation coverage times detached (2*coverage-1)',
            sparse_weight=cfg.sparse_weight, sparse_updates='Selector only', selection='ReinMax tau=1.3')
    if cfg.count_scan_weight is not None:
        cfg.structure_protocol['sparsity'] = 'mean over examples of summed valid segment keep probabilities'
        cfg.structure_protocol['empty_scan_weight'] = cfg.empty_scan_weight
    if cfg.variant == 'attention_shared':
        cfg.structure_protocol.update(selector='content CLS plus detached 16-head mass and enrichment; one shared gate; zero-initialized attention weights',
                                      attention_conditions='32 features: 16 masses and 16 observation-count normalized enrichments')
    if cfg.variant == 'inshape':
        cfg.structure_protocol.update(keep_input='only retained PSE features and original dates enter LTAE',
                                      selector_input_gradient='detached PSE features; Keep classifier trains PSE',
                                      keep_gate_gradient='frozen LTAE pooling proxy, gates 0.05 + 0.95 * hard gate, forward canceled')
    if cfg.finetune_ltae_only:
        cfg.structure_protocol.update(finetune_trainable='LTAE and Selector',
                                      finetune_frozen='PSE and classifier including normalization buffers',
                                      selector_input_gradient='frozen PSE features')
    if cfg.phenology_cuts:
        from utils.phenology_cuts import RECOVERY_PROMINENCE, REFERENCE_MIN_SUPPORT
        cfg.structure_protocol.update(
            segmentation='full-date PELT with local NDVI role edits, projected by observation day',
            phenology_library='source training only; per-crop calendar windows; label-free retrieval',
            phenology_recovery_prominence=RECOVERY_PROMINENCE,
            phenology_reference_min_support=REFERENCE_MIN_SUPPORT)
    if cfg.structured_calendar:
        cfg.structure_protocol.update(
            segmentation='frozen epoch-10 network dates projected to each view',
            flank_pelt=cfg.structured_pelt, finetune_trainable='PSE, LTAE, classifier and Selector')
    if cfg.finetune_freeze:
        cfg.structure_protocol['finetune_frozen'] = cfg.finetune_freeze
    if cfg.segment_context:
        cfg.structure_protocol.update(segment_context='one 1-head residual self-attention over valid segment CLS vectors; zero output initialization')
    if cfg.segment_refine:
        cfg.structure_protocol.update(
            source_reference='full source training dates, frozen PSE, one class-feedback update after epoch 10',
            finetune_trainable='LTAE and Selector',
            finetune_frozen='PSE and classifier including normalization buffers',
            uda_reference='native per-view PELT; uses the refined Source checkpoint only')
    if cfg.refinement_rounds:
        cfg.structure_protocol.update(
            source_reference='full dates with frozen PSE; Split and Merge separated by Selector/LTAE training',
            finetune=f'{cfg.epochs} source epochs; 10 warmup, then {cfg.refinement_adapt_epochs} after each edit',
            refinement_rounds=cfg.refinement_rounds,
            source_schedule_epochs=cfg.source_schedule_epochs)
    if cfg.shapelet_guided_merge:
        cfg.structure_protocol.update(
            refinement_algorithm='cached full-sequence Shapelet matches; guided triples before adjacent pairs',
            finetune=f'{cfg.epochs} source epochs; phase lengths {cfg.refinement_epoch_plan}',
            refinement_options=cfg.refinement_options, refinement_epoch_plan=cfg.refinement_epoch_plan)
    if cfg.global_shapelets:
        cfg.structure_protocol['shapelet_bank'] = 'global medoids with class-conditional calendar modes'
    cfg.structure_protocol.update(source_init=cfg.source_init, source_training_epochs=cfg.source_training_epochs,
        actual_stage_epochs=cfg.epochs)
    if cfg.delete_stop:
        cfg.sparse_weight = 0.
        cfg.structure_protocol.update(
            sparse_weight=0., sparsity='none; coverage only ranks safe actions', selection='contextual delete/stop',
            rollout_schedule=[0.]*5 + [.25]*4 + [.5]*4 + [.75]*4 + [1.]*3,
            margin_budget=.25, coverage_preference=.05, stop_weight=1., delete_weight=1.)
        if cfg.delete_stop_safety:
            cfg.structure_protocol.update(safety_weight=1., safety='balanced per-state binary action labels',
                                          safety_calibration='full-date source validation only')
    if cfg.segment_combinations:
        cfg.sparse_weight = 0.
        cfg.structure_protocol.update(selection='four complete segment-mask proposals with shared ranker',
            selector='INSHAPE CLS segment encoder and one inter-segment attention layer',
            sparsity='validated combination coverage ordering', sparse_weight=0.,
            margin_budget=.25, combination_ranking_weight=1., combination_imitation_weight=1.,
            combination_budget='replacement may retain up to ten points of observation coverage less than Main',
            peer_matching='training minibatch only, transfer one verified same-class mask',
            candidate_probe='eval-mode cached LTAE scores/values, no gradients',
            uda='disabled',
            keep_gate_gradient='Selector trained by pairwise ranking and full-mask imitation',
            classifier_input='lowest-coverage passing proposal; Full fallback when training pool has none')
        if cfg.combination_guarded:
            cfg.structure_protocol.update(
                combination_budget='broad proposal at least 75%; other unique proposals at least 40%',
                separated_proposal='nonadjacent anchors and a protected gap; 75% observation cap')
    if cfg.teacher_keep:
        cfg.structure_protocol.update(teacher='weak view, deterministic EMA Selector, retained dates only',
                                      shift_estimation='unchanged Full teacher path')
    if cfg.combination_uda in WHOLE_ROUTES:
        from utils.whole_shapelet_uda import WARMUP, WEIGHT
        cfg.structure_protocol.update(uda='20 epochs x 500 steps; final Student', selection=cfg.combination_uda,
            teacher='weak Full', student='Keep', labels='TimeMatch pseudo on the classification path',
            feature_transform='shared, identity initialization', selector_updates='frozen',
            auxiliary_calendar='initial TimeMatch target-to-source shift, fixed',
            auxiliary_warmup_epochs=WARMUP, alignment_weight=WEIGHT if cfg.combination_uda == WHOLE_ROUTES[1] else 0.,
            prototypes='actual co-occurring source Shapelets, one vector per whole combination',
            matching='all source classes; full and sampled views; reject high-confidence teacher conflict')
        if cfg.whole_rank_experiment:
            from utils.whole_shapelet_rank import SOURCE_EPOCHS, RANK_INTERVAL, RANK_WEIGHT
            cfg.structure_protocol.update(ranking_arm=cfg.whole_rank_experiment, source_rank_epochs=SOURCE_EPOCHS,
                target_rank_interval=RANK_INTERVAL, ranking_weight=RANK_WEIGHT,
                selector_updates='ranker only' if cfg.whole_rank_experiment in ('prepare','uda','both') else 'frozen')
    elif cfg.combination_uda in HIERARCHY_ROUTES:
        from utils.shapelet_hierarchy import WARMUP, WEIGHTS, LOCAL_LIMIT, ROUTES
        cfg.structure_protocol.update(uda='20 epochs x 500 steps; final Student', selection=cfg.combination_uda,
            labels='TimeMatch pseudo', teacher='weak Full', student='Keep with frozen target calendar anchors',
            target_alignment_tier=ROUTES[cfg.combination_uda], auxiliary_warmup_epochs=WARMUP,
            auxiliary_weights=WEIGHTS, local_search_budget=LOCAL_LIMIT, selector_updates='frozen',
            feature_transform='target only', shift_estimation='Full through target transform')
    elif cfg.combination_uda in SHAPELET_ROUTES:
        from utils.combination_shapelet import ALIGN_ROUTES, TRUE_ROUTES, ALIGN_WEIGHT, RANK_WEIGHT
        cfg.structure_protocol.update(uda='20 epochs x 500 steps; final Student',
            selection=cfg.combination_uda, labels='target train truth' if cfg.combination_uda in TRUE_ROUTES else
            'TimeMatch pseudo', teacher='weak Full', student='Keep', feature_transform='target only',
            shift_estimation='Full through target transform', alignment_weight=(
                ALIGN_WEIGHT if cfg.combination_uda in ALIGN_ROUTES else 0.),
            ranking_weight=RANK_WEIGHT if cfg.combination_uda == 'shapelet_rank' else 0.)
    elif cfg.combination_uda:
        cfg.structure_protocol.update(uda='20 epochs x 500 steps; final Student',
            selector_updates='frozen in both domains', target='one Keep pseudo Focal loss',
            source='one Keep Focal loss', sparse_weight=0., selection=cfg.combination_uda,
            teacher=('weak view with frozen baseline Selector' if cfg.teacher_keep else 'weak Full input'),
            shift_estimation='unchanged Full teacher path',
            event_rule='B04/B08 NDVI; strongest four-point change >= .10, max gap 30 and span 60 days',
            event_budget='match baseline retained observation count exactly on the current view')
    if cfg.followup_three_loss:
        from utils.followup_selector import THREE_LOSS_WEIGHTS
        cfg.structure_protocol.update(source_proposal_regularizers=dict(
            zip(('count', 'empty', 'consistency'), THREE_LOSS_WEIGHTS)),
            proposal_regularization_scope='three compact heads before hard packing; source finetune only')
    if cfg.followup_cuts:
        cfg.structure_protocol['target_cuts'] = cfg.followup_cuts
    if cfg.followup_shared:
        cfg.structure_protocol['feature_transform'] = 'shared, identity initialization'
    if cfg.followup_rank:
        cfg.structure_protocol['selector_updates'] = 'rank head; two sampled views, matching budgets and source truth'
    if cfg.followup_landmark:
        cfg.structure_protocol['landmark_alignment'] = cfg.followup_landmark
    return cfg


def validate_source(config):
    """Verify the archived 100-epoch Original Source before touching output."""
    leaf = Path(config.weights)
    checkpoint = leaf / 'fold_0/model.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Original Source checkpoint missing: {checkpoint}')
    source = json.loads((leaf / 'train_config.json').read_text(encoding='utf-8'))
    expected = dict(source=config.source, target=config.source, seed=1, num_workers=8,
        epochs=100, model='pseltae', closed_set=config.closed_set, num_folds=1, num_blocks=100,
        val_ratio=.1, test_ratio=.2, sample_pixels_val=True, batch_size=128,
        seq_length=30, num_pixels=64, input_dim=10, combine_spring_and_winter=False,
        with_extra=False, with_shift_aug=False, lr=.001, weight_decay=.0001,
        focal_loss_gamma=1., shift_aug_p=1., max_shift_aug=60)
    for key, value in expected.items():
        if source.get(key) != value:
            raise ValueError(f'Original Source config mismatch: {key}={source.get(key)!r}, expected {value!r}')
    if source.get('mode') is not None or source.get('m1', False) or source.get('method') is not None:
        raise ValueError('Original Source requires mode=None, m1=False and method=None')
    if bool(source.get('temporal_adapter', False)) != getattr(config, 'temporal_adapter', False):
        raise ValueError('Source checkpoint and structure finetuning must use the same Adapter architecture')
    config.source_checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def source_provenance():
    root = Path(__file__).resolve().parent
    paths = [root / 'train_segment_timematch.py', root / 'train.py', root / 'timematch.py',
        root / 'dataset.py', root / 'transforms.py', root / 'evaluation.py',
        root / 'closedset_scripts/run_segment_timematch_8jobs_3gpu.sh',
        root / 'closedset_scripts/run_segment_compare_8jobs_4gpu.sh',
        root / 'closedset_scripts/run_segment_combinations_4tasks_4gpu.sh',
        root / 'closedset_scripts/run_segment_event_uda_4gpu.sh',
        root / 'closedset_scripts/run_combination_shapelet_4gpu.sh',
        root / 'closedset_scripts/run_shapelet_hierarchy_4gpu.sh',
        root / 'utils/combination_shapelet.py',
        root / 'analysis/combination_shapelet.py',
        root / 'analysis/shapelet_hierarchy_report.py',
        root / 'analysis/whole_shapelet_report.py',
        root / 'analysis/whole_shapelet_rank_experiment.py',
        root / 'closedset_scripts/run_whole_shapelet_rank_4gpu.sh',
        root / 'closedset_scripts/run_whole_shapelet_4gpu.sh',
        root / 'closedset_scripts/run_selection_followup_4gpu.sh',
        root / 'closedset_scripts/run_segment_attention_finetune_4gpu.sh',
        root / 'analysis/phenology_explanation.py',
        root / 'analysis/phenology_finetune_report.py',
        root / 'closedset_scripts/run_phenology_finetune_4gpu.sh']
    paths.extend(sorted((root / 'analysis').glob('followup_*.py')))
    paths.extend(sorted((root / 'models').rglob('*.py')))
    paths.extend(sorted((root / 'utils').glob('*.py')))
    return {'sha256': {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in paths if p.is_file()}}


def main(argv=None):
    cfg = build_config(argv)
    if cfg.dry_run:
        print(json.dumps(vars(cfg), indent=2))
        return
    if cfg.refinement_rounds:
        from utils.segment_training import validate_refinement_training
        validate_refinement_training(cfg.refinement_adapt_epochs, cfg.shapelet_guided_merge)
    validate_source(cfg)
    if cfg.structured_calendar and not Path(cfg.structured_calendar).is_file():
        raise FileNotFoundError(f'Structured calendar missing: {cfg.structured_calendar}')
    if cfg.stage == 'uda':
        checkpoint = Path(cfg.structure_checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Final structure finetuning checkpoint missing: {checkpoint}')
        cfg.structure_checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'fold_0').mkdir()
    (output / 'config.json').write_text(json.dumps(vars(cfg), indent=2), encoding='utf-8')
    (output / 'code_provenance.json').write_text(json.dumps(source_provenance(), indent=2), encoding='utf-8')
    from utils.segment_training import finetune_structure, run_structure_uda
    if cfg.whole_rank_experiment == 'prepare':
        from analysis.whole_shapelet_rank_experiment import prepare_rank_experiment
        prepare_rank_experiment(cfg)
    elif cfg.stage != 'uda':
        finetune_structure(cfg)
    else:
        run_structure_uda(cfg)


if __name__ == '__main__':
    main()
