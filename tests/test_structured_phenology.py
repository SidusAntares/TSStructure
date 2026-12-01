import numpy as np

from utils.structured_phenology import partition_candidates, project_layout


def test_three_waves_can_produce_eight_ordered_cuts():
    days = np.arange(61, dtype=float) * 6
    signal = np.interp(days, [0, 33, 57, 90, 125, 148, 183, 222, 254, 288, 330, 360],
                       [.1, .1, .76, .1, .1, .81, .1, .1, .72, .69, .1, .1])
    layouts = partition_candidates((signal,))
    assert any(len(p.cuts) == 8 for p in layouts)
    assert all(len(p.cuts) % 3 == 2 and all(a < b for a, b in zip(p.cuts, p.cuts[1:]))
               for p in layouts)


def test_flat_curve_only_has_low_evidence_single_peak_options():
    layouts = partition_candidates((np.full(30, .5),))
    assert layouts and all(len(p.cuts) == 2 and not p.supported for p in layouts)


def test_projection_rejects_two_boundaries_in_a_single_sparse_gap():
    full = np.arange(10, dtype=float) * 10
    assert project_layout(full, (2, 4), full[[0, 5, 8, 9]]) is None
    assert project_layout(full, (2, 4), full[[0, 1, 3, 5, 8, 9]]) == (2, 3)


def test_quality_ranked_teacher_enters_pool_and_supervises_matching_layout(monkeypatch):
    from analysis import structured_phenology_experiment as experiment
    from analysis.phenology_gap_experiment import Parcel
    from utils.phenology_partition_quality import PartitionQuality
    from utils.structured_phenology import Layout, calendar_cuts

    days = np.arange(37, dtype=float) * 10
    values = np.interp(days, [0, 170, 210, 360], [.1, .7, .7, .1])
    teacher = (165., 215.)
    quality = PartitionQuality(.25, .1, .075, (.21, .25, .29))
    monkeypatch.setattr(experiment, 'quality_ranked_cuts', lambda *_: (teacher, quality))
    monkeypatch.setattr(experiment, 'score_partition', lambda *_: quality)
    monkeypatch.setattr(experiment, 'partition_candidates', lambda *_a, **_kw: (Layout((4, 7), 1., True),))
    original = Parcel(17, 'corn', days, values, None, (35., 65.), None)

    example = experiment.make_example(original, (values,), rule='quality_ranked')

    assert original.rule == (35., 65.)
    assert example.parcel.rule == teacher
    assert example.parcel.reference is not None
    assert [calendar_cuts(days, layout.cuts) for layout, keep in zip(example.layouts, example.positive)
            if keep] == [teacher]


def test_local_pelt_splits_flanks_preserves_network_cuts_and_skips_crests():
    from utils.structured_phenology_calendar import refine_flanks

    dates = np.arange(30, dtype=float) * 3
    features = np.repeat([0., 1., 0., 1., 0., 1.], 5)[:, None]
    network = (28.5, 58.5)
    # The three phases have identical sharp steps. Only the outer two qualify.
    assert refine_flanks(dates, features, network) == (13.5, 73.5)
    # Runs shorter than twice min_size cannot add a PELT cut.
    assert refine_flanks(dates[:5], features[:5], (4.5, 7.5)) == ()
    assert refine_flanks(dates, features, ()) == ()


def test_role_matched_cut_consistency_rejects_a_numerical_match_of_wrong_role():
    from utils.structured_phenology_calendar import role_cut_agreement

    assert role_cut_agreement((10., 20.), (10., 20.)) == (2, 0.)
    assert role_cut_agreement((100., 115.), (10., 20., 40., 105., 115.)) == (2, 5.)
    assert role_cut_agreement((100., 110.), (110., 120.), tolerance=4.) == (0, 0.)


def test_structured_calendar_shares_anchors_when_projecting_to_a_sparse_view(tmp_path):
    import json
    from types import SimpleNamespace

    import torch
    from utils.structured_phenology_calendar import StructuredPhenologyCalendar

    path = tmp_path / 'calendar.json'
    source = 'austria/33UVP/2017'
    row = dict(network=[10., 20.], pelt=[5., 25.])
    path.write_text(json.dumps(dict(source=source, source_sha256='test', detector_epoch=10,
        pelt_penalty=.8, pelt_min_size=3, pelt_penalty_mode='absolute',
        records=dict(train={'1': row}, test={'2': row}))), encoding='utf-8')
    cfg = SimpleNamespace(source=source, original_source_checkpoint_sha256='test', pelt_penalty=.8,
                          pelt_min_size=3, pelt_penalty_mode='absolute', structured_calendar=str(path))
    splits = {source: {'train': {1}, 'test': {2}}}
    dates = torch.tensor([[1, 7, 23, 24, 29, 0]])
    observed = torch.tensor([[True, True, True, True, True, False]])
    cfg.structured_pelt = True
    local = StructuredPhenologyCalendar(cfg, splits)
    cfg.structured_pelt = False
    network = StructuredPhenologyCalendar(cfg, splits)
    assert local.cuts[2] == [5., 10., 20., 25.]
    assert network.cuts[2] == [10., 20.]
    assert local.labels(torch.tensor([2]), dates, observed).tolist() == [[0, 1, 2, 2, 3, -1]]
    assert network.labels(torch.tensor([2]), dates, observed).tolist() == [[0, 0, 1, 1, 1, -1]]


def test_structured_finetune_cli_keeps_the_classifier_trainable():
    import pytest
    from train_segment_timematch import build_config

    source = 'austria/33UVP/2017'
    common = ['--stage', 'finetune', '--variant', 'inshape', '--source', source, '--target', source,
              '--weights', 'original', '--output_dir', 'out', '--structured_calendar', 'calendar.json']
    for route in ([], ['--structured_pelt'], ['--segment_combinations', '--combination_guarded', '--structured_pelt']):
        config = build_config(common + route)
        assert not config.finetune_ltae_only and config.finetune_freeze is None
        assert config.structured_pelt == ('--structured_pelt' in route)
    with pytest.raises(SystemExit):
        build_config(common + ['--finetune_ltae_only'])


def test_both_source_selectors_update_all_trainable_modules_with_fixed_cuts(tmp_path):
    from types import SimpleNamespace

    import torch
    from models.segment_combinations import CombinationSelector
    from models.segment_selector import SegmentSelector
    from models.stclassifier import PseLTae
    from utils.segment_training import train_source_structure_epochs
    from utils.source_segment_refinement import calendar_batch

    class FixedCalendar:
        def labels(self, parcels, dates, valid):
            assert parcels.tolist() == [0, 1, 2, 3]
            return calendar_batch(dates, valid, [[20., 50., 75.]] * len(parcels))

    torch.manual_seed(1)
    sample = dict(pixels=torch.rand(4, 10, 10, 6), valid_pixels=torch.ones(4, 10, 6),
        positions=torch.arange(10).expand(4, -1) * 10, label=torch.tensor([0, 1, 0, 1]),
        parcel_index=torch.arange(4))
    for combination in (False, True):
        model = PseLTae(num_classes=2, with_extra=False)
        selector = (CombinationSelector(16, 2, 0., guarded=True) if combination else
                    SegmentSelector(width=16, heads=2, protocol='inshape_drop_proxy_detached_v1'))
        modules = (model.spatial_encoder, model.temporal_encoder, model.decoder, selector)
        original = [[p.detach().clone() for p in module.parameters()] for module in modules]
        cfg = SimpleNamespace(variant='inshape', device='cpu', epochs=1, lr=.001, selector_lr=.001,
            weight_decay=.0001, focal_loss_gamma=1., sparse_weight=0. if combination else 3.,
            pelt_penalty=.8, pelt_min_size=3, pelt_penalty_mode='absolute', fold_dir=str(tmp_path),
            source='source', original_source_checkpoint_sha256='test', structured_calendar='in-memory',
            structured_pelt=True, segment_combinations=combination, combination_guarded=combination)

        train_source_structure_epochs(model, selector, [sample], cfg, source_calendar=FixedCalendar())

        for module, prior in zip(modules, original):
            assert any(not torch.equal(p, old) for p, old in zip(module.parameters(), prior))
