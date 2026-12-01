from types import SimpleNamespace

import torch
from torch import nn

from models.ltae import LTAE
from models.segment_combinations import candidate_masks, distinct_masks
from utils.segment_combinations import CombinationProbe, peer_candidate, prefer_combinations


def test_alternate_exchanges_segments_even_when_proposal_heads_agree():
    scores = torch.tensor([[[3., 2., 1., 0.]]]).repeat(1, 4, 1)
    fractions = torch.full((1, 4), .25)
    masks = candidate_masks(scores, fractions)
    main, compact, alternate, _ = masks[0]
    assert (main & ~alternate).any() and (alternate & ~main).any()
    assert main.sum() == alternate.sum()
    assert compact.sum() < main.sum()
    assert distinct_masks(masks)[0, :3].all()


def test_frozen_cache_matches_physical_removal_and_ignores_duplicate_candidates():
    torch.manual_seed(2)
    temporal = LTAE(in_channels=8, n_head=2, d_k=4, d_model=16, n_neurons=[16, 8]).eval()
    model = SimpleNamespace(temporal_encoder=temporal, decoder=nn.Linear(8, 3).eval())
    features, dates = torch.randn(2, 6, 8), torch.arange(6).expand(2, -1)
    valid = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()
    masks = torch.tensor([[[1, 0, 1, 0, 0, 0], [0, 1, 0, 1, 0, 0]],
                          [[1, 0, 0, 0, 1, 1], [0, 1, 0, 0, 0, 0]]]).bool()
    enabled = torch.tensor([[True, False], [True, True]])
    probe = CombinationProbe(model, features, dates, valid)
    logits = probe.logits(masks, enabled)
    for batch, option in enabled.nonzero().tolist():
        kept = masks[batch, option]
        expected = model.decoder(temporal(features[batch:batch+1, kept], dates[batch:batch+1, kept]))
        torch.testing.assert_close(logits[batch, option], expected[0])
    assert logits[0, 1].eq(0).all()


def test_preference_chooses_smallest_safe_mask_and_never_a_duplicate():
    margins = torch.tensor([[4.1, 3.6, 3.9, 8.]])
    cover = torch.tensor([[.7, .1, .4, .1]])
    enabled = torch.tensor([[True, True, True, False]])
    safe, better = prefer_combinations(margins, cover, enabled, torch.tensor([4.]))
    assert safe.tolist() == [[True, False, True, False]]
    assert better[0, 2, 0] and better[0, 2, 1]
    assert not better[0, :, 3].any() and not better[0, 3, :].any()


def test_peer_copies_an_ordered_combination_only_between_different_same_class_parcels():
    features = torch.eye(3)[None].repeat(3, 1, 1)
    centers = torch.tensor([[20., 60., 100.], [23., 61., 103.], [20., 60., 100.]])
    valid = torch.ones(3, 3, dtype=torch.bool)
    seeds = torch.tensor([[1, 0, 1], [0, 0, 0], [0, 0, 0]]).bool()
    mapped = peer_candidate(features, centers, valid, seeds, torch.tensor([0, 0, 1]))
    assert mapped.tolist() == [[False, False, False], [True, False, True], [False, False, False]]


def test_structure_training_and_label_free_replay_use_the_same_selector():
    from models.segment_combinations import CombinationSelector
    from models.stclassifier import PseLTae
    from utils.segment_structure import structure_forward

    torch.manual_seed(2)
    model = PseLTae(input_dim=10, num_classes=2, with_extra=False)
    selector = CombinationSelector(32, 4, 0.)
    last = [module for module in model.decoder.modules() if isinstance(module, nn.Linear)][-1]
    with torch.no_grad():
        last.weight.mul_(.001)
        last.bias.copy_(torch.tensor([3., -3.]))
    x = torch.rand(4, 12, 10, 5)
    pixels_ok = torch.ones(4, 12, 5)
    dates = torch.arange(12).repeat(4, 1)
    segments = torch.arange(4).repeat_interleave(3).repeat(4, 1)
    labels = torch.zeros(4, dtype=torch.long)
    options = dict(variant='inshape', segments_override=segments)
    _, train, info = structure_forward(model, selector, x, pixels_ok, dates, None, full_loss=False,
                                      unified=True, combination_labels=labels, **options)
    extra = info['combination']
    select_loss = extra['proposal_loss'] + extra['ranking_loss']
    assert torch.isfinite(select_loss) and extra['proposal_loss'] > 0
    select_loss.backward()
    assert selector.propose.weight.grad.abs().sum() > 0
    assert selector.rank[0].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.parameters())
    nn.functional.cross_entropy(train, labels).backward()
    assert last.weight.grad is not None
    model.eval()
    selector.eval()
    with torch.no_grad():
        _, with_labels, probed = structure_forward(model, selector, x, pixels_ok, dates, None,
                                                   combination_labels=labels, **options)
        _, without_labels, inferred = structure_forward(model, selector, x, pixels_ok, dates, None, **options)
    assert torch.equal(probed['gate'], inferred['gate'])
    torch.testing.assert_close(with_labels, without_labels)


def test_single_segment_deduplicates_to_one_nonempty_option():
    scores = torch.zeros((1, 4, 2))
    masks = candidate_masks(scores, torch.tensor([[1., 0.]]))
    assert masks[0].tolist() == [[True, False]] * 4
    assert distinct_masks(masks).tolist() == [[True, False, False, False]]


def test_guarded_proposals_resist_collapsed_logits_and_offer_disjoint_regions():
    scores = torch.full((1, 4, 8), -20.)
    fractions = torch.full((1, 8), .125)
    main, compact, separated, independent = candidate_masks(scores, fractions, guarded=True)[0]
    assert (main * fractions[0]).sum() >= .75
    assert (compact * fractions[0]).sum() >= .40
    assert (independent * fractions[0]).sum() >= .40
    assert separated[0].int() + (separated[1:] & ~separated[:-1]).sum() >= 2
    assert (.40 <= (separated * fractions[0]).sum() <= .70)
    assert (compact[1:] & ~compact[:-1]).sum() + compact[0].int() == 1


def test_guarded_proposals_handle_one_or_two_real_segments_with_padding():
    scores = torch.full((2, 4, 3), -20.)
    fractions = torch.tensor([[1., 0., 0.], [.25, .75, 0.]])
    masks = candidate_masks(scores, fractions, guarded=True)
    assert masks.any(-1).all() and not masks[0, :, 1:].any() and not masks[1, :, 2].any()
    assert torch.equal(masks[:, 2], masks[:, 1])
    assert ((masks * fractions[:, None]).sum(2) >= .40).all()
