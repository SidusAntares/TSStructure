"""Leave-one-selected-segment-out supervision for the source Selector."""

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def _margin(logits, labels):
    true = logits.gather(1, labels[:, None]).squeeze(1)
    rivals = logits.masked_fill(F.one_hot(labels, logits.size(1)).bool(), -torch.inf)
    return true - rivals.amax(1)


def source_necessity(model, info, dates, labels, epsilon=.10, temperature=.25):
    probabilities = info['probabilities'][:, 0]
    selected = info['gate'][:, 0].detach().bool()
    # A singleton has no valid leave-one-out classification input.
    rows, segments = (selected & (selected.sum(1, keepdim=True) > 1)).nonzero(as_tuple=True)
    if rows.numel() == 0:
        return probabilities.new_zeros(()), 0

    encoder, decoder = model.temporal_encoder, model.decoder
    modes = [(layer, layer.training) for root in (encoder, decoder) for layer in root.modules()]
    features = info['features'].detach()
    retained = info['point_mask'][:, 0].detach().bool()

    def predict(indices, masks):
        x = pad_sequence([x[m] for x, m in zip(features[indices], masks)], batch_first=True)
        t = pad_sequence([d[m] for d, m in zip(dates[indices], masks)], batch_first=True)
        valid = torch.arange(x.size(1), device=x.device)[None] < masks.sum(1, keepdim=True)
        encoded = encoder(x, t, return_attention_scores=True, valid_time=valid)[0]
        return _margin(decoder(encoded), labels[indices])

    with torch.no_grad():
        try:
            encoder.eval()
            decoder.eval()
            unique, inverse = rows.unique(return_inverse=True)
            base = predict(unique, retained[unique])
            removed = []
            for ids, cuts in zip(rows.split(128), segments.split(128)):
                keep = retained[ids] & (info['segments'][ids] != cuts[:, None])
                removed.append(predict(ids, keep))
            delta = base[inverse] - torch.cat(removed)
            targets = torch.sigmoid((delta - epsilon) / temperature)
        finally:
            for layer, state in modes:
                layer.training = state
    per_segment = F.binary_cross_entropy(probabilities[rows, segments], targets, reduction='none')
    per_sample = per_segment.new_zeros(unique.numel()).scatter_add_(0, inverse, per_segment)
    return (per_sample / selected[unique].sum(1)).mean(), rows.numel()
