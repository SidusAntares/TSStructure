"""Calendar and shape matching for source Selector consistency."""

import numpy as np
import torch

from utils.source_segment_refinement import dtw


def segment_descriptors(dates, features, segments):
    features = (features - features.mean(0)) / np.maximum(features.std(0), 1e-3)
    cuts = np.flatnonzero(np.diff(segments)) + 1
    edges = np.r_[dates[0], (dates[cuts-1]+dates[cuts])/2., dates[-1]]
    return [(edges[i], edges[i+1], shape[np.linspace(0, len(shape)-1, min(12, len(shape))).astype(int)])
            for i, shape in enumerate(np.split(features, cuts))]


def match_segments(left, right):
    candidates = []
    for a, (start_a, end_a, shape_a) in enumerate(left):
        for b, (start_b, end_b, shape_b) in enumerate(right):
            if max(abs(start_a-start_b), abs(end_a-end_b)) > 14:
                continue
            span = max(end_a, end_b)-min(start_a, start_b)
            overlap = (min(end_a, end_b)-max(start_a, start_b))/span if span > 0 else 0.
            if overlap < .5:
                continue
            distance = dtw(shape_a, shape_b)
            if distance <= .85:
                candidates.append((float(overlap*np.exp(-distance**2)), a, b))
    used_left, used_right = set(), set()
    for weight, a, b in sorted(candidates, reverse=True):
        if a not in used_left and b not in used_right:
            used_left.add(a)
            used_right.add(b)
            yield a, b, weight


def source_consistency(info, dates, logits, labels):
    probabilities = info['probabilities'][:, 0]
    with torch.no_grad():
        confidence, prediction = logits.softmax(-1).max(-1)
        reliable = ((prediction == labels) & (confidence >= .60)).cpu().numpy()
        dates = dates.cpu().numpy()
        labels = labels.cpu().numpy()
        segments = info['segments'].cpu().numpy()
        features = info['features'].detach().cpu().numpy()
        descriptors = {}
        pairs = []
        for label in np.unique(labels[reliable]):
            indices = np.flatnonzero(reliable & (labels == label))
            for i, j in zip(indices[::2], indices[1::2]):
                for index in (i, j):
                    valid = segments[index] >= 0
                    descriptors[index] = segment_descriptors(dates[index, valid], features[index, valid],
                                                             segments[index, valid])
                pairs.extend((i, a, j, b, weight) for a, b, weight in
                             match_segments(descriptors[i], descriptors[j]))
    if not pairs:
        return probabilities.new_zeros(()), 0
    i, a, j, b = torch.tensor([pair[:4] for pair in pairs], device=probabilities.device).T
    left, right = probabilities[i, a], probabilities[j, b]
    reliability = torch.minimum((2*left.detach()-1).abs(), (2*right.detach()-1).abs())
    weights = probabilities.new_tensor([pair[4] for pair in pairs]) * (.25 + .75*reliability)
    return (weights * (left-right).square()).sum() / weights.sum().clamp_min(1e-8), len(pairs)
