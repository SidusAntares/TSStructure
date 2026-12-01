"""Calibrate the delete safety gate using only full-date Source validation parcels."""
import json
from pathlib import Path

import torch
from sklearn.metrics import f1_score

from utils.segment_delete_stop import classify, points
from utils.segment_structure import structure_forward

THRESHOLDS = (.25, .40, .50, .60, .75, .90, 1.)
F1_SLACK = .01


def choose_threshold(rows):
    best = max(row['macro_f1'] for row in rows)
    return min((row for row in rows if row['macro_f1'] >= best-F1_SLACK),
               key=lambda row: (row['coverage'], -row['macro_f1'], -row['threshold']))


@torch.no_grad()
def calibrate(model, selector, loader, config):
    from utils.segment_training import sample_to_device

    model.eval()
    selector.eval()
    truth = []
    predictions = {threshold: [] for threshold in THRESHOLDS}
    coverage = dict.fromkeys(THRESHOLDS, 0.)
    for sample in loader:
        x, mask, dates, extra = sample_to_device(sample, config.device)
        full, keep, info = structure_forward(model, selector, x, mask, dates, extra, variant='inshape',
            deterministic=True, full_loss=True, penalty=config.pelt_penalty,
            min_size=config.pelt_min_size, penalty_mode=config.pelt_penalty_mode)
        tokens, membership, fraction, valid = selector.prepare(info['features'], dates, info['segments'])
        truth.extend(sample['label'].tolist())
        for threshold in THRESHOLDS:
            if threshold == 1.:
                logits, gate = full, valid
            elif threshold == selector.safety_threshold:
                logits, gate = keep, info['gate'][:, 0]
            else:
                gate = selector.select(tokens, fraction, valid, threshold=threshold)
                logits = classify(model, info['features'], dates, points(membership, gate))
            predictions[threshold].extend(logits.argmax(1).tolist())
            coverage[threshold] += (fraction*gate).sum().item()
    if not truth:
        raise ValueError('Empty source validation split for deletion safety calibration')
    rows = [dict(threshold=t, macro_f1=float(f1_score(truth, predictions[t], average='macro', zero_division=0)),
                 coverage=min(1., coverage[t]/len(truth))) for t in THRESHOLDS]
    selected = choose_threshold(rows)
    report = dict(domain=config.source, split='val', full_dates=True, parcels=len(truth),
                  max_macro_f1_slack=F1_SLACK, selected=selected, grid=rows)
    (Path(config.fold_dir)/'delete_safety_calibration.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print('DELETE_SAFETY_CALIBRATION|' + json.dumps(report), flush=True)
    return selected['threshold']
