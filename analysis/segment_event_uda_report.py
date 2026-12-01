"""Summarize the matched Teacher Full/Keep and Student baseline/event runs."""
import argparse
import csv
import json
from pathlib import Path


TARGET = 'denmark_32VNH_2017'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def report(root, logs):
    rows, classes, fingerprints = [], [], []
    for teacher in ('full', 'keep'):
        for arm, policy in (('A', 'baseline'), ('B', 'event')):
            job = f'teacher_{teacher}_{arm}'
            leaf = root/job
            fold = leaf/'fold_0'
            cfg = read(leaf/'resolved_config.json')
            tested = read(fold/'tested_checkpoint.json')
            atlas = read(leaf/'evaluation_split_indices.json')
            if (cfg['teacher_keep'] != (teacher == 'keep') or cfg['combination_uda'] != policy
                    or tested['role'] != 'student' or tested['completed_epochs'] != 20
                    or not cfg['closed_set'] or cfg['seed'] != 1):
                raise ValueError(f'Unexpected UDA protocol: {leaf}')
            fingerprints.append((tested['structure_initial_sha256'], atlas, cfg['classes']))
            pseudo = [json.loads(line.split('|', 1)[1])
                      for line in (logs/f'{job}.log').read_text(encoding='utf-8', errors='replace').splitlines()
                      if line.startswith('COMBINATION_UDA_PSEUDO|')]
            with (fold/'structure_uda.csv').open(encoding='utf-8', newline='') as stream:
                shifts = {int(row['epoch']): row['target_to_source_shift'] for row in csv.DictReader(stream)}
            last = next(row for row in reversed(pseudo) if row['epoch'] == 20)
            snapshots = [('validation', epoch, read(fold/f'val_epoch{epoch:02d}_{TARGET}.json')) for epoch in (0, 5, 20)]
            snapshots.append(('test', 20, read(fold/f'test_{TARGET}.json')))
            for split, epoch, snapshot in snapshots:
                p = next((p for p in pseudo if p['epoch'] == epoch), None)
                rows.append(dict(teacher=teacher, arm=arm, split=split, epoch=epoch,
                    full_f1=snapshot['full']['macro_f1'], keep_f1=snapshot['keep']['macro_f1'],
                    target_to_source_shift=shifts.get(epoch),
                    pseudo_f1=p['macro_f1'] if p else None,
                    pseudo_coverage=p['accepted']/p['total'] if p and p['total'] else None,
                    **snapshot['structure_statistics']))
            final = snapshots[-1][2]
            for index, crop in enumerate(cfg['classes']):
                rival = 'spring_oat' if crop == 'spring_barley' else 'spring_barley' if crop == 'spring_oat' else None
                pseudo_counts = last['by_class'][crop]
                record = dict(teacher=teacher, arm=arm, crop=crop,
                    full_f1=final['full']['classification_report'][crop]['f1-score'],
                    keep_f1=final['keep']['classification_report'][crop]['f1-score'],
                    keep_recall=final['keep']['classification_report'][crop]['recall'],
                    pseudo_total=pseudo_counts['total'], pseudo_accepted=pseudo_counts['accepted'],
                    pseudo_correct=pseudo_counts['correct'])
                if rival in cfg['classes']:
                    record.update(rival=rival, keep_as_rival=final['keep']['confusion_matrix'][index][cfg['classes'].index(rival)])
                classes.append(record)
    if any(value != fingerprints[0] for value in fingerprints[1:]):
        raise ValueError('UDA routes must share the same Source checkpoint, class order and evaluation splits')
    write(root/'summary.csv', rows)
    write(root/'by_class.csv', classes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('logs', type=Path)
    args = parser.parse_args()
    report(args.root, args.logs)
