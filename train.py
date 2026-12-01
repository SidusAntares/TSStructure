import argparse
from collections import defaultdict
from copy import deepcopy
from distutils.util import strtobool
import json
import os
import pickle as pkl
import random

import numpy as np
import torch
import torch.backends.cudnn
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import transforms
from tqdm import tqdm

from competitors.dann.dann import train_dann
from competitors.jumbot.jumbot import train_jumbot
from competitors.mmd.train_mmd import train_mmd
from competitors.alda.train_alda import train_alda
from dataset import PixelSetData, create_evaluation_loaders, create_train_loader
from evaluation import evaluation, validation
from models.stclassifier import PseLTae, PseTae, PseTempCNN, PseGru
from timematch import train_timematch
from transforms import Normalize, RandomSamplePixels, RandomSampleTimeSteps, ToTensor, RandomTemporalShift, Identity
from utils import label_utils
from utils.focal_loss import FocalLoss
from utils.metrics import overall_classification_report
from utils.train_utils import (
    AverageMeter,
    bool_flag,
    progress_bar_disabled,
    to_cuda,
)



def main(config):
    if getattr(config, 'm1', False) or getattr(config, 'mode', None) in ('M0', 'M1'):
        if config.source != config.target or config.method is not None or config.train_on_target or config.model != 'pseltae':
            raise ValueError('M0/M1 source entry requires source==target, PSE-LTAE, no UDA or target training')
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(config.device)

    indices, _ = prepare_data_protocol(config)
    folds = create_train_val_test_folds(
        [config.source, config.target],
        config.num_folds,
        indices,
        config.val_ratio,
        config.test_ratio,
    )
    if not config.closed_set and not config.eval and config.method is None and config.source == config.target:
        with open(os.path.join(config.output_dir, 'original_data_protocol.json'), 'w') as stream:
            json.dump(dict(source=config.source, classes=config.classes), stream)

    if config.overall:
        overall_performance(config)
        return

    for fold_num, splits in enumerate(folds):
        print(f'Starting fold {fold_num}...')

        if config.closed_set:
            print_closed_set_counts(config, indices, splits)

        config.fold_dir = os.path.join(config.output_dir, f'fold_{fold_num}')
        config.fold_num = fold_num

        sample_pixels_val = config.sample_pixels_val or (config.eval and config.temporal_shift)
        val_loader, test_loader = create_evaluation_loaders(config.target, splits, config, sample_pixels_val)

        if config.model == 'pseltae':
            model = PseLTae(input_dim=config.input_dim, num_classes=config.num_classes, with_extra=config.with_extra,
                           temporal_adapter=getattr(config, 'temporal_adapter', False),
                           adapter_target_only=getattr(config, 'adapter_target_only', False))
        elif config.model == 'psetae':
            model = PseTae(input_dim=config.input_dim, num_classes=config.num_classes, with_extra=config.with_extra)
        elif config.model == 'psetcnn':
            model = PseTempCNN(input_dim=config.input_dim, num_classes=config.num_classes, with_extra=config.with_extra)
        elif config.model == 'psegru':
            model = PseGru(input_dim=config.input_dim, num_classes=config.num_classes, with_extra=config.with_extra)
        else:
            raise NotImplementedError()
        
        model.to(config.device)

        best_model_path = os.path.join(config.fold_dir, 'model.pt')

        if not config.eval:
            print(model)
            print('Number of trainable parameters:', get_num_trainable_params(model))

            # if os.path.isfile(best_model_path):
            #     answer = input(f'Model already exists at {best_model_path}! Override y/[n]? ')
            #     override = strtobool(answer) if len(answer) > 0 else False
            #     if not override:
            #         print('Skipping fold', fold_num)
            #         continue

            writer = SummaryWriter(log_dir=f'{config.tensorboard_log_dir}_fold{fold_num}', purge_step=0)
            if config.method == 'timematch':
                extensions = {}
                if getattr(config, 'shapelet_finetune_dir', None):
                    from utils.shapelet_adapter_uda import ShapeletAlignment
                    extensions['shapelet_alignment'] = ShapeletAlignment(config, splits, fold_num)
                if getattr(config, 'local_edit_refinement', None):
                    from utils.shapelet_local_edit_uda import LocalEditTraining
                    extensions['local_edit'] = LocalEditTraining(config, splits, fold_num)
                train_timematch(model, config, writer, val_loader, device, best_model_path, fold_num, splits,
                                **extensions)
            elif config.method == 'dann':
                train_dann(model, config, writer, val_loader, device, best_model_path, fold_num, splits)
            elif config.method == 'mmd':
                train_mmd(model, config, writer, val_loader, device, best_model_path, fold_num, splits)
            elif config.method == 'jumbot':
                train_jumbot(model, config, writer, val_loader, device, best_model_path, fold_num, splits)
            elif config.method == 'alda':
                train_alda(model, config, writer, val_loader, device, best_model_path, fold_num, splits)
            else:
                train_supervised(model, config, writer, splits, val_loader, device, best_model_path)

        tested_checkpoint = None
        if getattr(config, 'method', None) == 'timematch' and (getattr(config, 'diagnostic_dir', None)
                                                             or getattr(config, 'strict_final_student', False)):
            from pathlib import Path
            from utils.timematch_diagnostic import load_final_student
            tested_checkpoint = (Path(config.diagnostic_dir) / 'checkpoints/checkpoint_epoch20.pt'
                                 if getattr(config, 'diagnostic_dir', None) else Path(best_model_path))
            packet = load_final_student(tested_checkpoint)
            print(f'Testing completed 20-epoch Student: {tested_checkpoint}')
            state_dict = packet['state_dict']
        else:
            print('Restoring saved model weights for testing...')
            state_dict = torch.load(best_model_path, weights_only=False)['state_dict']
        model.load_state_dict(state_dict)

        if getattr(config, 'm1', False) or getattr(config, 'mode', None) == 'M0':
            from utils.m1_training import paired_source_evaluation
            from utils.soft_top50 import schedule
            selected = torch.load(best_model_path, map_location='cpu', weights_only=False)
            test_tau, _ = schedule(selected['epoch'], config.epochs, config.m1_tau_start,
                                   config.m1_tau_end, config.m1_warmup_epochs)
            paired = paired_source_evaluation(model, test_loader, config, device, test_tau)
            test_metrics = paired['full']
            keep_metrics = {key: value.tolist() if isinstance(value, np.ndarray) else value
                            for key, value in paired['keep'].items()}
            keep_metrics.update(tau=test_tau, selected_source_epoch=selected['epoch']+1,
                                selection_protocol='source validation Full macro_f1', domain=config.source)
            with open(os.path.join(config.fold_dir, 'soft_top50_keep_source_test_metrics.json'), 'w') as stream:
                json.dump(keep_metrics, stream, indent=2)
            print(f"{getattr(config, 'mode', 'M1')} source test Full/Keep F1={test_metrics['macro_f1']:.4f}/{paired['keep']['macro_f1']:.4f}, tau={test_tau:.5g}")
        else:
            test_metrics = evaluation(
                model, test_loader, device, config.classes, mode='test',
                progress_bar=getattr(config, "progress_bar", "auto"),
            )

        print(f"Test result for {config.experiment_name}: accuracy={test_metrics['accuracy']:.4f}, f1={test_metrics['macro_f1']:.4f}")
        if tested_checkpoint is not None:
            from analysis.timematch_diagnostic import sha256, write_json
            write_json(os.path.join(config.fold_dir, 'tested_checkpoint.json'), {
                'path': str(tested_checkpoint.resolve()), 'sha256': sha256(tested_checkpoint),
                'completed_epochs': 20, 'role': 'student',
            })
        print(test_metrics['classification_report'])

        save_results(test_metrics, config)

    overall_performance(config)


def prepare_data_protocol(config):
    candidate_classes = label_utils.get_classes(
        config.source.split('/')[0],
        combine_spring_and_winter=config.combine_spring_and_winter,
    )

    if not config.closed_set:
        source_data = PixelSetData(
            config.data_root,
            config.source,
            candidate_classes,
            combine_spring_and_winter=config.combine_spring_and_winter,
        )
        labels, counts = np.unique(source_data.get_labels(), return_counts=True)
        source_classes = [
            candidate_classes[int(label)]
            for label, count in zip(labels, counts)
            if count >= 200
        ]
        print('Using classes:', source_classes)
        config.classes = source_classes
        config.num_classes = len(source_classes)
        target_data = PixelSetData(
            config.data_root,
            config.target,
            source_classes,
            combine_spring_and_winter=config.combine_spring_and_winter,
        )
        return {
            config.source: len(source_data),
            config.target: len(target_data),
        }, None

    candidate_classes = [
        class_name
        for class_name in candidate_classes
        if class_name != "unknown"
    ]
    candidate_source_dataset = PixelSetData(
        config.data_root,
        config.source,
        candidate_classes,
        closed_set=True,
        combine_spring_and_winter=config.combine_spring_and_winter,
    )
    labels, counts = np.unique(
        candidate_source_dataset.get_labels(), return_counts=True
    )
    source_classes = [
        candidate_classes[int(label)]
        for label, count in zip(labels, counts)
        if count >= 200
    ]
    if not source_classes:
        raise ValueError(
            f"No source classes in {config.source} have at least 200 samples"
        )

    source_count_by_class = {
        candidate_classes[int(label)]: int(count)
        for label, count in zip(labels, counts)
        if count >= 200
    }
    config.classes = source_classes
    config.num_classes = len(source_classes)

    source_protocol_dataset = PixelSetData(
        config.data_root,
        config.source,
        config.classes,
        closed_set=True,
        combine_spring_and_winter=config.combine_spring_and_winter,
    )
    target_protocol_dataset = PixelSetData(
        config.data_root,
        config.target,
        config.classes,
        closed_set=True,
        combine_spring_and_winter=config.combine_spring_and_winter,
    )
    eligible_indices = {
        config.source: source_protocol_dataset.get_parcel_indices().tolist(),
        config.target: target_protocol_dataset.get_parcel_indices().tolist(),
    }
    protocol = {
        "closed_set": True,
        "source": config.source,
        "target": config.target,
        "min_source_samples_per_class": 200,
        "combine_spring_and_winter": config.combine_spring_and_winter,
        "classes": config.classes,
        "class_to_idx": {
            class_name: index for index, class_name in enumerate(config.classes)
        },
        "source_class_counts": source_count_by_class,
        "eligible_source_samples": len(eligible_indices[config.source]),
        "eligible_target_samples": len(eligible_indices[config.target]),
        "seed": config.seed,
        "val_ratio": config.val_ratio,
        "test_ratio": config.test_ratio,
    }

    print(
        "CLOSED_SET_PROTOCOL|"
        f"source={config.source}|target={config.target}|"
        f"num_classes={config.num_classes}|classes={','.join(config.classes)}"
    )
    with open(os.path.join(config.output_dir, "closed_set_protocol.json"), "w") as f:
        json.dump(protocol, f, indent=4)

    return eligible_indices, protocol


def print_closed_set_counts(config, eligible_indices, splits):
    print(
        "CLOSED_SET_COUNTS|"
        f"source_total={len(eligible_indices[config.source])}|"
        f"target_total={len(eligible_indices[config.target])}|"
        f"source_train={len(splits[config.source]['train'])}|"
        f"source_val={len(splits[config.source]['val'])}|"
        f"source_test={len(splits[config.source]['test'])}|"
        f"target_train={len(splits[config.target]['train'])}|"
        f"target_val={len(splits[config.target]['val'])}|"
        f"target_test={len(splits[config.target]['test'])}"
    )


def get_num_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_dataset_size(data_root, dataset):
    dir = os.path.join(data_root, dataset)
    return len([name for name in os.listdir(os.path.join(dir, 'data')) if name.endswith('.zarr')])

def train_supervised(model, config, writer, splits, val_loader, device, best_model_path):
    use_m1 = getattr(config, 'm1', False)
    if use_m1:
        from utils.m1_training import m1_loss, selection_metrics
        from utils.soft_top50 import schedule
        import csv
        epoch_history = []
        degenerate_epochs = 0
        if config.source != config.target or config.train_on_target:
            raise ValueError('M1 supervised training may only read source labels')
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    best_f1 = 0

    train_transform = transforms.Compose([
        RandomSamplePixels(config.num_pixels),
        RandomSampleTimeSteps(config.seq_length),
        RandomTemporalShift(max_shift=config.max_shift_aug, p=config.shift_aug_p) if config.with_shift_aug else Identity(),
        Normalize(),
        ToTensor(),
    ])
    dataset_name = config.source
    if config.train_on_target:
        dataset_name = config.target

    dataset = PixelSetData(
        config.data_root,
        dataset_name,
        config.classes,
        train_transform,
        indices=splits[dataset_name]['train'],
        closed_set=config.closed_set,
        combine_spring_and_winter=config.combine_spring_and_winter,
    )
    data_loader = create_train_loader(dataset, config.batch_size, config.num_workers)
    print(f'training dataset: {dataset_name}, n={len(dataset)}, batches={len(data_loader)}')

    criterion = FocalLoss(gamma=config.focal_loss_gamma)
    steps_per_epoch = len(data_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs * steps_per_epoch, eta_min=0)

    best_f1 = 0
    for epoch in range(config.epochs):
        model.train()
        loss_meter = AverageMeter()
        if use_m1:
            tau, ramp = schedule(epoch, config.epochs, config.m1_tau_start, config.m1_tau_end,
                                 config.m1_warmup_epochs)
            epoch_sums, epoch_count = {}, 0
            head_spread_sum = None

        progress_bar = tqdm(
            enumerate(data_loader),
            total=len(data_loader),
            desc=f'Epoch {epoch + 1}/{config.epochs}',
            disable=progress_bar_disabled(
                getattr(config, "progress_bar", "auto")
            ),
        )
        global_step = epoch * len(data_loader)
        for step, sample in progress_bar:
            targets = sample['label'].cuda(device=device, non_blocking=True)

            pixels, mask, positions, extra = to_cuda(sample, device)
            if use_m1:
                outputs, kept, info = model.forward_m1(pixels, mask, positions, extra,
                                                       tau=tau, rho=config.m1_rho)
                loss, components = m1_loss(outputs, kept, info, targets, criterion,
                                           config.m1_lambda_keep*ramp, config.m1_lambda_budget,
                                           config.m1_sharpness)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite M1 loss')
                statistics = selection_metrics(info)
                n = len(targets)
                epoch_count += n
                for key, value in {**{key: float(value.detach()) for key, value in components.items()}, **statistics}.items():
                    epoch_sums[key] = epoch_sums.get(key, 0.) + value*n
                spread = info['gate_std_per_head'].detach().mean(0).cpu()*n
                head_spread_sum = spread if head_spread_sum is None else head_spread_sum+spread
            else:
                outputs = model.forward(pixels, mask, positions, extra)
                loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            loss_meter.update(loss.item(), n=config.batch_size)

            if step % config.log_step == 0:
                lr = optimizer.param_groups[0]["lr"]
                progress_bar.set_postfix(lr=f'{lr:.1E}', loss=f"{loss_meter.avg:.3f}")
                writer.add_scalar("train/loss", loss_meter.val, global_step + step)
                writer.add_scalar("train/lr", lr, global_step + step)
                if use_m1:
                    for key, value in components.items():
                        writer.add_scalar('m1/loss_'+key, float(value.detach()), global_step+step)
                    for key, value in statistics.items():
                        writer.add_scalar('m1/'+key, value, global_step+step)
                    writer.add_scalar('m1/tau', tau, global_step+step)
                    writer.add_scalar('m1/lambda_keep_effective', config.m1_lambda_keep*ramp, global_step+step)
                    if hasattr(writer, 'add_histogram'):
                        valid = info['valid_time'][:, None].expand_as(info['selection'])
                        writer.add_histogram('m1/selection', info['selection'].detach()[valid].cpu(), global_step+step)

        progress_bar.close()

        model.eval()
        best_f1 = validation(best_f1, best_model_path, config, criterion, device, epoch, model, val_loader, writer)
        if use_m1:
            if not epoch_count:
                raise ValueError('M1 source loader has no complete training batch')
            epoch_record = dict(epoch=epoch+1, tau=tau, lambda_keep_effective=config.m1_lambda_keep*ramp,
                                source_val_best_f1=best_f1,
                                **{key: value/epoch_count for key, value in epoch_sums.items()})
            epoch_record['per_head_std_min'] = float((head_spread_sum/epoch_count).min())
            epoch_history.append(epoch_record)
            with open(os.path.join(config.fold_dir, 'm1_training.csv'), 'w', newline='') as stream:
                csv_writer = csv.DictWriter(stream, fieldnames=list(epoch_record))
                csv_writer.writeheader()
                csv_writer.writerows(epoch_history)
            print('M1_METRICS|' + json.dumps(epoch_record, sort_keys=True))
            if epoch >= config.m1_warmup_epochs:
                collapsed = epoch_record['per_head_std_min'] < config.m1_degenerate_tolerance
                degenerate_epochs = degenerate_epochs+1 if collapsed else 0
                if degenerate_epochs >= config.m1_degenerate_patience:
                    raise RuntimeError('M1 selector remained uniform after warm-up; see m1_training.csv')

    if getattr(config, 'mode', None) in ('M0', 'M1') or use_m1:
        # Additional metadata never changes the selected source weights.
        torch.save({'state_dict': model.state_dict(), 'completed_epochs': config.epochs,
                    'role': 'source_supervised', 'source': config.source},
                   os.path.join(config.fold_dir, 'model_last.pt'))
        if not os.path.isfile(best_model_path):
            raise RuntimeError('No source-validation checkpoint was selected')
        selected = torch.load(best_model_path, map_location='cpu', weights_only=False)
        selected.update(role='source_supervised', trained_epochs=config.epochs,
                        selection_domain=config.source, selection_criterion='source validation Full macro_f1')
        torch.save(selected, best_model_path)


def create_train_val_test_folds(datasets, num_folds, num_indices, val_ratio=0.1, test_ratio=0.2):
    folds = []
    for _ in range(num_folds):
        splits = {}
        for dataset in datasets:
            if isinstance(num_indices, dict):
                index_spec = num_indices[dataset]
            else:
                index_spec = num_indices
            if isinstance(index_spec, (int, np.integer)):
                indices = list(range(int(index_spec)))
            else:
                indices = list(index_spec)
            n = len(indices)
            n_test = int(test_ratio * n)
            n_val = int(val_ratio * n)
            n_train = n - n_test - n_val

            random.shuffle(indices)

            train_indices = set(indices[:n_train])
            val_indices = set(indices[n_train:n_train + n_val])
            test_indices = set(indices[n_train + n_val:])
            assert train_indices.isdisjoint(val_indices)
            assert train_indices.isdisjoint(test_indices)
            assert val_indices.isdisjoint(test_indices)
            assert train_indices | val_indices | test_indices == set(indices)

            splits[dataset] = {'train': train_indices, 'val': val_indices, 'test': test_indices}
        folds.append(splits)
    return folds


def save_results(metrics, config):
    out_dir = config.fold_dir
    metrics = deepcopy(metrics)
    conf_mat = metrics.pop('confusion_matrix')
    class_report = metrics.pop('classification_report')
    target_name = str(config.target).replace('/', '_')

    with open(os.path.join(out_dir, f'test_metrics_{target_name}.json'), 'w') as outfile:
        json.dump(metrics, outfile, indent=4)
    with open(os.path.join(out_dir, f'class_report_{target_name}.txt'), 'w') as outfile:
        outfile.write(str(class_report))
    pkl.dump(conf_mat, open(os.path.join(out_dir, f'conf_mat_{target_name}.pkl'), 'wb'))


def overall_performance(config):
    overall_metrics = defaultdict(list)
    target_name = str(config.target).replace("/", "_")

    cms = []
    for fold in range(config.num_folds):
        fold_dir = os.path.join(config.output_dir, f'fold_{fold}')
        test_metrics = json.load(open(os.path.join(fold_dir, f'test_metrics_{target_name}.json')))
        for metric, value in test_metrics.items():
            overall_metrics[metric].append(value)
        cm = pkl.load(open(os.path.join(fold_dir, f'conf_mat_{target_name}.pkl'), 'rb'))
        cms.append(cm)

    for i,row in enumerate(np.mean(cms, axis=0)):
        print(config.classes[i], row.astype(int))

    print(f'Overall result across {config.num_folds} folds:')
    print(overall_classification_report(cms, config.classes))
    for metric, values in overall_metrics.items():
        values = np.array(values)
        if metric == 'loss':
            print(f"{metric}: {np.mean(values):.4}±{np.std(values):.4}")
        else:
            values *= 100
            print(f"{metric}: {np.mean(values):.1f}±{np.std(values):.1f}")

    with open(os.path.join(config.output_dir, f'overall_{target_name}.json'), 'w') as file:
        file.write(json.dumps(overall_metrics, indent=4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Setup parameters
    parser.add_argument('--data_root', default='/data/user/dataset/timematch_data', type=str,
                        help='Path to datasets root directory')
    parser.add_argument('--num_blocks', default=100, type=int, help='Number of geographical blocks in dataset for splitting. Default 100.')

    available_tiles = ['denmark/32VNH/2017', 'france/30TXT/2017', 'france/31TCJ/2017', 'austria/33UVP/2017']

    parser.add_argument('--source', default='denmark/32VNH/2017', help='source dataset', choices=available_tiles)
    parser.add_argument('--target', default='france/30TXT/2017', help='target dataset', choices=available_tiles)
    parser.add_argument('--num_folds', default=1, type=int, help='Number of train/test folds for cross validation')
    parser.add_argument("--val_ratio", default=0.1, type=float,
                        help='Ratio of training data to use for validation. Default 10%.')
    parser.add_argument("--test_ratio", default=0.2, type=float,
                        help='Ratio of training data to use for testing. Default 20%.')
    parser.add_argument('--sample_pixels_val', type=bool_flag, default=True, help='speed up validation at the cost of randomness')
    parser.add_argument('--output_dir', default='outputs', help='Path to the folder where the results should be stored')
    parser.add_argument('-e', '--experiment_name', default=None, help='Name of the experiment')
    parser.add_argument('--num_workers', default=8, type=int, help='Number of data loading workers')
    parser.add_argument('--seed', default=1, type=int, help='Random seed')
    parser.add_argument('--device', default='cuda', type=str, help='Name of device to use for tensor computations')
    parser.add_argument('--log_step', default=10, type=int, help='Interval in batches between display of training metrics')
    parser.add_argument('--eval', action='store_true', help='run only evaluation')
    parser.add_argument('--overall', action='store_true', help='print overall results, if exists')
    parser.add_argument('--combine_spring_and_winter', default=False, type=bool_flag)
    parser.add_argument(
        '--closed_set',
        default=True,
        type=bool_flag,
        help='use source-defined closed-set protocol',
    )
    parser.add_argument(
        '--progress_bar',
        default='auto',
        choices=['auto', 'on', 'off'],
        help=(
            'tqdm mode: auto enables progress bars only on an interactive '
            'stderr; on always enables; off always disables'
        ),
    )

    # Training configuration
    parser.add_argument('--epochs', default=100, type=int, help='Number of epochs per fold')
    parser.add_argument('--batch_size', default=128, type=int, help='Batch size')
    parser.add_argument('--lr', default=1e-3, type=float, help='Learning rate')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='Weight decay rate')
    parser.add_argument('--focal_loss_gamma', default=1.0, type=float, help='gamma value for focal loss')
    parser.add_argument('--num_pixels', default=64, type=int, help='Number of pixels to sample from the input sample')
    parser.add_argument('--seq_length', default=30, type=int, help='Number of time steps to sample from the input sample')
    parser.add_argument('--model', default='pseltae', choices=['psetae', 'pseltae', 'psetcnn', 'psegru'])
    parser.add_argument('--input_dim', default=10, type=int, help='Number of channels of input sample')
    parser.add_argument('--with_extra', default=False, type=bool_flag, help='whether to input extra geometric features to the PSE')
    parser.add_argument('--tensorboard_log_dir', default='runs')
    parser.add_argument('--train_on_target', default=False, action='store_true', help='supervised training on target for upper bound comparison')

    parser.add_argument('--with_shift_aug', default=False, type=bool_flag, help='whether to apply random temporal shift augmentation')
    parser.add_argument('--shift_aug_p', default=1.0, type=float, help='probability to apply temporal shift augmentation')
    parser.add_argument('--max_shift_aug', default=60, type=int, help='highest shift to apply for temporal shift augmentation')

    # Specific parameters for each training method
    subparsers = parser.add_subparsers(dest='method')

    # DANN + CDAN
    dann = subparsers.add_parser('dann')
    dann.add_argument('--adv_loss', type=str, default='DANN', choices=['DANN', 'CDAN', 'CDAN+E'])
    dann.add_argument('--use_default_optim', type=bool_flag, default=True, help="whether to use default optimizer")
    dann.add_argument('--weights', type=str, help='path to source trained model weights')
    dann.add_argument("--steps_per_epoch", type=int, default=500, help='n steps per epoch')
    dann.add_argument('--epochs', default=20, type=int, help='Number of epochs per fold')
    dann.add_argument("--trade_off", default=1.0, type=float, help='weight of adversarial loss')
    dann.add_argument('--lr', default=0.001, type=float, help='Learning rate')

    # MMD loss (DAN)
    mmd = subparsers.add_parser('mmd')
    mmd.add_argument('--use_default_optim', type=bool_flag, default=True, help="whether to use default optimizer")
    mmd.add_argument('--weights', type=str, help='path to source trained model weights')
    mmd.add_argument("--steps_per_epoch", type=int, default=500, help='n steps per epoch')
    mmd.add_argument('--epochs', default=20, type=int, help='Number of epochs per fold')
    mmd.add_argument("--trade_off", default=1.0, type=float, help='weight of adversarial loss')
    mmd.add_argument('--lr', default=0.001, type=float, help='Learning rate')

    # JUMBOT
    jumbot = subparsers.add_parser('jumbot')
    jumbot.add_argument('--weights', type=str, help='path to source trained model weights')
    jumbot.add_argument("--steps_per_epoch", type=int, default=500, help='n steps per epoch')
    jumbot.add_argument('--epochs', default=20, type=int, help='Number of epochs per fold')
    jumbot.add_argument('--lr', default=0.001, type=float, help='Learning rate')
    jumbot.add_argument('--eta1', default=0.01, type=float, help='feature comparison coefficient')
    jumbot.add_argument('--eta2', default=1.0, type=float, help='label comparison coefficient')
    jumbot.add_argument('--epsilon', default=0.01, type=float, help='marginal coefficient')
    jumbot.add_argument('--tau', default=0.5, type=float, help='entropic regularization')

    # ALDA
    alda = subparsers.add_parser('alda')
    alda.add_argument('--use_default_optim', type=bool_flag, default=True, help="whether to use default optimizer")
    alda.add_argument('--weights', type=str, help='path to source trained model weights')
    alda.add_argument("--steps_per_epoch", type=int, default=500, help='n steps per epoch')
    alda.add_argument('--epochs', default=20, type=int, help='Number of epochs per fold')
    alda.add_argument('--lr', default=0.001, type=float, help='Learning rate')
    alda.add_argument("--trade_off", default=1.0, type=float, help='weight of adversarial loss')
    alda.add_argument("--pseudo_threshold", default=0.7, type=float, help='confidence threshold for assigning pseudo labels')


    # TimeMatch
    timematch = subparsers.add_parser('timematch')
    timematch.add_argument('--weights', type=str, help='path to source trained model weights')
    timematch.add_argument('--lr', default=0.0001, type=float, help='Learning rate')
    timematch.add_argument("--pseudo_threshold", default=0.9, type=float, help='confidence threshold for assigning pseudo labels')
    timematch.add_argument("--ema_decay", default=0.9999, type=float, help='decay rate for mean teacher')
    timematch.add_argument("--trade_off", type=float, default=2.0, help='weight for unsupervised loss')
    timematch.add_argument("--estimate_shift", type=bool_flag, default=True, help='whether to account for temporal shift')
    timematch.add_argument('--epochs', default=20, type=int, help='Number of epochs per fold')
    timematch.add_argument("--steps_per_epoch", type=int, default=500, help='n steps per epoch')
    timematch.add_argument("--balance_source", type=bool_flag, default=True, help='class balanced batches for source')
    timematch.add_argument("--use_focal_loss", type=bool_flag, default=True, help='use focal loss or cross entropy')
    timematch.add_argument("--shift_source", type=bool_flag, default=True, help='whether to apply temporal shift to source data')
    timematch.add_argument("--sample_size", type=int, default=100, help='number of batches to sample for estimating shift')
    timematch.add_argument("--max_temporal_shift", type=int, default=60, help='maximum temporal shift to consider')
    timematch.add_argument("--domain_specific_bn", type=bool_flag, default=True, help='whether to use domain specific batch normalization')
    timematch.add_argument("--shift_estimator", type=str, default='AM', choices=['AM', 'IS', 'ACC', 'ENT'])
    timematch.add_argument('--run_validation', default=True, type=bool_flag, nargs='?', const=True,
                           help='whether to run validation each epoch; bare flag remains supported')
    timematch.add_argument('--log_target_labels', type=bool_flag, default=True,
                           help='optional true-target monitoring only; never changes the optimization objective')
    timematch.add_argument('--strict_final_student', type=bool_flag, default=False,
                           help='Require and record the completed 20-epoch Student used for final testing')
    timematch.add_argument("--output_student", type=bool_flag, default=True, help='output student or teacher')
    timematch.add_argument('--diagnostic_dir', default=None,
                           help='Optional isolated 0/10/20-epoch Student diagnostic output')
    timematch.add_argument('--diagnostic_log', default=None)
    timematch.add_argument('--diagnostic_task', default=None)
    # Head-local discriminative evidence: off preserves the original TimeMatch.
    timematch.add_argument("--evidence_mode", default="off",
                           choices=["off", "positive", "positive_rank"])
    timematch.add_argument("--evidence_top_fraction", type=float, default=0.30)
    timematch.add_argument('--evidence_structure', choices=['interval', 'top30'], default='interval')
    timematch.add_argument('--evidence_intervention', choices=['mean', 'gate'], default='mean')
    timematch.add_argument('--evidence_gate', type=float, default=0.5)
    timematch.add_argument("--evidence_coverage", type=float, default=0.75)
    timematch.add_argument("--evidence_min_observations", type=int, default=3)
    timematch.add_argument("--evidence_min_outside", type=int, default=2)
    timematch.add_argument("--evidence_warmup_steps", type=int, default=100)
    timematch.add_argument("--evidence_positive_weight", type=float, default=0.10)
    timematch.add_argument("--evidence_rank_weight", type=float, default=0.10)
    timematch.add_argument("--evidence_positive_margin", type=float, default=0.10)
    timematch.add_argument("--evidence_ranking_margin", type=float, default=0.10)
    timematch.add_argument("--evidence_source_min_count", type=int, default=16)
    timematch.add_argument("--evidence_source_positive_rate", type=float, default=0.65)
    timematch.add_argument("--evidence_source_min_contribution", type=float, default=0.05)
    timematch.add_argument("--evidence_source_rank_gap", type=float, default=0.20)

    parser.add_argument('--temporal_adapter', action='store_true')
    timematch.add_argument('--shapelet_finetune_dir')
    timematch.add_argument('--shapelet_reference_only', action='store_true',
                           help='Use the refinement for segment references only; initialize UDA from --weights')
    timematch.add_argument('--adapter_target_only', action='store_true',
                           help='Route source examples around the Adapter during TimeMatch UDA')
    timematch.add_argument('--local_edit_refinement')
    timematch.add_argument('--local_edit_alpha', type=float, default=.10)
    timematch.add_argument('--local_edit_margin', type=float, default=.05)
    timematch.add_argument('--local_edit_max_targets', type=int, default=16)
    timematch.add_argument('--dump_val_logits', action='store_true')
    cfg = parser.parse_args()
    if cfg.temporal_adapter and (cfg.model != 'pseltae' or cfg.method not in (None, 'timematch')
                                 or getattr(cfg, 'm1', False)
                                 or getattr(cfg, 'evidence_mode', 'off') != 'off'):
        parser.error('--temporal_adapter requires PSE-LTAE Source or TimeMatch training')
    if getattr(cfg, 'shapelet_finetune_dir', None) and (
            not cfg.temporal_adapter or not cfg.strict_final_student or not cfg.output_student):
        parser.error('--shapelet_finetune_dir requires the temporal Adapter and final Student evaluation')
    if getattr(cfg, 'shapelet_reference_only', False) and not cfg.shapelet_finetune_dir:
        parser.error('--shapelet_reference_only requires --shapelet_finetune_dir')
    if getattr(cfg, 'adapter_target_only', False) and (not cfg.temporal_adapter or not cfg.domain_specific_bn):
        parser.error('--adapter_target_only requires the temporal Adapter and separate domain passes')
    if getattr(cfg, 'local_edit_refinement', None):
        if (cfg.temporal_adapter or cfg.model != 'pseltae' or not cfg.closed_set
                or not cfg.domain_specific_bn or cfg.with_shift_aug or cfg.evidence_mode != 'off'
                or not cfg.use_focal_loss or not cfg.strict_final_student or not cfg.output_student):
            parser.error('Local edit requires original closed-set PSE-LTAE TimeMatch with separate domain passes, '
                         'Focal Loss, no random date shift, and final Student evaluation')
        if (not 0 < cfg.local_edit_alpha <= 1 or not np.isfinite(cfg.local_edit_margin)
                or cfg.local_edit_margin < 0 or cfg.local_edit_max_targets < 1):
            parser.error('Invalid local edit alpha, margin or target budget')


    # Setup folders based on name
    if cfg.experiment_name is not None:
        cfg.tensorboard_log_dir = os.path.join(cfg.tensorboard_log_dir, cfg.experiment_name)
        cfg.output_dir = os.path.join(cfg.output_dir, cfg.experiment_name)

    os.makedirs(cfg.output_dir, exist_ok=True)
    for fold in range(cfg.num_folds):
        os.makedirs(os.path.join(cfg.output_dir, 'fold_{}'.format(fold)), exist_ok=True)


    # write training config to file
    if not cfg.eval:
        with open(os.path.join(cfg.output_dir, 'train_config.json'), 'w') as f:
            f.write(json.dumps(vars(cfg), indent=4))
    print(cfg)
    main(cfg)
