import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.data.hyperkvasir_tar_dataset import HyperKvasirClassificationDataset
from src.data.transforms import build_cls_eval_transform, build_cls_train_transform
from src.models.classifier import SigLIP2Classifier
from src.utils import autocast_context, cosine_scheduler, load_yaml, save_json, set_seed


def evaluate(model, loader, device, precision, id2label):
    model.eval()
    ys, preds, probs_all = [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc='val', leave=False):
            x = batch['image'].to(device, non_blocking=True)
            y = batch['label'].numpy().tolist()
            with autocast_context(precision):
                logits = model(x)
            prob = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            pred = prob.argmax(axis=1).tolist()
            ys.extend(y)
            preds.extend(pred)
            probs_all.append(prob)
    metrics = {
        'accuracy': accuracy_score(ys, preds),
        'micro_f1': f1_score(ys, preds, average='micro'),
        'macro_f1': f1_score(ys, preds, average='macro'),
        'macro_precision': precision_score(ys, preds, average='macro', zero_division=0),
        'macro_recall': recall_score(ys, preds, average='macro', zero_division=0),
        'mcc': matthews_corrcoef(ys, preds),
    }
    labels = [id2label[i] for i in range(len(id2label))]
    report = classification_report(ys, preds, target_names=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(ys, preds)
    return metrics, report, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get('seed', 42))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = Path(cfg['paths']['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / 'config_resolved.json')

    image_size = cfg['model']['image_size']
    split_csv = cfg['paths']['split_csv']
    data_root = cfg['paths']['data_root']

    # Build label map from full split file so all classes are stable.
    full = pd.read_csv(split_csv)
    labels = sorted(full['label'].unique().tolist())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    save_json(label2id, out_dir / 'label2id.json')
    save_json(id2label, out_dir / 'id2label.json')

    train_ds = HyperKvasirClassificationDataset(split_csv, data_root, 'train', build_cls_train_transform(image_size), label2id)
    val_ds = HyperKvasirClassificationDataset(split_csv, data_root, 'val', build_cls_eval_transform(image_size), label2id)

    sampler = None
    shuffle = True
    if cfg['optim'].get('use_class_balanced_sampler', False):
        counts = train_ds.df['label'].map(label2id).value_counts().to_dict()
        weights = [1.0 / np.sqrt(counts[label2id[l]]) for l in train_ds.df['label'].tolist()]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False

    train_loader = DataLoader(train_ds, batch_size=cfg['optim']['batch_size'], shuffle=shuffle, sampler=sampler, num_workers=cfg['optim']['num_workers'], pin_memory=True, drop_last=True, persistent_workers=cfg['optim']['num_workers'] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg['optim']['batch_size'], shuffle=False, num_workers=cfg['optim']['num_workers'], pin_memory=True, persistent_workers=cfg['optim']['num_workers'] > 0)

    model = SigLIP2Classifier(cfg['model']['model_name'], num_classes=len(labels), dropout=cfg['model']['dropout']).to(device)
    lejepa_path = cfg['paths'].get('lejepa_checkpoint')
    if lejepa_path and Path(lejepa_path).exists():
        missing, unexpected = model.load_lejepa_encoder(lejepa_path, strict=False)
        print(f'Loaded LeJEPA encoder from {lejepa_path}')
        print(f'missing={len(missing)}, unexpected={len(unexpected)}')
    else:
        print(f'WARNING: LeJEPA checkpoint not found: {lejepa_path}; using original pretrained encoder.')

    opt = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': float(cfg['optim']['backbone_lr'])},
        {'params': model.head.parameters(), 'lr': float(cfg['optim']['head_lr'])},
    ], weight_decay=float(cfg['optim']['weight_decay']))
    total_steps = len(train_loader) * cfg['optim']['epochs']
    warmup_steps = int(total_steps * cfg['optim']['warmup_ratio'])
    sched_back = cosine_scheduler(float(cfg['optim']['backbone_lr']), float(cfg['optim']['backbone_lr']) * 0.1, total_steps, warmup_steps)
    sched_head = cosine_scheduler(float(cfg['optim']['head_lr']), float(cfg['optim']['head_lr']) * 0.1, total_steps, warmup_steps)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=float(cfg['optim']['label_smoothing']))
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg['optim']['precision'] == 'fp16' and device == 'cuda'))

    history, best_metric = [], -1
    global_step = 0
    for epoch in range(1, cfg['optim']['epochs'] + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f'epoch {epoch}')
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(pbar):
            opt.param_groups[0]['lr'] = sched_back(global_step)
            opt.param_groups[1]['lr'] = sched_head(global_step)
            x = batch['image'].to(device, non_blocking=True)
            y = batch['label'].to(device, non_blocking=True)
            with autocast_context(cfg['optim']['precision']):
                logits = model(x)
                loss = loss_fn(logits, y) / cfg['optim']['grad_accum']
            scaler.scale(loss).backward()
            if (i + 1) % cfg['optim']['grad_accum'] == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()) * cfg['optim']['grad_accum'])
            global_step += 1
            pbar.set_postfix(loss=np.mean(losses[-20:]))

        metrics, report, cm = evaluate(model, val_loader, device, cfg['optim']['precision'], id2label)
        metrics['epoch'] = epoch
        metrics['train_loss'] = float(np.mean(losses))
        history.append(metrics)
        print(metrics)
        save_json(history, out_dir / 'history.json')
        save_json(metrics, out_dir / f'val_epoch_{epoch}_metrics.json')
        save_json(report, out_dir / f'val_epoch_{epoch}_classification_report.json')
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / f'val_epoch_{epoch}_confusion_matrix.csv')

        key = cfg['optim']['save_metric']
        if metrics[key] > best_metric:
            best_metric = metrics[key]
            torch.save({'epoch': epoch, 'model': model.state_dict(), 'metrics': metrics, 'label2id': label2id, 'id2label': id2label}, out_dir / 'best.pt')
            save_json(metrics, out_dir / 'best_metrics.json')
        torch.save({'epoch': epoch, 'model': model.state_dict(), 'metrics': metrics, 'label2id': label2id, 'id2label': id2label}, out_dir / 'last.pt')

    print(f'Done. best {cfg["optim"]["save_metric"]}={best_metric:.6f}, out_dir={out_dir}')


if __name__ == '__main__':
    main()
