import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from src.data.megabank_tar_dataset import MegaBankLeJEPADataset
from src.data.transforms import build_lejepa_transform
from src.losses.lejepa_loss import predictive_loss
from src.losses.sigreg_loss import SIGRegLoss
from src.models.siglip2_encoder import SigLIP2ImageEncoder, MLPredictor
from src.utils import autocast_context, cosine_scheduler, load_yaml, save_json, set_seed


def save_checkpoint(out_dir, name, step, encoder, predictor, optimizer, history, best_loss):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        'step': step,
        'encoder': encoder.state_dict(),
        'predictor': predictor.state_dict(),
        'optimizer': optimizer.state_dict(),
        'history': history,
        'best_loss': best_loss,
    }
    torch.save(ckpt, out_dir / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--max_rows', type=int, default=None, help='debug only')
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg.get('seed', 42))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = Path(cfg['paths']['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / 'config_resolved.json')

    transform = build_lejepa_transform(cfg)
    ds = MegaBankLeJEPADataset(
        metadata_csv=cfg['paths']['metadata_csv'],
        data_root=cfg['paths']['data_root'],
        transform_view1=transform,
        transform_view2=transform,
        max_rows=args.max_rows,
    )
    dl = DataLoader(
        ds,
        batch_size=cfg['optim']['batch_size'],
        sampler=RandomSampler(ds, replacement=True, num_samples=cfg['optim']['max_steps'] * cfg['optim']['batch_size']),
        num_workers=cfg['optim']['num_workers'],
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg['optim']['num_workers'] > 0,
    )

    encoder = SigLIP2ImageEncoder(cfg['model']['model_name']).to(device)
    dim = encoder.hidden_size
    predictor = MLPredictor(
        dim=dim,
        hidden_dim=cfg['model']['predictor_hidden_dim'],
        layers=cfg['model']['predictor_layers'],
        dropout=cfg['model'].get('dropout', 0.0),
    ).to(device)
    sigreg = SIGRegLoss(
        num_directions=cfg['loss']['sigreg_num_directions'],
        num_frequencies=cfg['loss']['sigreg_num_frequencies'],
        min_freq=cfg['loss']['sigreg_min_freq'],
        max_freq=cfg['loss']['sigreg_max_freq'],
    ).to(device)

    opt = torch.optim.AdamW([
        {'params': encoder.parameters(), 'lr': float(cfg['optim']['lr'])},
        {'params': predictor.parameters(), 'lr': float(cfg['optim']['predictor_lr'])},
    ], weight_decay=float(cfg['optim']['weight_decay']))
    sched_enc = cosine_scheduler(float(cfg['optim']['lr']), float(cfg['optim']['lr']) * 0.1, cfg['optim']['max_steps'], cfg['optim']['warmup_steps'])
    sched_pred = cosine_scheduler(float(cfg['optim']['predictor_lr']), float(cfg['optim']['predictor_lr']) * 0.1, cfg['optim']['max_steps'], cfg['optim']['warmup_steps'])

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg['optim']['precision'] == 'fp16' and device == 'cuda'))
    history = []
    best_loss = float('inf')
    step = 0
    opt.zero_grad(set_to_none=True)

    pbar = tqdm(dl, total=cfg['optim']['max_steps'], desc='LeJEPA')
    for batch in pbar:
        if step >= cfg['optim']['max_steps']:
            break
        for g in opt.param_groups:
            if g is opt.param_groups[0]:
                g['lr'] = sched_enc(step)
            else:
                g['lr'] = sched_pred(step)

        v1 = batch['view1'].to(device, non_blocking=True)
        v2 = batch['view2'].to(device, non_blocking=True)
        with autocast_context(cfg['optim']['precision']):
            z1 = encoder(v1)
            z2 = encoder(v2)
            p1 = predictor(z1)
            p2 = predictor(z2)
            loss_pred = predictive_loss(p1, z2, p2, z1, cfg['loss']['predictive'])
            loss_sig = 0.5 * (sigreg(z1) + sigreg(z2))
            loss = loss_pred + float(cfg['loss']['sigreg_lambda']) * loss_sig
            loss_for_backward = loss / cfg['optim']['grad_accum']

        scaler.scale(loss_for_backward).backward()
        if (step + 1) % cfg['optim']['grad_accum'] == 0:
            if cfg['optim']['grad_clip'] is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), cfg['optim']['grad_clip'])
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        rec = {
            'step': step + 1,
            'loss': float(loss.detach().cpu()),
            'loss_pred': float(loss_pred.detach().cpu()),
            'loss_sigreg': float(loss_sig.detach().cpu()),
            'lr_encoder': opt.param_groups[0]['lr'],
            'lr_predictor': opt.param_groups[1]['lr'],
        }
        history.append(rec)
        if rec['loss'] < best_loss:
            best_loss = rec['loss']
            save_checkpoint(out_dir, 'best.pt', step + 1, encoder, predictor, opt, history, best_loss)

        if (step + 1) % cfg['logging']['log_every'] == 0:
            pbar.set_postfix(loss=rec['loss'], pred=rec['loss_pred'], sig=rec['loss_sigreg'])
            save_json(history, out_dir / 'history.json')

        if (step + 1) % cfg['logging']['save_every'] == 0:
            save_checkpoint(out_dir, f'step_{step+1}.pt', step + 1, encoder, predictor, opt, history, best_loss)
            save_checkpoint(out_dir, 'last.pt', step + 1, encoder, predictor, opt, history, best_loss)
            save_json(history, out_dir / 'history.json')

        step += 1

    save_checkpoint(out_dir, 'last.pt', step, encoder, predictor, opt, history, best_loss)
    save_json(history, out_dir / 'history.json')
    save_json({'best_loss': best_loss, 'last_step': step}, out_dir / 'summary.json')
    print(f'Done. best_loss={best_loss:.6f}, out_dir={out_dir}')


if __name__ == '__main__':
    main()
