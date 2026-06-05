from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import get_experiment_dir, load_config, save_config
from .dataset import MultiPhaseRegistrationDataset, set_split_column
from .losses import RegistrationLoss
from .metrics import compute_registration_metrics
from .model import DiffeomorphicRegistrationNet



def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out



def prepare_manifest_and_config(cfg: Dict[str, Any], exp_dir: Path) -> Dict[str, Any]:
    manifest_path = Path(cfg['data']['manifest_path'])
    df = pd.read_csv(manifest_path)
    df = set_split_column(
        df,
        cfg['data'].get('train_ratio', 0.7),
        cfg['data'].get('val_ratio', 0.15),
        cfg['data'].get('test_ratio', 0.15),
        cfg['experiment'].get('seed', 42),
    )
    used_manifest = exp_dir / 'manifest_with_splits.csv'
    df.to_csv(used_manifest, index=False)
    used_cfg = json.loads(json.dumps(cfg))
    used_cfg['data']['manifest_path'] = str(used_manifest)
    save_config(used_cfg, exp_dir / 'used_config.yaml')
    return used_cfg



def create_loaders(cfg: Dict[str, Any]) -> Tuple[DataLoader, DataLoader]:
    train_ds = MultiPhaseRegistrationDataset(cfg['data']['manifest_path'], cfg, split='train')
    val_ds = MultiPhaseRegistrationDataset(cfg['data']['manifest_path'], cfg, split='val')
    loader_kwargs = dict(
        batch_size=int(cfg['data'].get('batch_size', 1)),
        num_workers=int(cfg['data'].get('num_workers', 0)),
        pin_memory=bool(cfg['data'].get('pin_memory', False)),
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader



def compute_selection_score(metrics: Dict[str, float], selection_metric: str) -> float:
    if selection_metric in metrics and metrics[selection_metric] == metrics[selection_metric]:
        return float(metrics[selection_metric])
    tumor_soft = metrics.get('mean_tumor_soft_dice', float('nan'))
    if tumor_soft == tumor_soft:
        return float(tumor_soft)
    tumor = metrics.get('mean_tumor_dice', float('nan'))
    if tumor == tumor:
        return float(tumor)
    return float(metrics.get('mean_ncc', 0.0) - metrics.get('mean_foldings', 0.0))



def infer_selection_mode(selection_metric: str, requested_mode: str) -> str:
    mode = str(requested_mode).lower().strip()
    if mode in {'min', 'max'}:
        return mode
    name = str(selection_metric).lower()
    minimize_tokens = ('loss', 'error', 'fold', 'smooth', 'distance', 'penalty')
    return 'min' if any(token in name for token in minimize_tokens) else 'max'



def is_better_score(current: float, best: float, mode: str) -> bool:
    if current != current:
        return False
    if best != best:
        return True
    if mode == 'min':
        return current < best
    return current > best



def mean_dict(dicts: List[Dict[str, float]]) -> Dict[str, float]:
    if not dicts:
        return {}
    keys = sorted({k for d in dicts for k in d.keys()})
    out: Dict[str, float] = {}
    for key in keys:
        vals = [float(d[key]) for d in dicts if key in d and d[key] == d[key]]
        out[key] = float(sum(vals) / len(vals)) if vals else float('nan')
    return out



def train_one_epoch(
    model: DiffeomorphicRegistrationNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: RegistrationLoss,
    device: torch.device,
    amp: bool,
    scaler: torch.amp.GradScaler,
) -> Dict[str, float]:
    model.train()
    running: List[Dict[str, float]] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
            outputs = model(batch['phases'])
            loss, components = loss_fn(outputs, batch)
        if amp and device.type == 'cuda':
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        step_metrics = {k: float(v.item()) for k, v in components.items()}
        running.append(step_metrics)
    return mean_dict(running)


@torch.no_grad()
def evaluate(
    model: DiffeomorphicRegistrationNet,
    loader: DataLoader,
    loss_fn: RegistrationLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    losses: List[Dict[str, float]] = []
    metrics: List[Dict[str, float]] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch['phases'])
        _, components = loss_fn(outputs, batch)
        losses.append({f'loss_{k}': float(v.item()) for k, v in components.items()})
        metrics.append(compute_registration_metrics(outputs, batch))
    out = mean_dict(losses)
    out.update(mean_dict(metrics))
    return out



def plot_history(history_df: pd.DataFrame, out_path: Path) -> None:
    if history_df.empty:
        return
    plt.figure(figsize=(10, 6))
    if 'train_total' in history_df.columns:
        plt.plot(history_df['epoch'], history_df['train_total'], label='train_total')
    if 'val_loss_total' in history_df.columns:
        plt.plot(history_df['epoch'], history_df['val_loss_total'], label='val_total')
    if 'val_mean_tumor_dice' in history_df.columns:
        plt.plot(history_df['epoch'], history_df['val_mean_tumor_dice'], label='val_tumor_dice')
    #if 'val_mean_tumor_soft_dice' in history_df.columns:
        #plt.plot(history_df['epoch'], history_df['val_mean_tumor_soft_dice'], label='val_tumor_soft_dice')
    if 'val_mean_ncc' in history_df.columns:
        plt.plot(history_df['epoch'], history_df['val_mean_ncc'], label='val_ncc')
    #if 'val_mean_displacement' in history_df.columns:
        #plt.plot(history_df['epoch'], history_df['val_mean_displacement'], label='val_displacement')
    plt.xlabel('Epoch')
    plt.ylabel('Metric')
    plt.title('Training history')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()



def save_checkpoint(
    path: Path,
    model: DiffeomorphicRegistrationNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_score: float,
    cfg: Dict[str, Any],
    monitor_name: str | None = None,
    monitor_value: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epoch': epoch,
        'best_score': best_score,
        'config': cfg,
    }
    if monitor_name is not None:
        state['monitor_name'] = monitor_name
    if monitor_value is not None:
        state['monitor_value'] = monitor_value
    torch.save(state, path)



def run_training(config_path: str) -> Dict[str, Any]:
    cfg = load_config(config_path)
    seed_everything(int(cfg['experiment'].get('seed', 42)))
    exp_dir = get_experiment_dir(cfg)
    exp_dir.mkdir(parents=True, exist_ok=True)
    used_cfg = prepare_manifest_and_config(cfg, exp_dir)

    print(f'Эксперимент: {used_cfg["experiment"]["name"]}', flush=True)
    print(f'Выходная папка: {exp_dir}', flush=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Устройство: {device}', flush=True)

    train_loader, val_loader = create_loaders(used_cfg)
    print(f'Train batches: {len(train_loader)} | Val batches: {len(val_loader)}', flush=True)  #  

    model = DiffeomorphicRegistrationNet(used_cfg).to(device)
    loss_fn = RegistrationLoss(used_cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(used_cfg['training'].get('learning_rate', 1e-4)),
        weight_decay=float(used_cfg['training'].get('weight_decay', 1e-5)),
    )
    scaler = torch.amp.GradScaler('cuda', enabled=bool(used_cfg['training'].get('amp', True)) and device.type == 'cuda')

    epochs = int(used_cfg['training'].get('epochs', 80))
    save_every = int(used_cfg['training'].get('save_every', 10))
    patience = int(used_cfg['training'].get('early_stopping_patience', 30))
    selection_metric = str(used_cfg['training'].get('selection_metric', 'mean_tumor_dice'))
    selection_mode = infer_selection_mode(selection_metric, str(used_cfg['training'].get('selection_metric_mode', 'auto')))

    history_rows: List[Dict[str, float]] = []
    best_score = float('inf') if selection_mode == 'min' else -float('inf')
    best_epoch = 0
    best_loss = float('inf')
    best_loss_epoch = 0
    patience_left = patience

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            amp=bool(used_cfg['training'].get('amp', True)),
            scaler=scaler,
        )
        val_metrics = evaluate(model, val_loader, loss_fn, device)
        score = compute_selection_score(val_metrics, selection_metric)
        monitored_loss = float(val_metrics.get('loss_total', float('nan')))

        is_best_metric = is_better_score(score, best_score, selection_mode)
        if is_best_metric:
            best_score = score
            best_epoch = epoch
            patience_left = patience
            save_checkpoint(
                exp_dir / 'checkpoints' / 'best.pt',
                model,
                optimizer,
                epoch,
                best_score,
                used_cfg,
                monitor_name=selection_metric,
                monitor_value=score,
            )
            save_checkpoint(
                exp_dir / 'checkpoints' / 'best_metric.pt',
                model,
                optimizer,
                epoch,
                best_score,
                used_cfg,
                monitor_name=selection_metric,
                monitor_value=score,
            )
        else:
            patience_left -= 1

        if monitored_loss == monitored_loss and monitored_loss < best_loss:
            best_loss = monitored_loss
            best_loss_epoch = epoch
            save_checkpoint(
                exp_dir / 'checkpoints' / 'best_loss.pt',
                model,
                optimizer,
                epoch,
                best_loss,
                used_cfg,
                monitor_name='loss_total',
                monitor_value=best_loss,
            )

        save_checkpoint(
            exp_dir / 'checkpoints' / 'last.pt',
            model,
            optimizer,
            epoch,
            best_score,
            used_cfg,
            monitor_name=selection_metric,
            monitor_value=score,
        )
        if save_every > 0 and epoch % save_every == 0:
            save_checkpoint(
                exp_dir / 'checkpoints' / f'epoch_{epoch:04d}.pt',
                model,
                optimizer,
                epoch,
                best_score,
                used_cfg,
                monitor_name=selection_metric,
                monitor_value=score,
            )

        row: Dict[str, float] = {'epoch': float(epoch), 'selection_score': float(score)}
        for k, v in train_metrics.items():
            row[f'train_{k}'] = float(v)
        for k, v in val_metrics.items():
            row[f'val_{k}'] = float(v)
        history_rows.append(row)
        history_df = pd.DataFrame(history_rows)
        history_df.to_csv(exp_dir / 'history.csv', index=False)
        plot_history(history_df, exp_dir / 'history.png')

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_total={train_metrics.get('total', float('nan')):.4f} | "
            f"val_total={val_metrics.get('loss_total', float('nan')):.4f} | "
            f"val_tumor_dice={val_metrics.get('mean_tumor_dice', float('nan')):.4f} | "
            #f"val_tumor_soft={val_metrics.get('mean_tumor_soft_dice', float('nan')):.4f} | "
            f"val_ncc={val_metrics.get('mean_ncc', float('nan')):.4f} | "
            f"val_disp={val_metrics.get('mean_displacement', float('nan')):.4f} | "
            f"val_foldings={val_metrics.get('mean_foldings', float('nan')):.6f} | "
            f"{selection_metric}={score:.4f} ({selection_mode}) | "
            f"best_metric={best_score:.4f} @ {best_epoch} | "
            f"best_loss={best_loss:.4f} @ {best_loss_epoch} | "
            f"time={elapsed:.1f}s",
            flush=True,
        )

        if patience_left <= 0:
            print(f'Ранняя остановка: patience исчерпан на эпохе {epoch}', flush=True)
            break

    summary = {
        'selection_metric': selection_metric,
        'selection_metric_mode': selection_mode,
        'best_score': best_score,
        'best_epoch': best_epoch,
        'best_checkpoint': str(exp_dir / 'checkpoints' / 'best.pt'),
        'best_metric_checkpoint': str(exp_dir / 'checkpoints' / 'best_metric.pt'),
        'best_loss': best_loss,
        'best_loss_epoch': best_loss_epoch,
        'best_loss_checkpoint': str(exp_dir / 'checkpoints' / 'best_loss.pt'),
        'last_checkpoint': str(exp_dir / 'checkpoints' / 'last.pt'),
        'experiment_dir': str(exp_dir),
        'used_config': str(exp_dir / 'used_config.yaml'),
        'history_csv': str(exp_dir / 'history.csv'),
        'history_png': str(exp_dir / 'history.png'),
    }
    with open(exp_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('Обучение завершено.', flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary



def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Train standalone multiphase CT registration model')
    parser.add_argument('--config', required=True, help='Path to YAML config')
    return parser



def main() -> None:
    args = build_argparser().parse_args()
    run_training(args.config)


if __name__ == '__main__':
    main()
