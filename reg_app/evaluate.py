from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import load_config
from .dataset import MultiPhaseRegistrationDataset
from .losses import RegistrationLoss
from .metrics import compute_registration_metrics
from .model import DiffeomorphicRegistrationNet
from .train import move_batch_to_device


@torch.no_grad()
def run_evaluation(config_path: str, checkpoint_path: str, split: str = 'test') -> Dict[str, Any]:
    cfg = load_config(config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds = MultiPhaseRegistrationDataset(cfg['data']['manifest_path'], cfg, split=split)
    loader = DataLoader(
        ds,
        batch_size=int(cfg['data'].get('batch_size', 1)),
        shuffle=False,
        num_workers=int(cfg['data'].get('num_workers', 0)),
        pin_memory=bool(cfg['data'].get('pin_memory', False)),
    )

    model = DiffeomorphicRegistrationNet(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    loss_fn = RegistrationLoss(cfg)

    per_patient: List[Dict[str, Any]] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch['phases'])
        _, loss_components = loss_fn(outputs, batch)
        metrics = compute_registration_metrics(outputs, batch)
        row = {'patient_id': batch['patient_id'][0] if isinstance(batch['patient_id'], list) else batch['patient_id']}
        row.update({f'loss_{k}': float(v.item()) for k, v in loss_components.items()})
        row.update(metrics)
        per_patient.append(row)

    df = pd.DataFrame(per_patient)
    numeric_cols = [c for c in df.columns if c != 'patient_id']
    summary = {col: float(df[col].dropna().mean()) for col in numeric_cols}

    out_dir = Path(checkpoint_path).resolve().parent.parent / f'eval_{split}'
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / 'metrics_per_patient.csv'
    json_path = out_dir / 'metrics_summary.json'
    df.to_csv(csv_path, index=False)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    result = {
        'split': split,
        'summary': summary,
        'per_patient_csv': str(csv_path),
        'summary_json': str(json_path),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Evaluate standalone multiphase CT registration model')
    parser.add_argument('--config', required=True, help='Path to YAML config')
    parser.add_argument('--checkpoint', required=True, help='Path to checkpoint .pt')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test', 'all'])
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    run_evaluation(args.config, args.checkpoint, split=args.split)


if __name__ == '__main__':
    main()
