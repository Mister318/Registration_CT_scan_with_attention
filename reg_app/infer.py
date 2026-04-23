from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .config import load_config
from .data_io import guess_patient_files, load_volume, save_volume
from .spatial import resize_flow, warp_volume
from .model import DiffeomorphicRegistrationNet


def preprocess_volume(arr: np.ndarray, cfg: Dict[str, Any]) -> torch.Tensor:
    clip = cfg['data'].get('clip_hu', [-150, 250])
    if clip is not None:
        arr = np.clip(arr, clip[0], clip[1])
    norm = cfg['data'].get('normalization', 'zscore')
    if norm == 'zscore':
        mean = arr.mean()
        std = arr.std()
        if std < 1e-6:
            std = 1.0
        arr = (arr - mean) / std
    elif norm == 'minmax':
        mn, mx = arr.min(), arr.max()
        if mx - mn > 1e-6:
            arr = (arr - mn) / (mx - mn)
    resize = tuple(int(v) for v in cfg['data'].get('resize', [96, 128, 128]))
    t = torch.from_numpy(arr.astype(np.float32))[None, None]
    t = F.interpolate(t, size=resize, mode='trilinear', align_corners=False)
    return t.squeeze(0)


def save_preview(fixed: np.ndarray, warped_list: List[np.ndarray], out_path: str) -> str:
    z = fixed.shape[0] // 2
    cols = 1 + len(warped_list)
    plt.figure(figsize=(4 * cols, 4))
    plt.subplot(1, cols, 1)
    plt.imshow(fixed[z], cmap='gray')
    plt.title('Fixed (venous)')
    plt.axis('off')
    for i, w in enumerate(warped_list, start=2):
        plt.subplot(1, cols, i)
        plt.imshow(w[z], cmap='gray')
        plt.title(f'Warped #{i-1}')
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


@torch.no_grad()
def run_inference(
    config_path: str,
    checkpoint_path: str,
    patient_dir: Optional[str] = None,
    arterial_path: Optional[str] = None,
    venous_path: Optional[str] = None,
    delayed_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if patient_dir:
        guessed = guess_patient_files(patient_dir)
        arterial_path = arterial_path or guessed.get('arterial')
        venous_path = venous_path or guessed.get('venous')
        delayed_path = delayed_path or guessed.get('delayed')

    if not arterial_path or not venous_path or not delayed_path:
        raise ValueError('Нужно передать patient_dir или явные пути arterial/venous/delayed')

    arterial_np, arterial_meta = load_volume(arterial_path)
    venous_np, venous_meta = load_volume(venous_path)
    delayed_np, delayed_meta = load_volume(delayed_path)

    arterial_t = preprocess_volume(arterial_np, cfg)
    venous_t = preprocess_volume(venous_np, cfg)
    delayed_t = preprocess_volume(delayed_np, cfg)
    phases = torch.stack([arterial_t, venous_t, delayed_t], dim=0)[None].to(device)

    model = DiffeomorphicRegistrationNet(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    outputs = model(phases)

    target_shape = venous_np.shape
    fixed_orig = torch.from_numpy(venous_np.astype(np.float32))[None, None].to(device)
    moving_orig = [
        torch.from_numpy(arterial_np.astype(np.float32))[None, None].to(device),
        torch.from_numpy(delayed_np.astype(np.float32))[None, None].to(device),
    ]

    warped_orig_np = []
    flow_paths = []
    if output_dir is None:
        output_dir = str(Path(checkpoint_path).resolve().parent.parent / 'inference_output')
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (flow, moving) in enumerate(zip(outputs['flows'], moving_orig)):
        up_flow = resize_flow(flow, target_shape)
        if moving.shape[2:] != target_shape:
            moving = F.interpolate(moving, size=target_shape, mode='trilinear', align_corners=False)
        warped = warp_volume(moving, up_flow, mode='bilinear')
        warped_np = warped.squeeze().cpu().numpy()
        warped_orig_np.append(warped_np)

        phase_name = 'arterial_to_venous' if idx == 0 else 'delayed_to_venous'
        warp_path = out_dir / f'warped_{phase_name}.nii.gz'
        flow_path = out_dir / f'flow_{phase_name}.npy'
        try:
            save_volume(warped_np.astype(np.float32), venous_meta, warp_path)
        except Exception:
            warp_path = out_dir / f'warped_{phase_name}.npy'
            save_volume(warped_np.astype(np.float32), venous_meta, warp_path)
        np.save(flow_path, up_flow.squeeze(0).cpu().numpy())
        flow_paths.append(str(flow_path))

    preview_path = out_dir / 'preview.png'
    save_preview(venous_np, warped_orig_np, str(preview_path))

    report = {
        'output_dir': str(out_dir),
        'warped_arterial': str((out_dir / 'warped_arterial_to_venous.nii.gz') if (out_dir / 'warped_arterial_to_venous.nii.gz').exists() else (out_dir / 'warped_arterial_to_venous.npy')),
        'warped_delayed': str((out_dir / 'warped_delayed_to_venous.nii.gz') if (out_dir / 'warped_delayed_to_venous.nii.gz').exists() else (out_dir / 'warped_delayed_to_venous.npy')),
        'flow_paths': flow_paths,
        'preview_png': str(preview_path),
    }
    with open(out_dir / 'report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run standalone inference for multiphase CT registration')
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--patient_dir', default=None)
    parser.add_argument('--arterial', default=None)
    parser.add_argument('--venous', default=None)
    parser.add_argument('--delayed', default=None)
    parser.add_argument('--output_dir', default=None)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    run_inference(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        patient_dir=args.patient_dir,
        arterial_path=args.arterial,
        venous_path=args.venous,
        delayed_path=args.delayed,
        output_dir=args.output_dir,
    )


if __name__ == '__main__':
    main()
