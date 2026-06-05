from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .data_io import load_volume


DEFAULT_PHASES = ['arterial', 'venous', 'delayed']


def set_split_column(df: pd.DataFrame, train_ratio: float, val_ratio: float, test_ratio: float, seed: int = 42) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    if 'split' in df.columns and df['split'].notna().all():
        return df
    rng = np.random.default_rng(seed)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    n = len(df)
    if n == 0:
        df['split'] = []
        return df

    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=float)
    ratios = ratios / ratios.sum() if ratios.sum() > 0 else np.array([1.0, 0.0, 0.0])
    n_train = max(1, int(round(n * ratios[0])))
    n_val = int(round(n * ratios[1]))
    n_test = n - n_train - n_val

    while n_test < 0:
        if n_val > 0:
            n_val -= 1
        else:
            n_train -= 1
        n_test = n - n_train - n_val

    if ratios[1] > 0 and n >= 2 and n_val == 0:
        if n_train > 1:
            n_train -= 1
            n_val += 1
        elif n_test > 0:
            n_test -= 1
            n_val += 1
    if ratios[2] > 0 and n >= 3 and n_test == 0:
        if n_train > 1:
            n_train -= 1
            n_test += 1
        elif n_val > 1:
            n_val -= 1
            n_test += 1

    while n_train + n_val + n_test < n:
        n_train += 1
    while n_train + n_val + n_test > n:
        if n_train > 1:
            n_train -= 1
        elif n_test > 0:
            n_test -= 1
        else:
            n_val -= 1

    split = np.empty(n, dtype=object)
    split[indices[:n_train]] = 'train'
    split[indices[n_train:n_train + n_val]] = 'val'
    split[indices[n_train + n_val:n_train + n_val + n_test]] = 'test'
    df['split'] = split
    return df


def resize_tensor_3d(tensor: torch.Tensor, size: Tuple[int, int, int], mode: str) -> torch.Tensor:
    align = False if mode in {'trilinear', 'bilinear'} else None
    if align is None:
        return F.interpolate(tensor, size=size, mode=mode)
    return F.interpolate(tensor, size=size, mode=mode, align_corners=False)


def preprocess_volume(arr: np.ndarray, clip_hu: Optional[Tuple[float, float]], normalization: str) -> np.ndarray:
    x = arr.astype(np.float32)
    if clip_hu is not None:
        x = np.clip(x, clip_hu[0], clip_hu[1])
    if normalization == 'zscore':
        mean = float(x.mean())
        std = float(x.std())
        if std < 1e-6:
            std = 1.0
        x = (x - mean) / std
    elif normalization == 'minmax':
        mn, mx = float(x.min()), float(x.max())
        if mx - mn < 1e-6:
            x = x * 0.0
        else:
            x = (x - mn) / (mx - mn)
    return x.astype(np.float32)


def prepare_phase(arr: np.ndarray, out_size: Tuple[int, int, int], clip_hu: Optional[Tuple[float, float]], normalization: str) -> torch.Tensor:
    x = preprocess_volume(arr, clip_hu, normalization)
    t = torch.from_numpy(x)[None, None]
    t = resize_tensor_3d(t, out_size, mode='trilinear')
    return t.squeeze(0)


def prepare_mask(arr: np.ndarray, out_size: Tuple[int, int, int]) -> torch.Tensor:
    x = (arr > 0).astype(np.float32)
    t = torch.from_numpy(x)[None, None]
    t = resize_tensor_3d(t, out_size, mode='nearest')
    return t.squeeze(0)


class MultiPhaseRegistrationDataset(Dataset):
    def __init__(self, manifest_path: str | Path, cfg: Dict, split: str = 'train') -> None:
        self.cfg = cfg
        self.phase_names: List[str] = cfg['data'].get('phase_names', DEFAULT_PHASES)
        self.fixed_phase: str = cfg['data'].get('fixed_phase', 'venous')
        self.resize = tuple(int(v) for v in cfg['data'].get('resize', [96, 128, 128]))
        clip = cfg['data'].get('clip_hu', [-150, 250])
        self.clip_hu = None if clip is None else (float(clip[0]), float(clip[1]))
        self.normalization = cfg['data'].get('normalization', 'zscore')
        self.split = split

        manifest = pd.read_csv(manifest_path)
        manifest = set_split_column(
            manifest,
            cfg['data'].get('train_ratio', 0.7),
            cfg['data'].get('val_ratio', 0.15),
            cfg['data'].get('test_ratio', 0.15),
            cfg['experiment'].get('seed', 42),
        )
        if split in {'train', 'val', 'test'}:
            self.df = manifest[manifest['split'] == split].reset_index(drop=True)
        else:
            self.df = manifest.reset_index(drop=True)
        if len(self.df) == 0:
            raise RuntimeError(f'Для split={split} не найдено ни одного пациента')

    def __len__(self) -> int:
        return len(self.df)

    def _safe_load(self, path: Optional[str], is_mask: bool = False):
        if path is None or (isinstance(path, float) and math.isnan(path)):
            return None, None
        if not str(path).strip():
            return None, None
        arr, meta = load_volume(path)
        if is_mask:
            return prepare_mask(arr, self.resize), meta
        return prepare_phase(arr, self.resize, self.clip_hu, self.normalization), meta

    def __getitem__(self, index: int) -> Dict:
        row = self.df.iloc[index]
        patient_id = str(row['patient_id'])
        phase_tensors = []
        phase_meta: Dict[str, Dict] = {}
        liver_masks = []
        tumor_masks = []
        liver_available = []
        tumor_available = []

        for phase in self.phase_names:
            vol_t, meta = self._safe_load(row.get(phase), is_mask=False)
            if vol_t is None:
                raise RuntimeError(f'У пациента {patient_id} отсутствует фаза {phase}')
            phase_tensors.append(vol_t)
            phase_meta[phase] = meta or {}

            liver_t, _ = self._safe_load(row.get(f'{phase}_liver_mask'), is_mask=True)
            tumor_t, _ = self._safe_load(row.get(f'{phase}_tumor_mask'), is_mask=True)
            if liver_t is None:
                liver_t = torch.zeros_like(vol_t)
                liver_available.append(0.0)
            else:
                liver_available.append(1.0)
            if tumor_t is None:
                tumor_t = torch.zeros_like(vol_t)
                tumor_available.append(0.0)
            else:
                tumor_available.append(1.0)
            liver_masks.append(liver_t)
            tumor_masks.append(tumor_t)

        phases = torch.stack(phase_tensors, dim=0)
        liver_masks_t = torch.stack(liver_masks, dim=0)
        tumor_masks_t = torch.stack(tumor_masks, dim=0)
        return {
            'patient_id': patient_id,
            'phases': phases,
            'liver_masks': liver_masks_t,
            'tumor_masks': tumor_masks_t,
            'liver_available': torch.tensor(liver_available, dtype=torch.float32),
            'tumor_available': torch.tensor(tumor_available, dtype=torch.float32),
        }
