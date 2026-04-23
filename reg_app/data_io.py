from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import nibabel as nib  # type: ignore
except Exception:
    nib = None


PHASE_PATTERNS = {
    'arterial': [r'arter', r'arterial', r'phase[_\- ]?a\b', r'\bart\b'],
    'venous': [r'venous', r'portal', r'pv\b', r'phase[_\- ]?v\b', r'\bven\b'],
    'delayed': [r'delay', r'delayed', r'equilibrium', r'phase[_\- ]?d\b'],
}

MASK_PATTERNS = {
    'liver': [r'liver'],
    'tumor': [r'tumou?r', r'lesion', r'meta'],
}

SUPPORTED_EXTENSIONS = ('.nii', '.nii.gz', '.npy', '.npz')


def is_supported_file(path: str | os.PathLike[str]) -> bool:
    lower = str(path).lower()
    return lower.endswith(SUPPORTED_EXTENSIONS)


def load_volume(path: str | os.PathLike[str]) -> Tuple[np.ndarray, Dict]:
    path = str(path)
    lower = path.lower()
    meta: Dict = {'path': path, 'format': None, 'affine': None, 'header': None}
    if lower.endswith('.npy'):
        arr = np.load(path)
        meta['format'] = 'npy'
    elif lower.endswith('.npz'):
        npz = np.load(path)
        if 'data' in npz:
            arr = npz['data']
        else:
            key = list(npz.keys())[0]
            arr = npz[key]
        meta['format'] = 'npz'
    elif lower.endswith('.nii') or lower.endswith('.nii.gz'):
        if nib is None:
            raise ImportError('Для работы с NIfTI установите nibabel: pip install nibabel')
        img = nib.load(path)
        arr = np.asarray(img.dataobj)
        meta['format'] = 'nifti'
        meta['affine'] = img.affine
        meta['header'] = img.header
    else:
        raise ValueError(f'Неподдерживаемый формат: {path}')

    arr = np.asarray(arr).astype(np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 3:
        raise ValueError(f'Ожидается 3D том, получено {arr.ndim}D: {path}')
    return arr, meta


def save_volume(array: np.ndarray, meta: Optional[Dict], path: str | os.PathLike[str]) -> str:
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(array)
    lower = path.lower()
    if lower.endswith('.npy'):
        np.save(path, array)
    elif lower.endswith('.npz'):
        np.savez_compressed(path, data=array)
    elif lower.endswith('.nii') or lower.endswith('.nii.gz'):
        if nib is None:
            raise ImportError('Для сохранения NIfTI установите nibabel: pip install nibabel')
        affine = np.eye(4) if meta is None or meta.get('affine') is None else meta['affine']
        img = nib.Nifti1Image(array.astype(np.float32), affine=affine)
        nib.save(img, path)
    else:
        raise ValueError(f'Неподдерживаемый формат сохранения: {path}')
    return path


def _match_any(name: str, patterns: List[str]) -> bool:
    return any(re.search(p, name, flags=re.IGNORECASE) for p in patterns)


def _score_file_for_phase(name: str, phase: str) -> int:
    score = 0
    for p in PHASE_PATTERNS.get(phase, []):
        if re.search(p, name, flags=re.IGNORECASE):
            score += 2
    if re.search(r'mask|seg|label', name, flags=re.IGNORECASE):
        score -= 2
    return score


def _score_file_for_mask(name: str, phase: str, mask_kind: str) -> int:
    score = 0
    if _match_any(name, MASK_PATTERNS.get(mask_kind, [])):
        score += 3
    for p in PHASE_PATTERNS.get(phase, []):
        if re.search(p, name, flags=re.IGNORECASE):
            score += 2
    if re.search(r'mask|seg|label', name, flags=re.IGNORECASE):
        score += 1
    return score


def guess_patient_files(patient_dir: str | os.PathLike[str]) -> Dict[str, Optional[str]]:
    patient_dir = Path(patient_dir)
    candidates = [p for p in patient_dir.rglob('*') if p.is_file() and is_supported_file(p)]
    result: Dict[str, Optional[str]] = {
        'arterial': None,
        'venous': None,
        'delayed': None,
        'arterial_liver_mask': None,
        'venous_liver_mask': None,
        'delayed_liver_mask': None,
        'arterial_tumor_mask': None,
        'venous_tumor_mask': None,
        'delayed_tumor_mask': None,
    }
    if not candidates:
        return result

    names = {p: p.name.lower() for p in candidates}
    for phase in ['arterial', 'venous', 'delayed']:
        scored = sorted(candidates, key=lambda p: _score_file_for_phase(names[p], phase), reverse=True)
        if scored and _score_file_for_phase(names[scored[0]], phase) > 0:
            result[phase] = str(scored[0])
        for kind in ['liver', 'tumor']:
            key = f'{phase}_{kind}_mask'
            scored_mask = sorted(candidates, key=lambda p: _score_file_for_mask(names[p], phase, kind), reverse=True)
            if scored_mask and _score_file_for_mask(names[scored_mask[0]], phase, kind) > 0:
                result[key] = str(scored_mask[0])
    return result


def scan_dataset_root(dataset_root: str | os.PathLike[str]) -> pd.DataFrame:
    dataset_root = Path(dataset_root)
    if not dataset_root.exists():
        raise FileNotFoundError(f'Папка не найдена: {dataset_root}')
    patient_dirs = [p for p in dataset_root.iterdir() if p.is_dir()]
    if not patient_dirs:
        patient_dirs = [dataset_root]
    rows = []
    for pdir in sorted(patient_dirs):
        guessed = guess_patient_files(pdir)
        if guessed['arterial'] or guessed['venous'] or guessed['delayed']:
            row = {'patient_id': pdir.name}
            row.update(guessed)
            rows.append(row)
    if not rows:
        raise RuntimeError('Не удалось найти ни одного пациента с фазами arterial/venous/delayed')
    df = pd.DataFrame(rows)
    expected_cols = [
        'patient_id',
        'arterial', 'venous', 'delayed',
        'arterial_liver_mask', 'venous_liver_mask', 'delayed_liver_mask',
        'arterial_tumor_mask', 'venous_tumor_mask', 'delayed_tumor_mask',
    ]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None
    return df[expected_cols]


def save_manifest(df: pd.DataFrame, path: str | os.PathLike[str]) -> str:
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
