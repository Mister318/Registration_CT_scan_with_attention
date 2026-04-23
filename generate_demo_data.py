from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_blob(shape, center, radius):
    z, y, x = np.indices(shape)
    cz, cy, cx = center
    return (((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2) <= radius ** 2).astype(np.float32)


def shift_volume(vol, shift):
    dz, dy, dx = shift
    out = np.roll(vol, shift=dz, axis=0)
    out = np.roll(out, shift=dy, axis=1)
    out = np.roll(out, shift=dx, axis=2)
    return out


def generate_patient(shape, seed):
    rng = np.random.default_rng(seed)
    liver = make_blob(shape, (shape[0] // 2, shape[1] // 2, shape[2] // 2), min(shape) // 3)
    tumor = make_blob(shape, (shape[0] // 2, shape[1] // 2 + 2, shape[2] // 2 - 2), min(shape) // 8)
    base = liver * 120 + tumor * 80 + rng.normal(0, 8, size=shape).astype(np.float32)
    venous = base + 15 * liver
    arterial = shift_volume(base + 30 * tumor, (0, -1, 2))
    delayed = shift_volume(base + 10 * liver + 5 * tumor, (1, 1, -1))
    art_liver = shift_volume(liver, (0, -1, 2))
    del_liver = shift_volume(liver, (1, 1, -1))
    art_tumor = shift_volume(tumor, (0, -1, 2))
    del_tumor = shift_volume(tumor, (1, 1, -1))
    return {
        'arterial': arterial.astype(np.float32),
        'venous': venous.astype(np.float32),
        'delayed': delayed.astype(np.float32),
        'arterial_liver_mask': art_liver.astype(np.float32),
        'venous_liver_mask': liver.astype(np.float32),
        'delayed_liver_mask': del_liver.astype(np.float32),
        'arterial_tumor_mask': art_tumor.astype(np.float32),
        'venous_tumor_mask': tumor.astype(np.float32),
        'delayed_tumor_mask': del_tumor.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate tiny demo dataset for the CT registration app')
    parser.add_argument('--output_dir', default='demo_data')
    parser.add_argument('--num_patients', type=int, default=3)
    parser.add_argument('--shape', type=int, nargs=3, default=[32, 32, 32])
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.num_patients):
        pid = f'patient_{i+1:03d}'
        pdir = out_dir / pid
        pdir.mkdir(parents=True, exist_ok=True)
        data = generate_patient(tuple(args.shape), seed=100 + i)
        row = {'patient_id': pid}
        for name, arr in data.items():
            path = pdir / f'{name}.npy'
            np.save(path, arr)
            row[name] = str(path)
        rows.append(row)

    df = pd.DataFrame(rows)
    split = ['train'] * max(args.num_patients - 2, 1) + ['val', 'test']
    split = split[:args.num_patients]
    while len(split) < args.num_patients:
        split.append('train')
    df['split'] = split
    manifest = out_dir / 'manifest.csv'
    df.to_csv(manifest, index=False)
    print(f'Demo dataset saved to: {out_dir}')
    print(f'Manifest: {manifest}')


if __name__ == '__main__':
    main()
