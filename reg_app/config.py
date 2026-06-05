from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    'experiment': {
        'name': 'registration_experiment',
        'output_dir': 'outputs',
        'seed': 42,
    },
    'data': {
        'manifest_path': 'manifest.csv',
        'phase_names': ['arterial', 'venous', 'delayed'],
        'fixed_phase': 'venous',
        'resize': [96, 128, 128],
        'clip_hu': [-150, 250],
        'normalization': 'zscore',
        'train_ratio': 0.7,
        'val_ratio': 0.15,
        'test_ratio': 0.15,
        'batch_size': 1,
        'num_workers': 0,
        'pin_memory': False,
    },
    'model': {
        'in_channels': 1,
        'n_phases': 3,
        'encoder_dims': [16, 32, 64, 128],
        'blocks_per_level': [2, 2, 2, 2],
        'transformer_heads': 4,
        'transformer_layers': 2,
        'fixed_idx': 1,
        'integration_steps': 7,
        'max_displacement': 0.35,
        'use_checkpointing': False,
        'pairwise_flow_head': True,
        'zero_init_flow': True,
        'attention': {
            'P1': [],
            'P2': [],
            'P3': [],
            'P4': [],
        },
    },
    'training': {
        'epochs': 80,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'amp': True,
        'save_every': 10,
        'selection_metric': 'mean_tumor_dice',
        'selection_metric_mode': 'auto',
        'early_stopping_patience': 30,
    },
    'loss': {
        'similarity': {
            'mind_weight': 1.0,
            'ncc_weight': 0.25,
        },
        'smoothness_weight': 0.05,
        'antifolding_weight': 0.01,
        'weak_supervision_weight': 0.3,
        'average_pairs': True,
        'weak_supervision': {
            'use_liver': True,
            'use_tumor': True,
            'interpolation': 'bilinear',
        },
    },
    'inference': {
        'save_preview': True,
        'preview_slice': 'middle',
    },
}



def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out



def normalize_config(cfg: Dict[str, Any]) -> None:
    dims = cfg['model'].get('encoder_dims', [16, 32, 64, 128])
    blocks = cfg['model'].get('blocks_per_level', 2)
    if isinstance(blocks, int):
        cfg['model']['blocks_per_level'] = [blocks] * len(dims)
    if len(cfg['model']['blocks_per_level']) != len(dims):
        raise ValueError('blocks_per_level must have the same length as encoder_dims')
    ratios = [
        float(cfg['data'].get('train_ratio', 0.7)),
        float(cfg['data'].get('val_ratio', 0.15)),
        float(cfg['data'].get('test_ratio', 0.15)),
    ]
    s = sum(ratios)
    if s <= 0:
        raise ValueError('train/val/test ratios must be positive')
    cfg['data']['train_ratio'], cfg['data']['val_ratio'], cfg['data']['test_ratio'] = [r / s for r in ratios]
    cfg['data']['resize'] = [int(x) for x in cfg['data'].get('resize', [96, 128, 128])]
    cfg['data']['phase_names'] = [str(x) for x in cfg['data'].get('phase_names', ['arterial', 'venous', 'delayed'])]
    cfg['model']['n_phases'] = len(cfg['data']['phase_names'])
    fixed_phase = str(cfg['data'].get('fixed_phase', 'venous'))
    if fixed_phase in cfg['data']['phase_names']:
        cfg['model']['fixed_idx'] = cfg['data']['phase_names'].index(fixed_phase)
    else:
        cfg['model']['fixed_idx'] = int(cfg['model'].get('fixed_idx', 1))
    cfg['model']['pairwise_flow_head'] = bool(cfg['model'].get('pairwise_flow_head', True))
    cfg['model']['zero_init_flow'] = bool(cfg['model'].get('zero_init_flow', True))
    cfg['training']['epochs'] = int(cfg['training'].get('epochs', 80))
    cfg['training']['save_every'] = int(cfg['training'].get('save_every', 10))
    cfg['training']['early_stopping_patience'] = int(cfg['training'].get('early_stopping_patience', 30))
    cfg['data']['batch_size'] = int(cfg['data'].get('batch_size', 1))
    cfg['data']['num_workers'] = int(cfg['data'].get('num_workers', 0))
    cfg['training']['selection_metric_mode'] = str(cfg['training'].get('selection_metric_mode', 'auto')).lower().strip()
    cfg['loss']['average_pairs'] = bool(cfg['loss'].get('average_pairs', True))
    weak_cfg = cfg['loss'].setdefault('weak_supervision', {})
    weak_cfg['interpolation'] = str(weak_cfg.get('interpolation', 'bilinear')).lower().strip()



def load_config(path: str | os.PathLike[str]) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = deep_update(DEFAULT_CONFIG, user_cfg)
    normalize_config(cfg)
    return cfg



def loads_config(text: str) -> Dict[str, Any]:
    user_cfg = yaml.safe_load(text) or {}
    cfg = deep_update(DEFAULT_CONFIG, user_cfg)
    normalize_config(cfg)
    return cfg



def save_config(cfg: Dict[str, Any], path: str | os.PathLike[str]) -> str:
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return path



def dumps_config(cfg: Dict[str, Any]) -> str:
    return yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)



def get_experiment_dir(cfg: Dict[str, Any]) -> Path:
    exp = cfg['experiment']['name']
    out_root = Path(cfg['experiment'].get('output_dir', 'outputs'))
    return out_root / exp



def get_template_dir(app_root: str | os.PathLike[str]) -> Path:
    return Path(app_root) / 'configs'



def available_templates(app_root: str | os.PathLike[str]) -> List[Path]:
    template_dir = get_template_dir(app_root)
    if not template_dir.exists():
        return []
    return sorted(template_dir.glob('*.yaml'))