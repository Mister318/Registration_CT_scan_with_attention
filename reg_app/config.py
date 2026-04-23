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
        'weak_supervision': {
            'use_liver': True,
            'use_tumor': True,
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
    cfg['model']['fixed_idx'] = int(cfg['model'].get('fixed_idx', 1))
    cfg['model']['n_phases'] = int(cfg['model'].get('n_phases', 3))
    cfg['training']['epochs'] = int(cfg['training'].get('epochs', 80))
    cfg['training']['save_every'] = int(cfg['training'].get('save_every', 10))
    cfg['training']['early_stopping_patience'] = int(cfg['training'].get('early_stopping_patience', 30))
    cfg['data']['batch_size'] = int(cfg['data'].get('batch_size', 1))
    cfg['data']['num_workers'] = int(cfg['data'].get('num_workers', 0))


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


def summarize_config(cfg: Dict[str, Any]) -> str:
    phase_names = cfg['data']['phase_names']
    fixed_idx = cfg['model']['fixed_idx']
    fixed_phase = phase_names[fixed_idx] if 0 <= fixed_idx < len(phase_names) else cfg['data']['fixed_phase']
    att = cfg['model'].get('attention', {})
    lines = []
    lines.append(f"Эксперимент: {cfg['experiment']['name']}")
    lines.append('')
    lines.append('Backbone:')
    lines.append('- shared multi-phase encoder на 3D ConvNeXt-подобных блоках')
    lines.append('- phase fusion на каждом масштабе')
    lines.append('- transformer bottleneck для глобального контекста')
    lines.append('- decoder со skip connections и двумя головами деформации')
    lines.append(f"- опорная фаза: {fixed_phase}")
    lines.append('')
    lines.append('Внимание по точкам подключения:')
    for point in ['P1', 'P2', 'P3', 'P4']:
        modules = att.get(point, []) or []
        if not modules:
            lines.append(f'- {point}: выключено')
        else:
            pretty = ', '.join(str(m.get('name', 'unknown')) for m in modules)
            lines.append(f'- {point}: {pretty}')
    lines.append('')
    lines.append('Loss:')
    sim = cfg['loss']['similarity']
    lines.append(f"- similarity = {sim.get('mind_weight', 1.0)} * MIND-like + {sim.get('ncc_weight', 0.25)} * (1 - NCC)")
    lines.append(f"- smoothness = {cfg['loss'].get('smoothness_weight', 0.05)}")
    lines.append(f"- anti-folding = {cfg['loss'].get('antifolding_weight', 0.01)}")
    lines.append(f"- weak supervision = {cfg['loss'].get('weak_supervision_weight', 0.3)}")
    lines.append('')
    lines.append('Рекомендуемая схема экспериментов:')
    lines.append('- Эксперимент 1: SE/ECA в P2')
    lines.append('- Эксперимент 2: phase self-attention в P3')
    lines.append('- Эксперимент 3: PCCTA в P4')
    return '\n'.join(lines)


def validate_config(cfg: Dict[str, Any]) -> Tuple[bool, List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    manifest = cfg['data'].get('manifest_path', '')
    if not manifest:
        errors.append('Не указан data.manifest_path')
    if len(cfg['data'].get('phase_names', [])) != cfg['model'].get('n_phases', 3):
        errors.append('Количество phase_names не совпадает с model.n_phases')
    if cfg['model'].get('fixed_idx', 1) >= cfg['model'].get('n_phases', 3):
        errors.append('fixed_idx выходит за диапазон фаз')
    if cfg['data'].get('batch_size', 1) != 1:
        warnings.append('Для 3D регистрации batch_size=1 обычно самый безопасный вариант по памяти.')
    if cfg['training'].get('learning_rate', 1e-4) > 5e-4:
        warnings.append('Слишком высокий learning_rate для деформируемой регистрации может делать обучение нестабильным.')
    if cfg['loss'].get('smoothness_weight', 0.05) > 0.2:
        warnings.append('Большой вес smoothness может переусреднить поле деформации и ухудшить Dice.')
    if cfg['loss'].get('antifolding_weight', 0.01) == 0:
        warnings.append('Anti-folding отключён: геометрия может стать хуже на сложных случаях.')
    if cfg['loss'].get('weak_supervision_weight', 0.3) > 0 and not (
        cfg['loss'].get('weak_supervision', {}).get('use_liver', True)
        or cfg['loss'].get('weak_supervision', {}).get('use_tumor', True)
    ):
        warnings.append('weak_supervision_weight > 0, но обе weak-supervision маски отключены.')
    att = cfg['model'].get('attention', {})
    if att.get('P1') and any(m.get('name') == 'pccta' for m in att.get('P1', [])):
        warnings.append('PCCTA обычно логичнее ставить в P4, а не в P1.')
    if att.get('P2') and any(m.get('name') in {'phase_self_attention', 'phase_cross_attention'} for m in att.get('P2', [])):
        warnings.append('Фазовое внимание обычно лучше работает в P3/P4, а не в P2.')
    ok = not errors
    return ok, errors, warnings
