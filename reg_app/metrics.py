from __future__ import annotations

from typing import Any, Dict, List

import torch

from .losses import LocalNCCLoss, soft_dice_score
from .spatial import negative_jacobian_ratio, gradient_magnitude, warp_volume


_ncc_loss = LocalNCCLoss(window=9)


@torch.no_grad()
def ncc_score(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 1.0 - _ncc_loss(x, y)


@torch.no_grad()
def compute_registration_metrics(outputs: Dict[str, Any], batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
    fixed = batch['phases'][:, outputs['fixed_idx']]
    liver_masks = batch['liver_masks']
    tumor_masks = batch['tumor_masks']
    liver_available = batch['liver_available']
    tumor_available = batch['tumor_available']

    result: Dict[str, float] = {}
    fixed_liver = liver_masks[:, outputs['fixed_idx']]
    fixed_tumor = tumor_masks[:, outputs['fixed_idx']]
    fixed_liver_av = liver_available[:, outputs['fixed_idx']]
    fixed_tumor_av = tumor_available[:, outputs['fixed_idx']]

    all_ncc: List[float] = []
    all_fold: List[float] = []
    all_smooth: List[float] = []
    all_liver_dice: List[float] = []
    all_tumor_dice: List[float] = []

    for moving_idx, flow, warped in zip(outputs['moving_indices'], outputs['flows'], outputs['warped_moving']):
        pair_name = f'pair_{moving_idx}_to_{outputs["fixed_idx"]}'
        pair_ncc = float(ncc_score(warped, fixed).item())
        pair_fold = float(negative_jacobian_ratio(flow).item())
        pair_smooth = float(gradient_magnitude(flow).item())
        result[f'{pair_name}_ncc'] = pair_ncc
        result[f'{pair_name}_foldings'] = pair_fold
        result[f'{pair_name}_smoothness'] = pair_smooth
        all_ncc.append(pair_ncc)
        all_fold.append(pair_fold)
        all_smooth.append(pair_smooth)

        moving_liver = liver_masks[:, moving_idx]
        moving_tumor = tumor_masks[:, moving_idx]
        moving_liver_av = liver_available[:, moving_idx]
        moving_tumor_av = tumor_available[:, moving_idx]

        liver_valid = (fixed_liver_av * moving_liver_av) > 0
        tumor_valid = (fixed_tumor_av * moving_tumor_av) > 0
        if liver_valid.any():
            warped_liver = warp_volume(moving_liver, flow, mode='nearest')
            liver_dice = float(soft_dice_score(warped_liver[liver_valid], fixed_liver[liver_valid]).item())
            result[f'{pair_name}_liver_dice'] = liver_dice
            all_liver_dice.append(liver_dice)
        else:
            result[f'{pair_name}_liver_dice'] = float('nan')
        if tumor_valid.any():
            warped_tumor = warp_volume(moving_tumor, flow, mode='nearest')
            tumor_dice = float(soft_dice_score(warped_tumor[tumor_valid], fixed_tumor[tumor_valid]).item())
            result[f'{pair_name}_tumor_dice'] = tumor_dice
            all_tumor_dice.append(tumor_dice)
        else:
            result[f'{pair_name}_tumor_dice'] = float('nan')

    result['mean_ncc'] = float(sum(all_ncc) / max(len(all_ncc), 1))
    result['mean_foldings'] = float(sum(all_fold) / max(len(all_fold), 1))
    result['mean_smoothness'] = float(sum(all_smooth) / max(len(all_smooth), 1))
    result['mean_liver_dice'] = float(sum(all_liver_dice) / max(len(all_liver_dice), 1)) if all_liver_dice else float('nan')
    result['mean_tumor_dice'] = float(sum(all_tumor_dice) / max(len(all_tumor_dice), 1)) if all_tumor_dice else float('nan')
    return result
