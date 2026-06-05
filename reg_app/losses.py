from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spatial import gradient_magnitude, jacobian_determinant, warp_volume


MIND_SHIFTS = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
]


def shift_tensor(x: torch.Tensor, dz: int, dy: int, dx: int) -> torch.Tensor:
    _, _, d, h, w = x.shape
    pad = (
        max(dx, 0), max(-dx, 0),
        max(dy, 0), max(-dy, 0),
        max(dz, 0), max(-dz, 0),
    )
    padded = F.pad(x, pad, mode='replicate')
    z0 = max(-dz, 0)
    y0 = max(-dy, 0)
    x0 = max(-dx, 0)
    return padded[:, :, z0:z0 + d, y0:y0 + h, x0:x0 + w]



def mind_like_descriptor(x: torch.Tensor, patch_size: int = 3, eps: float = 1e-6) -> torch.Tensor:
    descs = []
    for shift in MIND_SHIFTS:
        x_shift = shift_tensor(x, *shift)
        ssd = F.avg_pool3d((x - x_shift).pow(2), kernel_size=patch_size, stride=1, padding=patch_size // 2)
        descs.append(ssd)
    desc = torch.cat(descs, dim=1)
    var = desc.mean(dim=1, keepdim=True)
    return torch.exp(-desc / (var + eps))


class MindLoss(nn.Module):
    def __init__(self, patch_size: int = 3) -> None:
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dx = mind_like_descriptor(x, patch_size=self.patch_size)
        dy = mind_like_descriptor(y, patch_size=self.patch_size)
        return F.l1_loss(dx, dy)


class LocalNCCLoss(nn.Module):
    def __init__(self, window: int = 9, eps: float = 1e-5) -> None:
        super().__init__()
        self.window = window
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ndims = 3
        win = [self.window] * ndims
        sum_filt = torch.ones((1, 1, *win), device=x.device)
        pad = self.window // 2

        x_sum = F.conv3d(x, sum_filt, padding=pad)
        y_sum = F.conv3d(y, sum_filt, padding=pad)
        xy_sum = F.conv3d(x * y, sum_filt, padding=pad)
        
        win_size = self.window ** ndims
        
        mean_x = x_sum / win_size
        mean_y = y_sum / win_size
        
        cov = xy_sum / win_size - mean_x * mean_y
        
        x2_sum = F.conv3d(x * x, sum_filt, padding=pad)
        y2_sum = F.conv3d(y * y, sum_filt, padding=pad)
        
        var_x = x2_sum / win_size - mean_x * mean_x
        var_y = y2_sum / win_size - mean_y * mean_y
        
        var_x = torch.clamp(var_x, min=self.eps)
        var_y = torch.clamp(var_y, min=self.eps)
        
        ncc = cov / (torch.sqrt(var_x * var_y) + self.eps)
        ncc = torch.clamp(ncc, -1.0, 1.0)
        
        result = 1.0 - ncc.mean()
        
        return result



def soft_dice_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.float().reshape(pred.shape[0], -1)
    target = target.float().reshape(target.shape[0], -1)
    intersection = (pred * target).sum(dim=1)
    denom = pred.sum(dim=1) + target.sum(dim=1)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return dice.mean()



def masked_soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    valid = valid.float()
    if valid.sum() <= 0:
        return pred.new_tensor(0.0)
    pred_flat = pred.float().reshape(pred.shape[0], -1)
    tgt_flat = target.float().reshape(target.shape[0], -1)
    inter = (pred_flat * tgt_flat).sum(dim=1)
    denom = pred_flat.sum(dim=1) + tgt_flat.sum(dim=1)
    dice = (2.0 * inter + 1e-6) / (denom + 1e-6)
    loss = 1.0 - dice
    return (loss * valid).sum() / valid.sum().clamp_min(1.0)



def antifolding_penalty(flow: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    det = jacobian_determinant(flow)
    return F.relu(margin - det).mean()


class RegistrationLoss(nn.Module):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        loss_cfg = cfg['loss']
        sim_cfg = loss_cfg.get('similarity', {})
        self.mind_weight = float(sim_cfg.get('mind_weight', 1.0))
        self.ncc_weight = float(sim_cfg.get('ncc_weight', 0.25))
        self.smoothness_weight = float(loss_cfg.get('smoothness_weight', 0.05))
        self.antifolding_weight = float(loss_cfg.get('antifolding_weight', 0.01))
        self.weak_supervision_weight = float(loss_cfg.get('weak_supervision_weight', 0.3))
        self.average_pairs = bool(loss_cfg.get('average_pairs', True))
        weak_cfg = loss_cfg.get('weak_supervision', {})
        self.use_liver = bool(weak_cfg.get('use_liver', True))
        self.use_tumor = bool(weak_cfg.get('use_tumor', True))
        self.weak_interpolation = str(weak_cfg.get('interpolation', 'bilinear')).lower().strip()
        if self.weak_interpolation not in {'bilinear', 'nearest'}:
            raise ValueError("weak_supervision.interpolation must be 'bilinear' or 'nearest'")

        self.mind = MindLoss(patch_size=3)
        self.ncc = LocalNCCLoss(window=9)

    def forward(self, outputs: Dict[str, Any], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        fixed = batch['phases'][:, outputs['fixed_idx']]
        liver_masks = batch['liver_masks']
        tumor_masks = batch['tumor_masks']
        liver_available = batch['liver_available']
        tumor_available = batch['tumor_available']

        zero = fixed.new_tensor(0.0)
        mind_total = zero
        ncc_total = zero
        smooth_total = zero
        anti_total = zero
        weak_liver_total = zero
        weak_tumor_total = zero

        fixed_liver = liver_masks[:, outputs['fixed_idx']]
        fixed_tumor = tumor_masks[:, outputs['fixed_idx']]
        fixed_liver_av = liver_available[:, outputs['fixed_idx']]
        fixed_tumor_av = tumor_available[:, outputs['fixed_idx']]

        weak_liver_count = 0
        weak_tumor_count = 0
        compute_mind = self.mind_weight != 0.0
        compute_ncc = self.ncc_weight != 0.0
        compute_smooth = self.smoothness_weight != 0.0
        compute_anti = self.antifolding_weight != 0.0
        compute_weak = self.weak_supervision_weight != 0.0 and (self.use_liver or self.use_tumor)

        for moving_idx, flow, warped_moving in zip(outputs['moving_indices'], outputs['flows'], outputs['warped_moving']):
            if compute_mind:
                mind_total = mind_total + self.mind(warped_moving, fixed)
            if compute_ncc:
                ncc_total = ncc_total + self.ncc(warped_moving, fixed)
            if compute_smooth:
                smooth_total = smooth_total + gradient_magnitude(flow)
            if compute_anti:
                anti_total = anti_total + antifolding_penalty(flow)

            if compute_weak:
                if self.use_liver:
                    moving_liver = liver_masks[:, moving_idx]
                    moving_liver_av = liver_available[:, moving_idx]
                    valid = fixed_liver_av * moving_liver_av
                    if torch.count_nonzero(valid).item() > 0:
                        warped_liver = warp_volume(moving_liver, flow, mode=self.weak_interpolation)
                        weak_liver_total = weak_liver_total + masked_soft_dice_loss(warped_liver, fixed_liver, valid)
                        weak_liver_count += 1
                if self.use_tumor:
                    moving_tumor = tumor_masks[:, moving_idx]
                    moving_tumor_av = tumor_available[:, moving_idx]
                    valid = fixed_tumor_av * moving_tumor_av
                    if torch.count_nonzero(valid).item() > 0:
                        warped_tumor = warp_volume(moving_tumor, flow, mode=self.weak_interpolation)
                        weak_tumor_total = weak_tumor_total + masked_soft_dice_loss(warped_tumor, fixed_tumor, valid)
                        weak_tumor_count += 1

        pair_count = max(len(outputs['flows']), 1)
        if self.average_pairs:
            if compute_mind:
                mind_total = mind_total / pair_count
            if compute_ncc:
                ncc_total = ncc_total / pair_count
            if compute_smooth:
                smooth_total = smooth_total / pair_count
            if compute_anti:
                anti_total = anti_total / pair_count

        weak_parts = []
        if weak_liver_count > 0:
            weak_liver_total = weak_liver_total / weak_liver_count
            weak_parts.append(weak_liver_total)
        else:
            weak_liver_total = zero
        if weak_tumor_count > 0:
            weak_tumor_total = weak_tumor_total / weak_tumor_count
            weak_parts.append(weak_tumor_total)
        else:
            weak_tumor_total = zero
        weak_total = torch.stack(weak_parts).mean() if weak_parts else zero

        sim_total = self.mind_weight * mind_total + self.ncc_weight * ncc_total
        total = (
            sim_total
            + self.smoothness_weight * smooth_total
            + self.antifolding_weight * anti_total
            + self.weak_supervision_weight * weak_total
        )
        components = {
            'total': total.detach(),
            'similarity': sim_total.detach(),
            'mind': mind_total.detach(),
            'ncc_loss': ncc_total.detach(),
            'smoothness': smooth_total.detach(),
            'antifolding': anti_total.detach(),
            'weak_supervision': weak_total.detach(),
            'weak_liver': weak_liver_total.detach(),
            'weak_tumor': weak_tumor_total.detach(),
        }
        return total, components
