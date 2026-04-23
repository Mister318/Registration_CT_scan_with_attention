from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def make_identity_grid(shape: Tuple[int, int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    d, h, w = shape
    zz = torch.linspace(-1.0, 1.0, d, device=device, dtype=dtype)
    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
    z, y, x = torch.meshgrid(zz, yy, xx, indexing='ij')
    grid = torch.stack([x, y, z], dim=-1)
    return grid.unsqueeze(0)


def flow_to_grid(flow: torch.Tensor) -> torch.Tensor:
    b, _, d, h, w = flow.shape
    identity = make_identity_grid((d, h, w), flow.device, flow.dtype).expand(b, -1, -1, -1, -1)
    return identity + flow.permute(0, 2, 3, 4, 1)


def warp_volume(volume: torch.Tensor, flow: torch.Tensor, mode: str = 'bilinear') -> torch.Tensor:
    grid = flow_to_grid(flow)
    return F.grid_sample(
        volume,
        grid,
        mode=mode,
        padding_mode='border',
        align_corners=True,
    )


def integrate_velocity(velocity: torch.Tensor, n_steps: int = 7) -> torch.Tensor:
    flow = velocity / (2 ** max(n_steps, 0))
    for _ in range(max(n_steps, 0)):
        flow = flow + warp_volume(flow, flow, mode='bilinear')
    return flow


def resize_flow(flow: torch.Tensor, size: Tuple[int, int, int]) -> torch.Tensor:
    return F.interpolate(flow, size=size, mode='trilinear', align_corners=True)


def _diff_x(t: torch.Tensor) -> torch.Tensor:
    diff = t[..., 1:] - t[..., :-1]
    return F.pad(diff, (0, 1, 0, 0, 0, 0), mode='replicate')


def _diff_y(t: torch.Tensor) -> torch.Tensor:
    diff = t[:, :, :, 1:, :] - t[:, :, :, :-1, :]
    return F.pad(diff, (0, 0, 0, 1, 0, 0), mode='replicate')


def _diff_z(t: torch.Tensor) -> torch.Tensor:
    diff = t[:, :, 1:, :, :] - t[:, :, :-1, :, :]
    return F.pad(diff, (0, 0, 0, 0, 0, 1), mode='replicate')


def jacobian_determinant(flow: torch.Tensor) -> torch.Tensor:
    b, _, d, h, w = flow.shape
    x_scale = max((w - 1) / 2.0, 1.0)
    y_scale = max((h - 1) / 2.0, 1.0)
    z_scale = max((d - 1) / 2.0, 1.0)

    fx = flow[:, 0:1] * x_scale
    fy = flow[:, 1:2] * y_scale
    fz = flow[:, 2:3] * z_scale

    x_coords = torch.arange(w, device=flow.device, dtype=flow.dtype).view(1, 1, 1, 1, w).expand(b, 1, d, h, w)
    y_coords = torch.arange(h, device=flow.device, dtype=flow.dtype).view(1, 1, 1, h, 1).expand(b, 1, d, h, w)
    z_coords = torch.arange(d, device=flow.device, dtype=flow.dtype).view(1, 1, d, 1, 1).expand(b, 1, d, h, w)

    phi_x = x_coords + fx
    phi_y = y_coords + fy
    phi_z = z_coords + fz

    dphix_dx = _diff_x(phi_x)
    dphix_dy = _diff_y(phi_x)
    dphix_dz = _diff_z(phi_x)

    dphiy_dx = _diff_x(phi_y)
    dphiy_dy = _diff_y(phi_y)
    dphiy_dz = _diff_z(phi_y)

    dphiz_dx = _diff_x(phi_z)
    dphiz_dy = _diff_y(phi_z)
    dphiz_dz = _diff_z(phi_z)

    det = (
        dphix_dx * (dphiy_dy * dphiz_dz - dphiy_dz * dphiz_dy)
        - dphix_dy * (dphiy_dx * dphiz_dz - dphiy_dz * dphiz_dx)
        + dphix_dz * (dphiy_dx * dphiz_dy - dphiy_dy * dphiz_dx)
    )
    return det.squeeze(1)


def negative_jacobian_ratio(flow: torch.Tensor) -> torch.Tensor:
    det = jacobian_determinant(flow)
    return (det <= 0).float().mean()


def gradient_magnitude(flow: torch.Tensor) -> torch.Tensor:
    dx = _diff_x(flow)
    dy = _diff_y(flow)
    dz = _diff_z(flow)
    return (dx.pow(2).mean() + dy.pow(2).mean() + dz.pow(2).mean()) / 3.0
