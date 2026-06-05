from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import build_attention_stack
from .spatial import integrate_velocity, warp_volume



def _group_count(channels: int) -> int:
    for g in [8, 4, 2, 1]:
        if channels % g == 0:
            return g
    return 1


class ConvNeXt3DBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float = 0.1) -> None:
        super().__init__()
        self.dwconv = nn.Conv3d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.pw1 = nn.Conv3d(channels, channels * 4, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv3d(channels * 4, channels, kernel_size=1)
        self.drop = nn.Identity() if drop_path <= 0 else nn.Dropout3d(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pw1(x)
        x = self.act(x)
        x = self.pw2(x)
        x = self.drop(x)
        return x + residual


class EncoderStage(nn.Module):
    def __init__(self, channels: int, num_blocks: int) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*[ConvNeXt3DBlock(channels) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class DecoderStage(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, num_blocks: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.reduce = nn.Conv3d(out_channels + skip_channels, out_channels, kernel_size=1)
        self.blocks = nn.Sequential(*[ConvNeXt3DBlock(out_channels) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.reduce(x)
        x = self.blocks(x)
        return x


class BottleneckTransformer(nn.Module):
    def __init__(self, channels: int, heads: int = 4, layers: int = 2, use_checkpointing: bool = False) -> None:
        super().__init__()
        if channels % heads != 0:
            heads = 1
        self.use_checkpointing = use_checkpointing
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=channels,
                    nhead=heads,
                    dim_feedforward=channels * 4,
                    batch_first=True,
                    dropout=0.0,
                )
                for _ in range(layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        for layer in self.layers:
            if self.use_checkpointing and self.training:
                tokens = checkpoint(layer, tokens, use_reentrant=False)
            else:
                tokens = layer(tokens)
        return tokens.transpose(1, 2).reshape(b, c, d, h, w)



class FlowHead3D(nn.Module):
    """Small pair-specific SVF head initialized close to identity deformation."""

    def __init__(self, in_channels: int, hidden_channels: int | None = None, zero_init: bool = True) -> None:
        super().__init__()
        hidden = int(hidden_channels or max(8, in_channels // 2))
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden, 3, kernel_size=3, padding=1),
        )
        if zero_init:
            nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-5)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DiffeomorphicRegistrationNet(nn.Module):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        mcfg = cfg['model']
        self.n_phases = int(mcfg.get('n_phases', 3))
        self.fixed_idx = int(mcfg.get('fixed_idx', 1))
        self.moving_indices = [i for i in range(self.n_phases) if i != self.fixed_idx]
        self.encoder_dims = [int(v) for v in mcfg.get('encoder_dims', [16, 32, 64, 128])]
        self.blocks_per_level = [int(v) for v in mcfg.get('blocks_per_level', [2, 2, 2, 2])]
        self.integration_steps = int(mcfg.get('integration_steps', 7))
        self.max_displacement = float(mcfg.get('max_displacement', 0.35))
        self.use_checkpointing = bool(mcfg.get('use_checkpointing', False))
        self.pairwise_flow_head = bool(mcfg.get('pairwise_flow_head', True))
        self.zero_init_flow = bool(mcfg.get('zero_init_flow', True))
        attention_cfg = mcfg.get('attention', {})

        self.stem = nn.Conv3d(int(mcfg.get('in_channels', 1)), self.encoder_dims[0], kernel_size=3, padding=1)

        self.encoder_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.p1_stages = nn.ModuleList()
        self.p2_stages = nn.ModuleList()
        self.skip_fusions = nn.ModuleList()

        for i, dim in enumerate(self.encoder_dims):
            self.encoder_stages.append(EncoderStage(dim, self.blocks_per_level[i]))
            self.p1_stages.append(
                build_attention_stack(
                    attention_cfg.get('P1', []),
                    channels=dim,
                    n_phases=self.n_phases,
                    point_name='P1',
                    fixed_idx=self.fixed_idx,
                    ensure_fusion=False,
                )
            )
            self.p2_stages.append(
                build_attention_stack(
                    attention_cfg.get('P2', []),
                    channels=dim,
                    n_phases=self.n_phases,
                    point_name='P2',
                    fixed_idx=self.fixed_idx,
                    ensure_fusion=False,
                )
            )
            self.skip_fusions.append(
                build_attention_stack(
                    [],
                    channels=dim,
                    n_phases=self.n_phases,
                    point_name=f'SKIP{i + 1}',
                    fixed_idx=self.fixed_idx,
                    ensure_fusion=True,
                )
            )
            if i < len(self.encoder_dims) - 1:
                self.downsamples.append(nn.Conv3d(dim, self.encoder_dims[i + 1], kernel_size=2, stride=2))

        deepest = self.encoder_dims[-1]
        self.p3 = build_attention_stack(
            attention_cfg.get('P3', []),
            channels=deepest,
            n_phases=self.n_phases,
            point_name='P3',
            fixed_idx=self.fixed_idx,
            ensure_fusion=False,
        )
        self.p4_bottleneck = build_attention_stack(
            attention_cfg.get('P4', []),
            channels=deepest,
            n_phases=self.n_phases,
            point_name='P4',
            fixed_idx=self.fixed_idx,
            ensure_fusion=True,
        )
        self.bottleneck = BottleneckTransformer(
            channels=deepest,
            heads=int(mcfg.get('transformer_heads', 4)),
            layers=int(mcfg.get('transformer_layers', 2)),
            use_checkpointing=self.use_checkpointing,
        )

        decoder_dims = list(reversed(self.encoder_dims[:-1]))
        in_ch = deepest
        self.decoder_stages = nn.ModuleList()
        for idx, out_ch in enumerate(decoder_dims):
            skip_ch = out_ch
            num_blocks = self.blocks_per_level[len(self.encoder_dims) - 2 - idx]
            self.decoder_stages.append(DecoderStage(in_ch, skip_ch, out_ch, num_blocks=num_blocks))
            in_ch = out_ch

        if self.pairwise_flow_head:
            flow_head_in = in_ch + 3 * self.encoder_dims[0]
        else:
            flow_head_in = in_ch
        self.flow_heads = nn.ModuleList(
            [FlowHead3D(flow_head_in, zero_init=self.zero_init_flow) for _ in self.moving_indices]
        )

    def _run_stage(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpointing and self.training:
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def _per_phase_apply(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 6:
            raise ValueError('expected [B,T,C,D,H,W]')
        b, t, c, d, h, w = x.shape
        x_flat = x.reshape(b * t, c, d, h, w)
        out = self._run_stage(module, x_flat)
        out_c = out.shape[1]
        out_d, out_h, out_w = out.shape[2:]
        return out.reshape(b, t, out_c, out_d, out_h, out_w)

    def forward(self, phases: torch.Tensor) -> Dict[str, Any]:
        if phases.ndim != 6:
            raise ValueError('Input must be [B,T,C,D,H,W]')
        b, t, c, d, h, w = phases.shape
        if t != self.n_phases:
            raise ValueError(f'Expected {self.n_phases} phases, got {t}')

        x = phases.reshape(b * t, c, d, h, w)
        x = self.stem(x)
        x = x.reshape(b, t, self.encoder_dims[0], d, h, w)

        fused_skips: List[torch.Tensor] = []
        fullres_phase_features: torch.Tensor | None = None
        context = {'fixed_idx': self.fixed_idx}

        for i, stage in enumerate(self.encoder_stages):
            x = self._per_phase_apply(stage, x)
            x = self.p1_stages[i](x, context=context)
            x = self.p2_stages[i](x, context=context)
            if i == 0:
                fullres_phase_features = x
            fused_skip = self.skip_fusions[i](x, context=context)
            fused_skips.append(fused_skip)
            if i < len(self.encoder_stages) - 1:
                x = self._per_phase_apply(self.downsamples[i], x)

        x = self.p3(x, context=context)
        bottleneck_in = self.p4_bottleneck(x, context=context)
        if bottleneck_in.shape == fused_skips[-1].shape:
            bottleneck_in = bottleneck_in + fused_skips[-1]
        x_dec = self.bottleneck(bottleneck_in)

        for dec_stage, skip in zip(self.decoder_stages, reversed(fused_skips[:-1])):
            x_dec = dec_stage(x_dec, skip)

        velocities: List[torch.Tensor] = []
        flows: List[torch.Tensor] = []
        warped: List[torch.Tensor] = []
        moving_volumes: List[torch.Tensor] = []
        for head, moving_idx in zip(self.flow_heads, self.moving_indices):
            if self.pairwise_flow_head:
                if fullres_phase_features is None:
                    raise RuntimeError('full-resolution phase features were not computed')
                fixed_feat = fullres_phase_features[:, self.fixed_idx]
                moving_feat = fullres_phase_features[:, moving_idx]
                if fixed_feat.shape[2:] != x_dec.shape[2:]:
                    fixed_feat = F.interpolate(fixed_feat, size=x_dec.shape[2:], mode='trilinear', align_corners=False)
                    moving_feat = F.interpolate(moving_feat, size=x_dec.shape[2:], mode='trilinear', align_corners=False)
                head_input = torch.cat([x_dec, fixed_feat, moving_feat, moving_feat - fixed_feat], dim=1)
            else:
                head_input = x_dec
            velocity = torch.tanh(head(head_input)) * self.max_displacement
            flow = integrate_velocity(velocity, self.integration_steps)
            moving = phases[:, moving_idx]
            warped_moving = warp_volume(moving, flow, mode='bilinear')
            velocities.append(velocity)
            flows.append(flow)
            warped.append(warped_moving)
            moving_volumes.append(moving)

        return {
            'fixed_idx': self.fixed_idx,
            'moving_indices': self.moving_indices,
            'fixed': phases[:, self.fixed_idx],
            'moving_volumes': moving_volumes,
            'velocities': velocities,
            'flows': flows,
            'warped_moving': warped,
            'decoded_features': x_dec,
        }
