from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import torch
import torch.nn as nn


class AttentionPlugin(nn.Module):
    returns_fused: bool = False

    def forward(self, x: torch.Tensor, context: Dict[str, Any] | None = None) -> torch.Tensor:
        return x


class AttentionStack(nn.Module):
    def __init__(self, plugins: Sequence[AttentionPlugin] | None = None) -> None:
        super().__init__()
        self.plugins = nn.ModuleList(list(plugins or []))

    def forward(self, x: torch.Tensor, context: Dict[str, Any] | None = None) -> torch.Tensor:
        for plugin in self.plugins:
            x = plugin(x, context=context)
        return x

    def __len__(self) -> int:
        return len(self.plugins)



def _reshape_phase_batch(x: torch.Tensor):
    if x.ndim == 6:
        b, t, c, d, h, w = x.shape
        return x.reshape(b * t, c, d, h, w), (b, t, c, d, h, w)
    if x.ndim == 5:
        return x, tuple(x.shape)
    raise ValueError(f'Ожидается 5D или 6D тензор, получено {x.ndim}D')



def _restore_phase_batch(x: torch.Tensor, original_shape):
    if len(original_shape) == 6:
        b, t, c, d, h, w = original_shape
        return x.reshape(b, t, c, d, h, w)
    return x



def _identity_centered_scale(gate: torch.Tensor) -> torch.Tensor:
    # gate in (0, 1) -> scale around identity in (0, 2)
    return 2.0 * gate


class ChannelAttentionSE(AttentionPlugin):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        reduced = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.GELU(),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, context: Dict[str, Any] | None = None) -> torch.Tensor:
        x_flat, shape = _reshape_phase_batch(x)
        b, c, _, _, _ = x_flat.shape
        s = self.pool(x_flat).view(b, c)
        z = _identity_centered_scale(self.fc(s)).view(b, c, 1, 1, 1)
        out = x_flat * z
        return _restore_phase_batch(out, shape)


class ECA3D(AttentionPlugin):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, context: Dict[str, Any] | None = None) -> torch.Tensor:
        x_flat, shape = _reshape_phase_batch(x)
        b, c, _, _, _ = x_flat.shape
        y = self.pool(x_flat).view(b, 1, c)
        y = self.conv(y)
        y = _identity_centered_scale(self.sigmoid(y)).view(b, c, 1, 1, 1)
        out = x_flat * y
        return _restore_phase_batch(out, shape)


class PhaseSelfAttention(AttentionPlugin):
    def __init__(
        self,
        channels: int,
        heads: int = 4,
        fixed_idx: int = 1,
        fixed_as_query: bool = True,
        broadcast_context: bool = True,
        init_gain: float = 0.1,
    ) -> None:
        super().__init__()
        if channels % heads != 0:
            heads = 1
        self.channels = channels
        self.heads = max(1, heads)
        self.head_dim = channels // self.heads
        self.fixed_idx = fixed_idx
        self.fixed_as_query = fixed_as_query
        self.broadcast_context = broadcast_context
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(channels, channels, bias=False)
        self.k_proj = nn.Linear(channels, channels, bias=False)
        self.v_proj = nn.Linear(channels, channels, bias=False)
        self.out_proj = nn.Linear(channels, channels, bias=False)
        self.gamma = nn.Parameter(torch.tensor(float(init_gain)))

    def forward(self, x: torch.Tensor, context: Dict[str, Any] | None = None) -> torch.Tensor:
        if x.ndim != 6:
            return x
        b, t, c, d, h, w = x.shape
        n = b * d * h * w
        tokens = x.permute(0, 3, 4, 5, 1, 2).reshape(n, t, c)
        k = self.k_proj(tokens)
        v = self.v_proj(tokens)
        k = k.view(n, t, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(n, t, self.heads, self.head_dim).permute(0, 2, 1, 3)

        if self.fixed_as_query:
            fixed = tokens[:, self.fixed_idx:self.fixed_idx + 1, :]
            q = self.q_proj(fixed).view(n, 1, self.heads, self.head_dim).permute(0, 2, 1, 3)
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(attn, dim=-1)
            ctx = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(n, 1, c)
            ctx = self.out_proj(ctx)
            if self.broadcast_context:
                ctx = ctx.expand(-1, t, -1)
                out = tokens + self.gamma * ctx
            else:
                out = tokens.clone()
                out[:, self.fixed_idx:self.fixed_idx + 1, :] = out[:, self.fixed_idx:self.fixed_idx + 1, :] + self.gamma * ctx
        else:
            q = self.q_proj(tokens).view(n, t, self.heads, self.head_dim).permute(0, 2, 1, 3)
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(attn, dim=-1)
            ctx = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(n, t, c)
            ctx = self.out_proj(ctx)
            out = tokens + self.gamma * ctx

        out = out.reshape(b, d, h, w, t, c).permute(0, 4, 5, 1, 2, 3)
        return out


class PCCTA(AttentionPlugin):
    def __init__(self, channels: int, n_phases: int = 3, reduction: int = 8, return_fused: bool = False) -> None:
        super().__init__()
        reduced = max(channels // reduction, 1)
        self.n_phases = n_phases
        self.return_fused = return_fused
        self.returns_fused = return_fused
        self.phase_embedding = nn.Parameter(torch.zeros(1, n_phases))
        self.phase_mlp = nn.Sequential(
            nn.Linear(n_phases, n_phases),
            nn.GELU(),
            nn.Linear(n_phases, n_phases),
        )
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, reduced),
            nn.GELU(),
            nn.Linear(reduced, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, context: Dict[str, Any] | None = None) -> torch.Tensor:
        if x.ndim != 6:
            return x
        _, t, _, _, _, _ = x.shape
        phase_embedding = self.phase_embedding[:, :t]
        s = x.mean(dim=(-1, -2, -3))
        phase_logits = self.phase_mlp(s.mean(dim=2) + phase_embedding)
        phase_scale = torch.softmax(phase_logits, dim=1)
        channel_scale = _identity_centered_scale(self.channel_mlp(s.mean(dim=1)))
        gated = x * phase_scale[:, :, None, None, None, None] * channel_scale[:, None, :, None, None, None]
        if self.return_fused:
            return gated.sum(dim=1)
        return x + gated


class PhaseFusion(AttentionPlugin):
    returns_fused = True

    def __init__(self, n_phases: int = 3) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.ones(n_phases))

    def forward(self, x: torch.Tensor, context: Dict[str, Any] | None = None) -> torch.Tensor:
        if x.ndim != 6:
            return x
        t = x.shape[1]
        alpha = torch.softmax(self.weights[:t], dim=0)
        return (x * alpha[None, :, None, None, None, None]).sum(dim=1)



def build_attention_stack(
    specs: Iterable[Dict[str, Any]] | None,
    channels: int,
    n_phases: int,
    point_name: str,
    fixed_idx: int = 1,
    ensure_fusion: bool = False,
) -> AttentionStack:
    plugins: List[AttentionPlugin] = []
    specs = list(specs or [])
    for spec in specs:
        name = str(spec.get('name', '')).lower().strip()
        if name in {'se', 'channel_attention_se'}:
            plugins.append(ChannelAttentionSE(channels=channels, reduction=int(spec.get('reduction', 8))))
        elif name == 'eca':
            plugins.append(ECA3D(channels=channels, kernel_size=int(spec.get('kernel_size', 3))))
        elif name in {'phase_self_attention', 'tsa', 'phase_cross_attention'}:
            plugins.append(
                PhaseSelfAttention(
                    channels=channels,
                    heads=int(spec.get('heads', 4)),
                    fixed_idx=int(spec.get('fixed_idx', fixed_idx)),
                    fixed_as_query=bool(spec.get('fixed_as_query', True)),
                    broadcast_context=bool(spec.get('broadcast_context', True)),
                    init_gain=float(spec.get('init_gain', 0.1)),
                )
            )
        elif name == 'pccta':
            plugins.append(
                PCCTA(
                    channels=channels,
                    n_phases=n_phases,
                    reduction=int(spec.get('reduction', 8)),
                    return_fused=bool(spec.get('return_fused', point_name == 'P4')),
                )
            )
        elif name in {'phase_fusion', 'fusion'}:
            plugins.append(PhaseFusion(n_phases=n_phases))
        else:
            raise ValueError(f'Неизвестный attention module: {name}')

    if ensure_fusion:
        if not plugins:
            plugins = [PhaseFusion(n_phases=n_phases)]
        elif not getattr(plugins[-1], 'returns_fused', False):
            plugins.append(PhaseFusion(n_phases=n_phases))
    return AttentionStack(plugins)
