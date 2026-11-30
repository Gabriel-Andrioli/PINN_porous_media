"""
Neural network architectures for the Buckley-Leverett equation.

Includes the baseline pointwise MLP (`VanillaPINN`) and the sequence-to-sequence
Encoder-Decoder GRU with Bahdanau attention (`PIANN`), both strictly free of
analytical Welge shock information.
"""

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _interp_1d_batch(
    x_src: torch.Tensor,
    y_src: torch.Tensor,
    x_dst: torch.Tensor,
) -> torch.Tensor:
    """Piecewise-linear 1D interpolation of batched profiles onto a target grid."""
    x_q = torch.clamp(x_dst, x_src[0], x_src[-1])
    idx_hi = torch.searchsorted(x_src, x_q).clamp(1, x_src.shape[0] - 1)
    idx_lo = idx_hi - 1
    x_lo = x_src[idx_lo]
    x_hi = x_src[idx_hi]
    weight = (x_q - x_lo) / (x_hi - x_lo + 1.0e-12)
    return y_src[:, idx_lo] * (1.0 - weight) + y_src[:, idx_hi] * weight


class VanillaPINN(nn.Module):
    """
    Standard fully connected MLP with fixed tanh activations.
    """

    def __init__(self, layers: Sequence[int]) -> None:
        super().__init__()
        if len(layers) < 2:
            raise ValueError("layers must contain at least input and output sizes.")

        self.layers = nn.ModuleList(
            [nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)]
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Evaluate baseline PINN output S_theta(x, t)."""
        hidden = torch.cat([x, t], dim=1)
        for layer in self.layers[:-1]:
            hidden = torch.tanh(layer(hidden))
        return self.layers[-1](hidden)


class PIANN(nn.Module):
    """
    Physics-Informed Attention Neural Network (Encoder-Decoder GRU + Attention).

    Adapted from Rodriguez-Torrado et al. (2022) for CO2-brine drainage with
    hard initial and inlet boundary constraints and zero analytical leakage.
    """

    def __init__(self, hidden_dim: int = 48, n_spatial: int = 65) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_spatial = n_spatial
        self.register_buffer("x_grid", torch.linspace(0.0, 1.0, n_spatial))

        self.init_proj = nn.Linear(1, hidden_dim)
        self.enc_gru = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.attn_d = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_y = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_v = nn.Linear(hidden_dim, 1, bias=False)
        self.dec_cell = nn.GRUCell(input_size=1 + hidden_dim, hidden_size=hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        t: torch.Tensor,
        x_grid: Optional[torch.Tensor] = None,
        s_inlet: float = 0.0,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict spatial saturation profiles along `x_grid` for each time in `t`.

        Always executes the GRU on the trained `self.x_grid` resolution so step
        dynamics stay consistent, then linearly interpolates onto `x_grid` if needed.
        """
        t_col = t.view(-1, 1)
        batch_size = t_col.shape[0]
        native_x = self.x_grid
        n_native = self.n_spatial

        h0 = torch.tanh(self.init_proj(t_col)).unsqueeze(0)
        x_seq = native_x[1:].view(1, n_native - 1, 1).expand(batch_size, n_native - 1, 1)
        enc_out, h_end = self.enc_gru(x_seq, h0)
        k_proj = self.attn_y(enc_out)

        dec_hidden = h_end.squeeze(0)
        u_prev = torch.full(
            (batch_size, 1),
            s_inlet,
            dtype=t_col.dtype,
            device=t_col.device,
        )
        outputs: List[torch.Tensor] = [u_prev]
        attn_list: List[torch.Tensor] = []

        for _ in range(n_native - 1):
            q_proj = self.attn_d(dec_hidden).unsqueeze(1)
            scores = self.attn_v(torch.tanh(q_proj + k_proj)).squeeze(-1)
            alpha = F.softmax(scores, dim=-1)
            context = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)

            dec_hidden = self.dec_cell(torch.cat([u_prev, context], dim=-1), dec_hidden)
            u_raw = torch.sigmoid(self.out_proj(dec_hidden))
            outputs.append(u_raw)
            if return_attention:
                attn_list.append(alpha)
            u_prev = u_raw

        u_pred = torch.cat(outputs, dim=1)

        # Hard initial condition at t = 0 on native grid
        is_t0 = t_col <= 1.0e-12
        if is_t0.any():
            ic_row = torch.ones_like(u_pred)
            ic_row[:, 0] = s_inlet
            u_pred = torch.where(is_t0, ic_row, u_pred)

        # Interpolate onto arbitrary query grid while keeping exact IC at t = 0
        if x_grid is not None and (
            x_grid.shape != native_x.shape
            or not torch.allclose(x_grid, native_x, atol=1.0e-6)
        ):
            u_pred = _interp_1d_batch(native_x, u_pred, x_grid)
            if is_t0.any():
                ic_interp = torch.where(
                    x_grid.view(1, -1) <= 1.0e-12,
                    torch.full((1, x_grid.shape[0]), s_inlet, dtype=u_pred.dtype, device=u_pred.device),
                    torch.ones((1, x_grid.shape[0]), dtype=u_pred.dtype, device=u_pred.device),
                ).expand(batch_size, -1)
                u_pred = torch.where(is_t0, ic_interp, u_pred)

        if return_attention:
            return u_pred, torch.stack(attn_list, dim=1)
        return u_pred
