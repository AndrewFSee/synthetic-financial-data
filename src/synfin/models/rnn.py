"""Recurrent stacks shared by the VAE and TimeGAN modules."""

from __future__ import annotations

import re
from typing import Tuple, Type, Union

import torch
import torch.nn as nn
from torch import Tensor

_FUSED_KEY = re.compile(r"(weight_ih|weight_hh|bias_ih|bias_hh)_l(\d+)")


class StackedRNN(nn.Module):
    """Multi-layer LSTM/GRU with dropout between layers, built from one-layer RNNs.

    Equivalent to ``rnn_cls(..., num_layers=n, dropout=p, batch_first=True)``. It
    exists because that fused form keeps its dropout state inside cuDNN, and on
    Windows (seen with torch 2.11.0+cu128) destroying that state aborts Python at
    exit with 0xC0000409. Training looked fine and saved its checkpoint, but the
    process reported failure, which stopped anything chained after it. Here cuDNN
    only ever runs dropout-free layers.

    Checkpoints saved with the fused form (``weight_ih_l1``, ...) still load.
    """

    def __init__(
        self,
        rnn_cls: Union[Type[nn.LSTM], Type[nn.GRU]],
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.is_lstm = rnn_cls is nn.LSTM
        self.layers = nn.ModuleList(
            rnn_cls(input_size if i == 0 else hidden_size, hidden_size, batch_first=True)
            for i in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, hx=None) -> Tuple[Tensor, Union[Tensor, Tuple[Tensor, Tensor]]]:
        """Same inputs and outputs as a ``batch_first`` ``nn.LSTM`` / ``nn.GRU``."""
        finals = []
        for i, layer in enumerate(self.layers):
            if hx is None:
                state = None
            elif self.is_lstm:
                state = (hx[0][i : i + 1].contiguous(), hx[1][i : i + 1].contiguous())
            else:
                state = hx[i : i + 1].contiguous()
            x, final = layer(x if i == 0 else self.dropout(x), state)
            finals.append(final)
        if self.is_lstm:
            return x, (torch.cat([f[0] for f in finals]), torch.cat([f[1] for f in finals]))
        return x, torch.cat(finals)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for key in [k for k in state_dict if k.startswith(prefix)]:
            match = _FUSED_KEY.fullmatch(key[len(prefix) :])
            if match:
                name, layer = match.groups()
                state_dict[f"{prefix}layers.{layer}.{name}_l0"] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def make_rnn(
    rnn_cls: Union[Type[nn.LSTM], Type[nn.GRU]],
    input_size: int,
    hidden_size: int,
    num_layers: int = 1,
    dropout: float = 0.0,
) -> nn.Module:
    """Build a ``batch_first`` RNN; dropout applies between layers.

    Args:
        rnn_cls: ``nn.LSTM`` or ``nn.GRU``.
        input_size: Input features per step.
        hidden_size: Hidden size of every layer.
        num_layers: Number of layers.
        dropout: Dropout rate between layers (ignored for a single layer).

    Returns:
        A plain ``rnn_cls`` when no dropout applies, else a :class:`StackedRNN`.
    """
    if num_layers > 1 and dropout > 0:
        return StackedRNN(rnn_cls, input_size, hidden_size, num_layers, dropout)
    return rnn_cls(input_size, hidden_size, num_layers=num_layers, batch_first=True)
