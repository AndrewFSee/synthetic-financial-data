"""StackedRNN must match PyTorch's fused multi-layer RNN without using cuDNN dropout."""

import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from synfin.models.rnn import StackedRNN, make_rnn
from synfin.models.timegan import TimeGAN
from synfin.models.vae_copula import VAECopula


def _pair(cls):
    """A fused RNN and a StackedRNN loaded from its (old-style) state dict."""
    fused = cls(5, 8, num_layers=3, dropout=0.3, batch_first=True)
    stacked = make_rnn(cls, 5, 8, 3, 0.3)
    assert isinstance(stacked, StackedRNN)
    stacked.load_state_dict(fused.state_dict())
    return fused, stacked


@pytest.mark.parametrize("cls", [nn.LSTM, nn.GRU])
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("with_state", [True, False])
def test_matches_fused_rnn(cls, training, with_state):
    """Same outputs and final states, including the dropout masks for a given seed."""
    fused, stacked = _pair(cls)
    x, hx = torch.randn(4, 7, 5), None
    if with_state:
        hx = torch.randn(3, 4, 8)
        hx = (hx, torch.randn(3, 4, 8)) if cls is nn.LSTM else hx
    results = []
    for rnn in (fused, stacked):
        rnn.train(training)
        torch.manual_seed(0)
        out, final = rnn(x, hx)
        results.append([out, *(final if cls is nn.LSTM else [final])])
    for a, b in zip(*results):
        assert torch.allclose(a, b, atol=1e-6)


def test_same_initial_weights_as_fused_rnn():
    """A given seed still initializes a model to the same weights."""
    torch.manual_seed(0)
    fused = nn.LSTM(5, 8, num_layers=2, dropout=0.1, batch_first=True)
    torch.manual_seed(0)
    stacked = make_rnn(nn.LSTM, 5, 8, 2, 0.1)
    for a, b in zip(fused.parameters(), stacked.parameters()):
        assert torch.equal(a, b)


def test_no_dropout_keeps_the_plain_rnn():
    assert type(make_rnn(nn.GRU, 5, 8, 3, 0.0)) is nn.GRU
    assert type(make_rnn(nn.LSTM, 5, 8, 1, 0.5)) is nn.LSTM


def test_models_never_use_fused_dropout():
    models = [
        VAECopula(input_dim=5, hidden_dim=8, latent_dim=4, num_layers=2, dropout=0.1),
        TimeGAN(input_dim=5, hidden_dim=8, num_layers=3, dropout=0.1),
    ]
    rnns = [m for model in models for m in model.modules() if isinstance(m, nn.RNNBase)]
    assert rnns and all(r.dropout == 0 for r in rnns)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_training_process_exits_cleanly():
    """Regression: on Windows the process aborted at exit after LSTM-dropout training."""
    code = (
        "import torch\n"
        "from synfin.models.vae_copula import VAECopula\n"
        "m = VAECopula(input_dim=5, hidden_dim=8, latent_dim=4, num_layers=2, dropout=0.1).cuda()\n"
        "m.negative_elbo(torch.randn(4, 30, 5).cuda())[0].backward()\n"
        "print('done')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "done"
    assert result.returncode == 0
