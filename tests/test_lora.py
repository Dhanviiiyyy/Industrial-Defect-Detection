import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from src.engine import finetune_lora  # noqa: E402
from src.models import LoRALinear, _FusedQKVLoRA, count_lora_parameters, inject_lora_into_attention  # noqa: E402


class TinyBackbone(nn.Module):
    """Minimal DINOv2-like block: a fused qkv projection, pooled to (B, D)."""

    def __init__(self, dim: int = 12) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Linear(12, dim)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, 3 * dim)

    def forward(self, x):
        h = self.proj(x.flatten(1))
        q, k, v = self.attn.qkv(h).split(self.dim, dim=-1)
        return q + k + v


def make_backbone(rank=4):
    torch.manual_seed(0)
    m = TinyBackbone()
    for p in m.parameters():
        p.requires_grad = False
    assert inject_lora_into_attention(m, rank=rank, alpha=8, dropout=0.0) == 1
    return m


def test_lora_linear_is_identity_at_init():
    torch.manual_seed(0)
    base = nn.Linear(6, 5)
    x = torch.randn(4, 6)
    expected = base(x)
    assert torch.allclose(LoRALinear(base, rank=2, alpha=4, dropout=0.0)(x), expected)


def test_fused_qkv_is_identity_at_init_and_keeps_k_frozen():
    torch.manual_seed(0)
    fused = nn.Linear(8, 24)
    x = torch.randn(4, 8)
    before = fused(x).detach()
    wrapped = _FusedQKVLoRA(fused, dim=8, rank=2, alpha=4, dropout=0.0)
    assert torch.allclose(wrapped(x), before)

    with torch.no_grad():
        wrapped.lora_B_q.fill_(0.1)
        wrapped.lora_B_v.fill_(0.1)
    after = wrapped(x)
    assert not torch.allclose(after[:, :8], before[:, :8])      # Q changed
    assert torch.allclose(after[:, 8:16], before[:, 8:16])      # K unchanged
    assert not torch.allclose(after[:, 16:], before[:, 16:])    # V changed


def test_only_lora_parameters_are_trainable():
    m = make_backbone(rank=4)
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)
    assert count_lora_parameters(m) == 4 * 4 * 12  # A_q, B_q, A_v, B_v with in=out=12, rank 4


def test_multihead_attention_is_skipped_not_faked():
    m = nn.Sequential(nn.MultiheadAttention(8, 2, batch_first=True))
    assert inject_lora_into_attention(m, rank=2, alpha=4) == 0
    assert count_lora_parameters(m) == 0


def _loader(n, seed, shuffle):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 2, 2, generator=g)
    y = (x.flatten(1).sum(dim=1) > 0).long()
    return DataLoader(TensorDataset(x, y), batch_size=16, shuffle=shuffle), y


def test_finetune_updates_adapters_and_reports_metrics():
    m = make_backbone()
    frozen_state = {k: v.clone() for k, v in m.state_dict().items() if "lora_" not in k}
    train, y_train = _loader(96, 1, True)
    val, _ = _loader(48, 2, False)
    test, _ = _loader(48, 3, False)

    result = finetune_lora(
        m, feature_dim=12, train_loader=train, val_loader=val, test_loader=test,
        train_labels=y_train.numpy(), device=torch.device("cpu"), epochs=15, patience=15,
        head_lr=1e-2, lora_lr=1e-2,
    )

    assert m.attn.qkv.lora_B_q.abs().sum() > 0  # adapters actually trained
    for k, v in m.state_dict().items():
        if "lora_" not in k:
            assert torch.equal(v, frozen_state[k]), f"frozen weight {k} changed"
    assert result.trainable_params == count_lora_parameters(m) + 12 * 2 + 2
    assert 1 <= result.best_epoch <= 15
    assert result.metrics.auroc is not None and result.metrics.auroc > 0.6  # learns the toy task
