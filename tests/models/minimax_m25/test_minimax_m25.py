# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU tests of the MiniMax-M2 model directory: registration, the TP Q/K norm,
the checkpoint name mapping and the plan snapshots."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import vllm_torchtpu.models.minimax_m25.model as mm_model
from vllm_torchtpu.models.minimax_m25.model import (
    MiniMaxM2ForCausalLM,
    _mtp_mapper,
    qk_rms_norm_tp,
)
from vllm_torchtpu.models.minimax_m25.plans import PLANS


def test_register_points_at_the_model_directory():
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu.models import register_model_directories

    register_model_directories()
    model_cls = ModelRegistry.models["MiniMaxM2ForCausalLM"].load_model_cls()
    assert model_cls is MiniMaxM2ForCausalLM


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.double()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.double()


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_qk_norm_over_shards_equals_full_width_norm(monkeypatch, tp_size):
    """Each TP rank's slice, normalized with the all-reduced variance, is the
    matching slice of the RMSNorm over all heads (MiniMax-M2.5: 48 Q and 8 KV
    heads of 128)."""
    gen = torch.Generator().manual_seed(0)
    tokens, q_dim, k_dim, eps = 5, 48 * 128, 8 * 128, 1e-6
    q = torch.randn(tokens, q_dim, generator=gen).bfloat16()
    k = torch.randn(tokens, k_dim, generator=gen).bfloat16() * 3
    qw = (1 + 0.1 * torch.randn(q_dim, generator=gen)).bfloat16()
    kw = (1 + 0.1 * torch.randn(k_dim, generator=gen)).bfloat16()
    qs, ks = q.chunk(tp_size, -1), k.chunk(tp_size, -1)
    qws, kws = qw.chunk(tp_size, -1), kw.chunk(tp_size, -1)
    local = [
        torch.stack((a.float().pow(2).mean(-1), b.float().pow(2).mean(-1)), dim=-1)
        for a, b in zip(qs, ks)
    ]
    total = sum(local)
    monkeypatch.setattr(mm_model, "tensor_model_parallel_all_reduce", lambda v: total)
    outs = [
        qk_rms_norm_tp(qs[r], ks[r], qws[r], kws[r], eps, tp_size)
        for r in range(tp_size)
    ]
    q_out = torch.cat([o[0] for o in outs], -1)
    k_out = torch.cat([o[1] for o in outs], -1)
    assert q_out.dtype == k_out.dtype == torch.bfloat16
    torch.testing.assert_close(q_out.double(), _rms(q, qw, eps), atol=0.02, rtol=0.01)
    torch.testing.assert_close(k_out.double(), _rms(k, kw, eps), atol=0.06, rtol=0.01)


def test_checkpoint_names_map_to_stacked_qkv_and_drop_mtp_layers():
    config = SimpleNamespace(num_hidden_layers=62, num_mtp_modules=3)
    mapper = MiniMaxM2ForCausalLM.hf_to_vllm_mapper | _mtp_mapper(config)
    names = [
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.61.block_sparse_moe.experts.3.w1.weight",
        "model.layers.62.self_attn.q_proj.weight",
        "model.layers.64.block_sparse_moe.gate.weight",
    ]
    mapped = list(mapper.apply((n, torch.zeros(1)) for n in names))
    assert [m[0] for m in mapped][:2] == [
        "model.layers.0.self_attn.qkv_proj.weight",
        "model.layers.61.block_sparse_moe.experts.3.w1.weight",
    ]
    assert len(mapped) == 2


def test_qk_norm_with_replicated_kv_heads(monkeypatch):
    """TP 16 over 8 KV heads: every K slice is held by two ranks, so the
    all-reduced K variance counts each slice twice and its mean is still the
    full-width one."""
    gen = torch.Generator().manual_seed(1)
    tp_size, tokens, q_dim, k_dim, eps = 16, 3, 48 * 128, 8 * 128, 1e-6
    q = torch.randn(tokens, q_dim, generator=gen).bfloat16()
    k = torch.randn(tokens, k_dim, generator=gen).bfloat16()
    qw = (1 + 0.1 * torch.randn(q_dim, generator=gen)).bfloat16()
    kw = (1 + 0.1 * torch.randn(k_dim, generator=gen)).bfloat16()
    replicas = tp_size // 8
    qs, qws = q.chunk(tp_size, -1), qw.chunk(tp_size, -1)
    ks = [c for c in k.chunk(8, -1) for _ in range(replicas)]
    kws = [c for c in kw.chunk(8, -1) for _ in range(replicas)]
    total = sum(
        torch.stack((a.float().pow(2).mean(-1), b.float().pow(2).mean(-1)), dim=-1)
        for a, b in zip(qs, ks)
    )
    monkeypatch.setattr(mm_model, "tensor_model_parallel_all_reduce", lambda v: total)
    outs = [
        qk_rms_norm_tp(qs[r], ks[r], qws[r], kws[r], eps, tp_size)
        for r in range(tp_size)
    ]
    k_out = torch.cat([outs[r][1] for r in range(0, tp_size, replicas)], -1)
    q_out = torch.cat([o[0] for o in outs], -1)
    torch.testing.assert_close(q_out.double(), _rms(q, qw, eps), atol=0.02, rtol=0.01)
    torch.testing.assert_close(k_out.double(), _rms(k, kw, eps), atol=0.02, rtol=0.01)


def test_plans_equal_their_snapshots():
    snapshots = (Path(mm_model.__file__).parent / "validation" / "plan_snapshots").glob(
        "*.json"
    )
    by_name = {}
    for path in snapshots:
        snap = json.loads(path.read_text())
        by_name[snap.pop("plan")] = snap
    assert by_name == PLANS
