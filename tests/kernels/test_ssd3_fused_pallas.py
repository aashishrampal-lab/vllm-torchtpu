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
"""Correctness, shape-envelope, and Mosaic lowering tests for fused SSD-3 kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export

from vllm_torchtpu.kernels.ssd_scan import (
    PackedSSD3Prefill,
    is_supported_by_ssd3_decode_pallas,
    is_supported_by_ssd3_fused_pallas,
    is_supported_by_ssd3_prefill_pallas,
    ssd3_decode_inplace_pallas,
    ssd3_fused_ragged_prefill_pallas,
)
from vllm_torchtpu.kernels.ssd_scan.ssd3_fused_pallas import (
    _select_decode_head_block,
    _select_prefill_head_block,
    _ssd3_decode_inplace_reference,
    _ssd3_fused_ragged_prefill_reference,
)


class _FakeTpuDevice:
    def __init__(self, device_kind: str):
        self.device_kind = device_kind
        self.platform = "tpu"
        self.num_cores = 1


def _make_decode_inputs(
    *,
    num_slots: int,
    k_cap: int,
    num_heads: int,
    mimo_rank: int,
    head_dim: int,
    d_state: int,
    in_dtype,
    rec_dtype,
    seed: int = 101,
):
    rng = jax.random.key(seed)
    ks = jax.random.split(rng, 9)
    rec = (
        jax.random.normal(ks[0], (num_slots, num_heads, head_dim, d_state)) * 0.2
    ).astype(rec_dtype)
    x0 = (
        jax.random.normal(ks[1], (k_cap, num_heads, mimo_rank, head_dim)) * 0.3
    ).astype(in_dtype)
    k0 = (
        jax.random.normal(ks[2], (k_cap, num_heads, mimo_rank, d_state)) * 0.3
    ).astype(in_dtype)
    q0 = (
        jax.random.normal(ks[3], (k_cap, num_heads, mimo_rank, d_state)) * 0.3
    ).astype(in_dtype)
    px0 = jax.random.normal(ks[4], (k_cap, num_heads, mimo_rank, head_dim)) * 0.2
    pk0 = jax.random.normal(ks[5], (k_cap, num_heads, mimo_rank, d_state)) * 0.2
    eadt = jax.random.uniform(ks[6], (k_cap, num_heads), minval=0.5, maxval=0.99)
    gam = jax.random.uniform(ks[7], (k_cap, num_heads), minval=0.05, maxval=0.3)
    bet = jax.random.uniform(ks[8], (k_cap, num_heads), minval=0.05, maxval=0.3)
    # Mixed batch of 4 active rows in k_cap=6:
    # row 0: carried decode -> writes slot 2
    # row 1: prefill row (is_decode=False) -> skipped
    # row 2: carried decode -> writes slot 1
    # row 3: fresh decode with invalid write slot (valid_slot=False)
    # rows 4..5: inactive beyond num_active=4 (slot 0 must stay untouched!)
    slots = jnp.array([2, 5, 1, 7, -1, 0], dtype=jnp.int32)
    valid_slot = jnp.array([True, True, True, False, False, True])
    valid_init = jnp.array([True, True, True, False, False, True])
    is_decode = jnp.array([True, False, True, True, False, True])
    num_active = jnp.int32(4)
    return (
        rec,
        x0,
        k0,
        q0,
        px0,
        pk0,
        eadt,
        gam,
        bet,
        slots,
        valid_slot,
        valid_init,
        is_decode,
        num_active,
    )


def _decode_numpy_reference(
    rec,
    x0,
    k0,
    q0,
    px0,
    pk0,
    eadt,
    gam,
    bet,
    slots,
    valid_slot,
    valid_init,
    is_decode,
    num_active,
) -> tuple[np.ndarray, np.ndarray]:
    rec_np = np.asarray(rec.astype(jnp.float32), dtype=np.float32).copy()
    x_np = np.asarray(x0.astype(jnp.float32), dtype=np.float32)
    k_np = np.asarray(k0.astype(jnp.float32), dtype=np.float32)
    q_np = np.asarray(q0.astype(jnp.float32), dtype=np.float32)
    px_np = np.asarray(px0.astype(jnp.float32), dtype=np.float32)
    pk_np = np.asarray(pk0.astype(jnp.float32), dtype=np.float32)
    eadt_np = np.asarray(eadt, dtype=np.float32)
    gam_np = np.asarray(gam, dtype=np.float32)
    bet_np = np.asarray(bet, dtype=np.float32)
    y_np = np.zeros_like(x_np)
    num_slots = rec_np.shape[0]
    n_act = min(int(num_active), x_np.shape[0])
    for s in range(n_act):
        if not bool(is_decode[s]):
            continue
        slot = int(slots[s])
        in_bounds = 0 <= slot < num_slots
        if bool(valid_init[s]) and in_bounds:
            trap = (
                np.einsum("hrp,hrn->hpn", px_np[s], pk_np[s]) * bet_np[s][:, None, None]
            )
            s_aug = rec_np[slot] + trap
        else:
            s_aug = np.zeros_like(rec_np[0])
        kv = np.einsum("hrp,hrn->hpn", x_np[s], k_np[s]) * gam_np[s][:, None, None]
        s_new = s_aug * eadt_np[s][:, None, None] + kv
        y_np[s] = np.einsum("hrn,hpn->hrp", q_np[s], s_new)
        if bool(valid_slot[s]) and in_bounds:
            rec_np[slot] = np.asarray(
                jnp.asarray(s_new).astype(rec.dtype).astype(jnp.float32)
            )
    return rec_np, y_np


def _make_prefill_inputs(
    *,
    num_heads: int,
    mimo_rank: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    in_dtype,
    rec_dtype,
    is_mimo: bool | None = None,
    seed: int = 202,
):
    resolved_is_mimo = mimo_rank > 1 if is_mimo is None else is_mimo
    block_len = chunk_size * mimo_rank
    max_chunks = 4
    num_active_chunks = 3
    t_pad = 3 * chunk_size + 16
    num_slots = 8
    max_init = 2
    rng = jax.random.key(seed)
    ks = jax.random.split(rng, 12)

    v_p = (jax.random.normal(ks[0], (num_heads, t_pad, head_dim)) * 0.3).astype(
        in_dtype
    )
    b_p = (
        jax.random.normal(ks[1], (num_heads, t_pad * mimo_rank, d_state)) * 0.3
    ).astype(in_dtype)
    c_p = (
        jax.random.normal(ks[2], (num_heads, t_pad * mimo_rank, d_state)) * 0.3
    ).astype(in_dtype)
    z_p = (
        (jax.random.normal(ks[3], (num_heads, t_pad, head_dim)) * 0.3).astype(in_dtype)
        if resolved_is_mimo
        else None
    )

    # Seq 0 spans 2 chunks (chunk 0 full, chunk 1 has tail padding after half chunk)
    # with initial state carry -> writes slot 3.
    # Seq 1 spans 1 chunk starting freshly at chunk 2 -> writes slot 5.
    # Chunk 3 is inactive and must not write slot 0.
    adt_q = -jax.random.uniform(
        ks[4], (max_chunks, num_heads, chunk_size), minval=0.01, maxval=0.2
    )
    w_q = jax.random.uniform(
        ks[5], (max_chunks, num_heads, chunk_size), minval=0.05, maxval=0.3
    )
    gam_q = jax.random.uniform(
        ks[6], (max_chunks, num_heads, chunk_size), minval=0.05, maxval=0.3
    )
    tail_start = max(1, chunk_size // 2)
    adt_q = adt_q.at[1, :, tail_start:].set(0.0).at[3].set(0.0)
    w_q = w_q.at[1, :, tail_start:].set(0.0).at[3].set(0.0)
    gam_q = gam_q.at[1, :, tail_start:].set(0.0).at[3].set(0.0)

    if resolved_is_mimo and mimo_rank > 1:
        adt_z = jnp.zeros(
            (max_chunks, num_heads, chunk_size, mimo_rank - 1), dtype=jnp.float32
        )
        adt_c = jnp.concatenate([adt_q[..., None], adt_z], axis=-1).reshape(
            max_chunks, num_heads, block_len
        )
        w_c = jnp.broadcast_to(
            w_q[..., None], (max_chunks, num_heads, chunk_size, mimo_rank)
        ).reshape(max_chunks, num_heads, block_len)
        gam_c = jnp.broadcast_to(
            gam_q[..., None], (max_chunks, num_heads, chunk_size, mimo_rank)
        ).reshape(max_chunks, num_heads, block_len)
    else:
        adt_c, w_c, gam_c = adt_q, w_q, gam_q

    D = jax.random.normal(ks[7], (num_heads,)) * 0.5
    mx = (
        jax.random.normal(ks[8], (num_heads, mimo_rank, head_dim)) * 0.3
        if resolved_is_mimo
        else None
    )
    mo = (
        jax.random.normal(ks[9], (num_heads, mimo_rank, head_dim)) * 0.3
        if resolved_is_mimo
        else None
    )
    mz = (
        jax.random.normal(ks[10], (num_heads, mimo_rank, head_dim)) * 0.5
        if resolved_is_mimo
        else None
    )
    init_h = jax.random.normal(ks[11], (max_init, num_heads, head_dim, d_state)) * 0.2
    rec = (
        jax.random.normal(ks[0], (num_slots, num_heads, head_dim, d_state)) * 0.1
    ).astype(rec_dtype)

    packed = PackedSSD3Prefill(
        v_packed=v_p,
        B_packed=b_p,
        C_packed=c_p,
        adt_c=adt_c,
        w_c=w_c,
        gamma_c=gam_c,
        z_packed=z_p,
        chunk_tok_start=jnp.array([0, chunk_size, 2 * chunk_size, 0], dtype=jnp.int32),
        chunk_is_start=jnp.array([1, 0, 1, 1], dtype=jnp.int32),
        chunk_has_init=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        chunk_init_idx=jnp.array([0, 0, 1, 0], dtype=jnp.int32),
        chunk_out_slot=jnp.array([-1, 3, 5, 0], dtype=jnp.int32),
        num_active_chunks=jnp.int32(num_active_chunks),
        active_prefill_seq=jnp.array([True, True]),
        valid_prefill_tok=jnp.ones((chunk_size,), dtype=bool),
        tok_c=jnp.zeros((chunk_size,), dtype=jnp.int32),
        tok_l=jnp.zeros((chunk_size,), dtype=jnp.int32),
        chunk_valid_len=jnp.array(
            [chunk_size, tail_start, chunk_size, 0], dtype=jnp.int32
        ),
    )
    return packed, D, mx, mo, mz, init_h, rec, num_active_chunks


def _prefill_numpy_reference(
    packed: PackedSSD3Prefill,
    D: jax.Array,
    mx: jax.Array | None,
    mo: jax.Array | None,
    mz: jax.Array | None,
    init_h: jax.Array,
    rec: jax.Array,
    *,
    chunk_size: int,
    mimo_rank: int,
    is_mimo: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent per-token sequential NumPy reference for ragged prefill."""
    H, _, P = packed.v_packed.shape
    N = packed.B_packed.shape[-1]
    R = mimo_rank
    has_any_mimo_arg = any(arg is not None for arg in (packed.z_packed, mx, mo, mz))
    resolved_is_mimo = (R > 1 or has_any_mimo_arg) if is_mimo is None else is_mimo
    max_chunks = packed.chunk_tok_start.shape[0]
    n_act = int(packed.num_active_chunks)

    v_np = np.asarray(packed.v_packed.astype(jnp.float32), dtype=np.float32)
    b_np = np.asarray(packed.B_packed.astype(jnp.float32), dtype=np.float32)
    c_np = np.asarray(packed.C_packed.astype(jnp.float32), dtype=np.float32)
    z_np = (
        None
        if packed.z_packed is None
        else np.asarray(packed.z_packed.astype(jnp.float32), dtype=np.float32)
    )
    adt_np = np.asarray(packed.adt_c, dtype=np.float32)
    w_np = np.asarray(packed.w_c, dtype=np.float32)
    gam_np = np.asarray(packed.gamma_c, dtype=np.float32)
    d_np = np.asarray(D, dtype=np.float32)
    mx_np = None if mx is None else np.asarray(mx, dtype=np.float32)
    mo_np = None if mo is None else np.asarray(mo, dtype=np.float32)
    mz_np = None if mz is None else np.asarray(mz, dtype=np.float32)
    init_np = np.asarray(init_h, dtype=np.float32)
    rec_np = np.asarray(rec.astype(jnp.float32), dtype=np.float32).copy()

    y_out = np.zeros((max_chunks, H, chunk_size, P), dtype=np.float32)
    state = np.zeros((H, P, N), dtype=np.float32)

    for c_i in range(n_act):
        t0 = int(packed.chunk_tok_start[c_i])
        if int(packed.chunk_is_start[c_i]) != 0:
            init_idx = int(packed.chunk_init_idx[c_i])
            if (
                int(packed.chunk_has_init[c_i]) != 0
                and 0 <= init_idx < init_np.shape[0]
            ):
                state = init_np[init_idx].copy()
            else:
                state = np.zeros((H, P, N), dtype=np.float32)

        valid_len = (
            chunk_size
            if packed.chunk_valid_len is None
            else max(0, min(chunk_size, int(packed.chunk_valid_len[c_i])))
        )
        for l_i in range(valid_len):
            tok_adt = adt_np[c_i, :, l_i * R]
            tok_w = w_np[c_i, :, l_i * R]
            tok_gam = gam_np[c_i, :, l_i * R]
            decay = np.exp(np.clip(tok_adt, -100.0, 0.0))
            state_dec = state * decay[:, None, None]

            v_t = v_np[:, t0 + l_i, :]  # (H, P)
            b_t = b_np[:, (t0 + l_i) * R : (t0 + l_i + 1) * R, :]  # (H, R, N)
            c_t = c_np[:, (t0 + l_i) * R : (t0 + l_i + 1) * R, :]  # (H, R, N)

            if resolved_is_mimo:
                assert mx_np is not None and mo_np is not None and mz_np is not None
                assert z_np is not None
                x_t = v_t[:, None, :] * mx_np  # (H, R, P)
                y_prev = np.einsum("hrn,hpn->hrp", c_t, state_dec)
                cb = np.einsum("hrn,hsn->hrs", c_t, b_t)
                y_diag = np.einsum("hrs,hsp->hrp", cb, x_t) * tok_gam[:, None, None]
                y_tot = y_prev + y_diag + d_np[:, None, None] * x_t
                z_t = z_np[:, t0 + l_i, :][:, None, :] * mz_np
                sig = 1.0 / (1.0 + np.exp(-z_t))
                y_out[c_i, :, l_i, :] = np.sum(y_tot * (z_t * sig) * mo_np, axis=1)
                state = (
                    state_dec
                    + np.einsum("hrp,hrn->hpn", x_t, b_t) * tok_w[:, None, None]
                )
            else:
                b_s = b_t[:, 0, :]
                c_s = c_t[:, 0, :]
                y_prev = np.einsum("hn,hpn->hp", c_s, state_dec)
                cb = np.sum(c_s * b_s, axis=-1)
                y_diag = (cb * tok_gam)[:, None] * v_t
                y_out[c_i, :, l_i, :] = y_prev + y_diag + d_np[:, None] * v_t
                state = (
                    state_dec
                    + (v_t[:, :, None] * b_s[:, None, :]) * tok_w[:, None, None]
                )

        out_slot = int(packed.chunk_out_slot[c_i])
        if 0 <= out_slot < rec_np.shape[0]:
            rec_np[out_slot] = np.asarray(
                jnp.asarray(state).astype(rec.dtype).astype(jnp.float32)
            )
    return y_out, rec_np


def test_ssd3_fused_kernels_validate_input_shapes() -> None:
    inputs = _make_decode_inputs(
        num_slots=4,
        k_cap=6,
        num_heads=4,
        mimo_rank=1,
        head_dim=8,
        d_state=8,
        in_dtype=jnp.float32,
        rec_dtype=jnp.float32,
    )
    rec, x0, k0, q0, px0, pk0, eadt, gam, bet, slots, vslot, vinit, isdec, nact = inputs
    with pytest.raises(ValueError, match="Expected positive 4D X_0"):
        ssd3_decode_inplace_pallas(
            rec,
            x0[0],
            k0,
            q0,
            px0,
            pk0,
            eadt,
            gam,
            bet,
            slots,
            vslot,
            vinit,
            isdec,
            nact,
            interpret=True,
        )
    with pytest.raises(ValueError, match="Expected q_rot_0 shape"):
        ssd3_decode_inplace_pallas(
            rec,
            x0,
            k0,
            q0[..., :4],
            px0,
            pk0,
            eadt,
            gam,
            bet,
            slots,
            vslot,
            vinit,
            isdec,
            nact,
            interpret=True,
        )
    with pytest.raises(ValueError, match="Expected recurrent_state shape"):
        ssd3_decode_inplace_pallas(
            rec[:, :2],
            x0,
            k0,
            q0,
            px0,
            pk0,
            eadt,
            gam,
            bet,
            slots,
            vslot,
            vinit,
            isdec,
            nact,
            interpret=True,
        )

    packed, D, mx, mo, mz, init_h, p_rec, _ = _make_prefill_inputs(
        num_heads=4,
        mimo_rank=2,
        head_dim=8,
        d_state=8,
        chunk_size=4,
        in_dtype=jnp.float32,
        rec_dtype=jnp.float32,
    )
    with pytest.raises(ValueError, match="Expected positive chunk_size and mimo_rank"):
        ssd3_fused_ragged_prefill_pallas(
            packed,
            D,
            mx,
            mo,
            mz,
            init_h,
            p_rec,
            chunk_size=0,
            mimo_rank=2,
            interpret=True,
        )
    with pytest.raises(ValueError, match="Expected mimo_x shape"):
        ssd3_fused_ragged_prefill_pallas(
            packed,
            D,
            None,
            mo,
            mz,
            init_h,
            p_rec,
            chunk_size=4,
            mimo_rank=2,
            interpret=True,
        )
    with pytest.raises(ValueError, match="Expected D_param shape"):
        ssd3_fused_ragged_prefill_pallas(
            packed,
            D[:2],
            mx,
            mo,
            mz,
            init_h,
            p_rec,
            chunk_size=4,
            mimo_rank=2,
            interpret=True,
        )
    with pytest.raises(ValueError, match="t_pad"):
        ssd3_fused_ragged_prefill_pallas(
            packed._replace(
                v_packed=packed.v_packed[:, :2, :],
                B_packed=packed.B_packed[:, :4, :],
                C_packed=packed.C_packed[:, :4, :],
                z_packed=(
                    packed.z_packed[:, :2, :] if packed.z_packed is not None else None
                ),
            ),
            D,
            mx,
            mo,
            mz,
            init_h,
            p_rec,
            chunk_size=4,
            mimo_rank=2,
            interpret=True,
        )
    with pytest.raises(ValueError, match="Expected packed.chunk_valid_len shape"):
        ssd3_fused_ragged_prefill_pallas(
            packed._replace(chunk_valid_len=jnp.zeros((2,), dtype=jnp.int32)),
            D,
            mx,
            mo,
            mz,
            init_h,
            p_rec,
            chunk_size=4,
            mimo_rank=2,
            interpret=True,
        )
    # Explicit is_mimo mismatches and partial rank-1 MIMO args must raise ValueError.
    with pytest.raises(ValueError, match="Expected mimo_rank=1 when is_mimo=False"):
        ssd3_fused_ragged_prefill_pallas(
            packed,
            D,
            None,
            None,
            None,
            init_h,
            p_rec,
            chunk_size=4,
            mimo_rank=2,
            is_mimo=False,
            interpret=True,
        )
    packed_m1, D_m1, mx_m1, mo_m1, mz_m1, init_h_m1, rec_m1, _ = _make_prefill_inputs(
        num_heads=4,
        mimo_rank=1,
        is_mimo=True,
        head_dim=8,
        d_state=8,
        chunk_size=4,
        in_dtype=jnp.float32,
        rec_dtype=jnp.float32,
    )
    with pytest.raises(ValueError, match="to be None"):
        ssd3_fused_ragged_prefill_pallas(
            packed_m1,
            D_m1,
            mx_m1,
            mo_m1,
            mz_m1,
            init_h_m1,
            rec_m1,
            chunk_size=4,
            mimo_rank=1,
            is_mimo=False,
            interpret=True,
        )
    with pytest.raises(ValueError, match="Expected mimo_x shape"):
        ssd3_fused_ragged_prefill_pallas(
            packed_m1,
            D_m1,
            None,
            mo_m1,
            mz_m1,
            init_h_m1,
            rec_m1,
            chunk_size=4,
            mimo_rank=1,
            is_mimo=True,
            interpret=True,
        )
    with pytest.raises(ValueError, match="Expected mimo_x shape"):
        ssd3_fused_ragged_prefill_pallas(
            packed_m1,
            D_m1,
            None,
            mo_m1,
            mz_m1,
            init_h_m1,
            rec_m1,
            chunk_size=4,
            mimo_rank=1,
            interpret=True,
        )


def test_ssd3_support_predicates_and_vmem_head_blocks() -> None:
    """Verify alignment checks and VMEM-derived head blocking across TPU sizes."""
    # On CPU host without an AbstractMesh, TPU support predicates return False.
    assert not is_supported_by_ssd3_decode_pallas(
        num_heads=64, head_dim=64, d_state=128
    )
    assert not is_supported_by_ssd3_prefill_pallas(
        num_heads=64, head_dim=64, d_state=128, chunk_size=128
    )

    mesh_v4 = jax.sharding.AbstractMesh(
        (1,), ("x",), abstract_device=_FakeTpuDevice("TPU v4")
    )
    mesh_v6e = jax.sharding.AbstractMesh(
        (1,), ("x",), abstract_device=_FakeTpuDevice("TPU v6 lite")
    )

    with jax.sharding.use_abstract_mesh(mesh_v6e):
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=128, mimo_rank=1
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64,
            head_dim=64,
            d_state=128,
            chunk_size=128,
            mimo_rank=1,
            is_mimo=True,
        )
        assert not is_supported_by_ssd3_fused_pallas(
            num_heads=64,
            head_dim=64,
            d_state=128,
            chunk_size=32,
            mimo_rank=4,
            is_mimo=False,
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=32, mimo_rank=4
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=4, head_dim=16, d_state=128, chunk_size=16, mimo_rank=4
        )
        # Unaligned d_state, head_dim, chunk_size, or interpret=True -> False.
        assert not is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=64, chunk_size=128
        )
        assert not is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=4, d_state=128, chunk_size=128
        )
        assert not is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=4
        )
        assert not is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=128, interpret=True
        )
        # Unsupported TPU dtypes (float16, fp8, int8) must be rejected while
        # bfloat16 and float32 are accepted.
        for bad_dtype in (jnp.float16, jnp.float8_e4m3fn, jnp.int8):
            assert not is_supported_by_ssd3_decode_pallas(
                num_heads=8,
                head_dim=16,
                d_state=128,
                input_dtype=bad_dtype,
                rec_dtype=jnp.float32,
            )
            assert not is_supported_by_ssd3_decode_pallas(
                num_heads=8,
                head_dim=16,
                d_state=128,
                input_dtype=jnp.bfloat16,
                rec_dtype=bad_dtype,
            )
            assert not is_supported_by_ssd3_prefill_pallas(
                num_heads=8,
                head_dim=16,
                d_state=128,
                chunk_size=16,
                input_dtype=bad_dtype,
                rec_dtype=jnp.float32,
            )
            assert not is_supported_by_ssd3_prefill_pallas(
                num_heads=8,
                head_dim=16,
                d_state=128,
                chunk_size=16,
                input_dtype=jnp.bfloat16,
                rec_dtype=bad_dtype,
            )
            assert not is_supported_by_ssd3_fused_pallas(
                num_heads=8,
                head_dim=16,
                d_state=128,
                chunk_size=16,
                input_dtype=bad_dtype,
                rec_dtype=jnp.float32,
            )
        for ok_in in (jnp.bfloat16, jnp.float32):
            for ok_rec in (jnp.bfloat16, jnp.float32):
                assert is_supported_by_ssd3_fused_pallas(
                    num_heads=8,
                    head_dim=16,
                    d_state=128,
                    chunk_size=16,
                    input_dtype=ok_in,
                    rec_dtype=ok_rec,
                )

    # VMEM-derived head blocks match benchmarked geometry on 128 MiB and shrink
    # safely on 16 MiB VMEM (or return None when even 1 head overflows).
    hg_dec_v6e = _select_decode_head_block(
        64,
        64,
        128,
        1,
        input_dtype=jnp.bfloat16,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=128 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    hg_dec_v4_large = _select_decode_head_block(
        64,
        128,
        256,
        1,
        input_dtype=jnp.bfloat16,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=16 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    hg_pre_v6e = _select_prefill_head_block(
        64,
        64,
        128,
        128,
        1,
        input_dtype=jnp.bfloat16,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=128 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    hg_pre_oom = _select_prefill_head_block(
        64,
        64,
        128,
        128,
        1,
        input_dtype=jnp.float32,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=64 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    hg_pre_siso_tight = _select_prefill_head_block(
        8,
        64,
        128,
        128,
        1,
        is_mimo=False,
        input_dtype=jnp.float32,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=7 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    hg_pre_mimo1_tight = _select_prefill_head_block(
        8,
        64,
        128,
        128,
        1,
        is_mimo=True,
        input_dtype=jnp.float32,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=7 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    hg_pre_siso_2mb = _select_prefill_head_block(
        8,
        64,
        128,
        128,
        1,
        is_mimo=False,
        input_dtype=jnp.float32,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=2 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    hg_pre_mimo1_2mb = _select_prefill_head_block(
        8,
        64,
        128,
        128,
        1,
        is_mimo=True,
        input_dtype=jnp.float32,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=2 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    assert hg_dec_v6e == 32
    assert hg_dec_v4_large is not None and hg_dec_v4_large < 32
    assert hg_pre_v6e == 8
    assert hg_pre_oom is None
    assert (
        hg_pre_siso_tight is not None
        and hg_pre_mimo1_tight is not None
        and hg_pre_mimo1_tight < hg_pre_siso_tight
    )
    assert hg_pre_siso_2mb == 1
    assert hg_pre_mimo1_2mb is None

    # Standard 1.5B Mamba-3 shapes (SISO, MIMO R=4, rank-1 MIMO) retain optimal
    # head_block=8 on both TPU v6e (128 MiB) and TPU v4/v5e (16 MiB).
    for vmem_cap in (16 * 1024 * 1024, 128 * 1024 * 1024):
        for in_dt, rec_dt in (
            (jnp.bfloat16, jnp.float32),
            (jnp.bfloat16, jnp.bfloat16),
            (jnp.float32, jnp.float32),
        ):
            assert (
                _select_prefill_head_block(
                    64,
                    64,
                    128,
                    128,
                    1,
                    is_mimo=False,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                    vmem_capacity_bytes=vmem_cap,
                    num_sublanes=8,
                    num_lanes=128,
                )
                == 8
            )
            assert (
                _select_prefill_head_block(
                    64,
                    64,
                    128,
                    32,
                    4,
                    is_mimo=True,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                    vmem_capacity_bytes=vmem_cap,
                    num_sublanes=8,
                    num_lanes=128,
                )
                == 8
            )
            assert (
                _select_prefill_head_block(
                    64,
                    64,
                    128,
                    128,
                    1,
                    is_mimo=True,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                    vmem_capacity_bytes=vmem_cap,
                    num_sublanes=8,
                    num_lanes=128,
                )
                == 8
            )

    # Regression checks for TPU v6e (128 MiB) VMEM OOM boundary shapes:
    # 1. H=8, P=512, N=2048, Q=128 (bf16/bf16) must shrink below hg=8 (not OOM).
    hg_h8_large = _select_prefill_head_block(
        8,
        512,
        2048,
        128,
        1,
        is_mimo=False,
        input_dtype=jnp.bfloat16,
        rec_dtype=jnp.bfloat16,
        vmem_capacity_bytes=128 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    assert hg_h8_large is not None and hg_h8_large <= 4

    # 2. Extreme single-head state-, intra-chunk-, and stream-bound shapes must
    #    be rejected cleanly instead of triggering Mosaic/XLA VMEM OOMs.
    with jax.sharding.use_abstract_mesh(mesh_v6e):
        for in_dt, rec_dt in (
            (jnp.bfloat16, jnp.bfloat16),
            (jnp.bfloat16, jnp.float32),
            (jnp.float32, jnp.float32),
        ):
            for is_mimo_case in (False, True):
                assert not is_supported_by_ssd3_prefill_pallas(
                    num_heads=1,
                    head_dim=2048,
                    d_state=4096,
                    chunk_size=128,
                    mimo_rank=1,
                    is_mimo=is_mimo_case,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                )
                assert not is_supported_by_ssd3_fused_pallas(
                    num_heads=1,
                    head_dim=2048,
                    d_state=4096,
                    chunk_size=128,
                    mimo_rank=1,
                    is_mimo=is_mimo_case,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                )
                assert not is_supported_by_ssd3_prefill_pallas(
                    num_heads=1,
                    head_dim=128,
                    d_state=1024,
                    chunk_size=2048,
                    mimo_rank=1,
                    is_mimo=is_mimo_case,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                )
                assert not is_supported_by_ssd3_fused_pallas(
                    num_heads=1,
                    head_dim=128,
                    d_state=1024,
                    chunk_size=2048,
                    mimo_rank=1,
                    is_mimo=is_mimo_case,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                )
                assert not is_supported_by_ssd3_prefill_pallas(
                    num_heads=1,
                    head_dim=128,
                    d_state=4096,
                    chunk_size=1024,
                    mimo_rank=1,
                    is_mimo=is_mimo_case,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                )
        assert not is_supported_by_ssd3_prefill_pallas(
            num_heads=1,
            head_dim=1536,
            d_state=4096,
            chunk_size=128,
            mimo_rank=1,
            is_mimo=False,
            input_dtype=jnp.bfloat16,
            rec_dtype=jnp.bfloat16,
        )
        assert not is_supported_by_ssd3_prefill_pallas(
            num_heads=1,
            head_dim=128,
            d_state=1024,
            chunk_size=512,
            mimo_rank=4,
            is_mimo=True,
            input_dtype=jnp.bfloat16,
            rec_dtype=jnp.bfloat16,
        )

    with jax.sharding.use_abstract_mesh(mesh_v4):
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=128, mimo_rank=1
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64,
            head_dim=64,
            d_state=128,
            chunk_size=32,
            mimo_rank=4,
            is_mimo=True,
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64,
            head_dim=64,
            d_state=128,
            chunk_size=128,
            mimo_rank=1,
            is_mimo=True,
        )


@pytest.mark.parametrize("device_kind", ["TPU v4", "TPU v6 lite"])
@pytest.mark.parametrize(
    (
        "num_heads",
        "is_mimo",
        "mimo_rank",
        "head_dim",
        "d_state",
        "chunk_size",
        "rec_dtype",
    ),
    [
        (64, False, 1, 64, 128, 128, jnp.float32),
        (64, True, 1, 64, 128, 128, jnp.float32),
        (64, True, 4, 64, 128, 32, jnp.float32),
        (12, False, 1, 32, 128, 64, jnp.bfloat16),
        (8, True, 1, 16, 128, 32, jnp.bfloat16),
        (8, True, 12, 16, 128, 16, jnp.float32),
        (80, False, 1, 64, 128, 128, jnp.float32),
    ],
)
def test_ssd3_fused_kernels_mosaic_lowering(
    device_kind: str,
    num_heads: int,
    is_mimo: bool,
    mimo_rank: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    rec_dtype,
) -> None:
    """Verify both fused SSD-3 kernels lower cleanly to Mosaic TPU MLIR."""
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), abstract_device=_FakeTpuDevice(device_kind)
    )
    k_cap, num_slots = 8, 16
    in_dtype = jnp.bfloat16
    block_len = chunk_size * mimo_rank
    max_chunks, t_pad = 4, 2 * chunk_size + 16

    with jax.sharding.use_abstract_mesh(mesh):
        exp_dec = export.export(
            jax.jit(lambda *a: ssd3_decode_inplace_pallas(*a, interpret=False)),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((num_slots, num_heads, head_dim, d_state), rec_dtype),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, head_dim), in_dtype),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, d_state), in_dtype),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, d_state), in_dtype),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, d_state), jnp.float32),
            jax.ShapeDtypeStruct((k_cap, num_heads), jnp.float32),
            jax.ShapeDtypeStruct((k_cap, num_heads), jnp.float32),
            jax.ShapeDtypeStruct((k_cap, num_heads), jnp.float32),
            jax.ShapeDtypeStruct((k_cap,), jnp.int32),
            jax.ShapeDtypeStruct((k_cap,), jnp.bool_),
            jax.ShapeDtypeStruct((k_cap,), jnp.bool_),
            jax.ShapeDtypeStruct((k_cap,), jnp.bool_),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        assert "ssd3_decode_inplace_pallas" in exp_dec.mlir_module()

        packed = PackedSSD3Prefill(
            v_packed=jax.ShapeDtypeStruct((num_heads, t_pad, head_dim), in_dtype),
            B_packed=jax.ShapeDtypeStruct(
                (num_heads, t_pad * mimo_rank, d_state), in_dtype
            ),
            C_packed=jax.ShapeDtypeStruct(
                (num_heads, t_pad * mimo_rank, d_state), in_dtype
            ),
            adt_c=jax.ShapeDtypeStruct((max_chunks, num_heads, block_len), jnp.float32),
            w_c=jax.ShapeDtypeStruct((max_chunks, num_heads, block_len), jnp.float32),
            gamma_c=jax.ShapeDtypeStruct(
                (max_chunks, num_heads, block_len), jnp.float32
            ),
            z_packed=(
                jax.ShapeDtypeStruct((num_heads, t_pad, head_dim), in_dtype)
                if is_mimo
                else None
            ),
            chunk_tok_start=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            chunk_is_start=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            chunk_has_init=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            chunk_init_idx=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            chunk_out_slot=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            num_active_chunks=jax.ShapeDtypeStruct((), jnp.int32),
            active_prefill_seq=jax.ShapeDtypeStruct((2,), jnp.bool_),
            valid_prefill_tok=jax.ShapeDtypeStruct((chunk_size,), jnp.bool_),
            tok_c=jax.ShapeDtypeStruct((chunk_size,), jnp.int32),
            tok_l=jax.ShapeDtypeStruct((chunk_size,), jnp.int32),
        )
        exp_pre = export.export(
            jax.jit(
                lambda p, D, mx, mo, mz, ih, rec: ssd3_fused_ragged_prefill_pallas(
                    p,
                    D,
                    mx,
                    mo,
                    mz,
                    ih,
                    rec,
                    chunk_size=chunk_size,
                    mimo_rank=mimo_rank,
                    is_mimo=is_mimo,
                    interpret=False,
                )
            ),
            platforms=("tpu",),
        )(
            packed,
            jax.ShapeDtypeStruct((num_heads,), jnp.float32),
            (
                jax.ShapeDtypeStruct((num_heads, mimo_rank, head_dim), jnp.float32)
                if is_mimo
                else None
            ),
            (
                jax.ShapeDtypeStruct((num_heads, mimo_rank, head_dim), jnp.float32)
                if is_mimo
                else None
            ),
            (
                jax.ShapeDtypeStruct((num_heads, mimo_rank, head_dim), jnp.float32)
                if is_mimo
                else None
            ),
            jax.ShapeDtypeStruct((2, num_heads, head_dim, d_state), jnp.float32),
            jax.ShapeDtypeStruct((num_slots, num_heads, head_dim, d_state), rec_dtype),
        )
        assert "ssd3_fused_ragged_prefill_pallas" in exp_pre.mlir_module()


def test_ssd3_prefill_dma_bounds_lowering_and_oob_safety() -> None:
    """Verify DMA upper-bound checks lower to MLIR and guard OOB indices safely."""
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), abstract_device=_FakeTpuDevice("TPU v6 lite")
    )
    H, P, N, Q, R = 8, 16, 128, 16, 1
    num_slots, max_init = 13, 7
    max_chunks, t_pad = 4, 2 * Q + 16
    with jax.sharding.use_abstract_mesh(mesh):
        packed_struct = PackedSSD3Prefill(
            v_packed=jax.ShapeDtypeStruct((H, t_pad, P), jnp.bfloat16),
            B_packed=jax.ShapeDtypeStruct((H, t_pad * R, N), jnp.bfloat16),
            C_packed=jax.ShapeDtypeStruct((H, t_pad * R, N), jnp.bfloat16),
            adt_c=jax.ShapeDtypeStruct((max_chunks, H, Q), jnp.float32),
            w_c=jax.ShapeDtypeStruct((max_chunks, H, Q), jnp.float32),
            gamma_c=jax.ShapeDtypeStruct((max_chunks, H, Q), jnp.float32),
            z_packed=None,
            chunk_tok_start=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            chunk_is_start=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            chunk_has_init=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            chunk_init_idx=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            chunk_out_slot=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
            num_active_chunks=jax.ShapeDtypeStruct((), jnp.int32),
            active_prefill_seq=jax.ShapeDtypeStruct((2,), jnp.bool_),
            valid_prefill_tok=jax.ShapeDtypeStruct((Q,), jnp.bool_),
            tok_c=jax.ShapeDtypeStruct((Q,), jnp.int32),
            tok_l=jax.ShapeDtypeStruct((Q,), jnp.int32),
            chunk_valid_len=jax.ShapeDtypeStruct((max_chunks,), jnp.int32),
        )
        exp = export.export(
            jax.jit(
                lambda p, d, ih, r: ssd3_fused_ragged_prefill_pallas(
                    p, d, None, None, None, ih, r, chunk_size=Q, mimo_rank=R
                )
            ),
            platforms=("tpu",),
        )(
            packed_struct,
            jax.ShapeDtypeStruct((H,), jnp.float32),
            jax.ShapeDtypeStruct((max_init, H, P, N), jnp.float32),
            jax.ShapeDtypeStruct((num_slots, H, P, N), jnp.float32),
        )
    mlir = exp.mlir_module()
    assert "ssd3_fused_ragged_prefill_pallas" in mlir
    # Both `num_slots` (13) and `max_init` (7) must be materialized as compare
    # constants in the lowered StableHLO before the Pallas custom call.
    assert "dense<13>" in mlir
    assert "dense<7>" in mlir

    # Runtime interpret check: OOB out_slot, OOB init_idx, and chunk_is_start[0]=0.
    packed, D, mx, mo, mz, init_h, rec, _ = _make_prefill_inputs(
        num_heads=4,
        mimo_rank=1,
        head_dim=8,
        d_state=8,
        chunk_size=4,
        in_dtype=jnp.float32,
        rec_dtype=jnp.float32,
    )
    packed_oob = packed._replace(
        chunk_is_start=jnp.array([0, 1, 1, 0], dtype=jnp.int32),
        chunk_has_init=jnp.array([1, 1, 1, 0], dtype=jnp.int32),
        chunk_init_idx=jnp.array([0, 99, -2, 0], dtype=jnp.int32),
        chunk_out_slot=jnp.array(
            [rec.shape[0], -1, rec.shape[0] + 5, 0], dtype=jnp.int32
        ),
    )
    y_got, rec_got = ssd3_fused_ragged_prefill_pallas(
        packed_oob,
        D,
        mx,
        mo,
        mz,
        init_h,
        rec,
        chunk_size=4,
        mimo_rank=1,
        interpret=True,
    )
    y_ref, rec_ref = _prefill_numpy_reference(
        packed_oob, D, mx, mo, mz, init_h, rec, chunk_size=4, mimo_rank=1
    )
    np.testing.assert_allclose(np.asarray(y_got[:3]), y_ref[:3], rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.asarray(rec_got), np.asarray(rec))
    np.testing.assert_array_equal(np.asarray(rec_got), rec_ref)


@pytest.mark.parametrize(("is_mimo", "mimo_rank"), [(False, 1), (True, 1), (True, 4)])
def test_ssd3_prefill_masks_poisoned_tail_rows_interpret(
    is_mimo: bool, mimo_rank: int
) -> None:
    """Invalid tail slots with Inf/NaN/overflow must not poison valid prefix rows."""
    chunk_size = 8
    valid_len = 2
    packed, D, mx, mo, mz, init_h, rec, _ = _make_prefill_inputs(
        num_heads=4,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        head_dim=8,
        d_state=8,
        chunk_size=chunk_size,
        in_dtype=jnp.float32,
        rec_dtype=jnp.float32,
    )
    if is_mimo:
        assert mx is not None
        mx = jnp.full_like(mx, 10.0)
    bl = chunk_size * mimo_rank
    valid_bl = valid_len * mimo_rank
    adt_c = packed.adt_c.at[0, :, valid_bl:].set(0.0)
    w_c = packed.w_c.at[0, :, valid_bl:].set(0.0)
    gam_c = packed.gamma_c.at[0, :, valid_bl:].set(0.0)
    packed_clean = packed._replace(
        adt_c=adt_c,
        w_c=w_c,
        gamma_c=gam_c,
        chunk_tok_start=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        chunk_is_start=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        chunk_has_init=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        chunk_out_slot=jnp.array([2, -1, -1, -1], dtype=jnp.int32),
        num_active_chunks=jnp.int32(1),
        chunk_valid_len=jnp.array([valid_len, 0, 0, 0], dtype=jnp.int32),
    )
    y_clean, rec_clean = ssd3_fused_ragged_prefill_pallas(
        packed_clean,
        D,
        mx,
        mo,
        mz,
        init_h,
        rec,
        chunk_size=chunk_size,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        interpret=True,
    )
    for bad_val in (2.0e38, jnp.inf, jnp.nan):
        v_bad = packed_clean.v_packed.at[:, valid_len:chunk_size, :].set(bad_val)
        b_bad = packed_clean.B_packed.at[:, valid_bl:bl, :].set(bad_val)
        c_bad = packed_clean.C_packed.at[:, valid_bl:bl, :].set(bad_val)
        z_bad = (
            packed_clean.z_packed.at[:, valid_len:chunk_size, :].set(bad_val)
            if packed_clean.z_packed is not None
            else None
        )
        packed_bad = packed_clean._replace(
            v_packed=v_bad, B_packed=b_bad, C_packed=c_bad, z_packed=z_bad
        )
        y_got, rec_got = ssd3_fused_ragged_prefill_pallas(
            packed_bad,
            D,
            mx,
            mo,
            mz,
            init_h,
            rec,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            is_mimo=is_mimo,
            interpret=True,
        )
        assert bool(jnp.isfinite(y_got[0, :, :valid_len, :]).all())
        assert bool(jnp.isfinite(rec_got[2]).all())
        np.testing.assert_allclose(
            np.asarray(y_got[0, :, :valid_len, :]),
            np.asarray(y_clean[0, :, :valid_len, :]),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            np.asarray(rec_got[2]), np.asarray(rec_clean[2]), rtol=1e-6, atol=1e-6
        )

    # Must-fail control: unmasking a NaN tail must propagate NaNs into valid rows.
    packed_unmasked = packed_clean._replace(
        v_packed=packed_clean.v_packed.at[:, valid_len:chunk_size, :].set(jnp.nan),
        chunk_valid_len=jnp.array([chunk_size, 0, 0, 0], dtype=jnp.int32),
    )
    y_unmasked, rec_unmasked = ssd3_fused_ragged_prefill_pallas(
        packed_unmasked,
        D,
        mx,
        mo,
        mz,
        init_h,
        rec,
        chunk_size=chunk_size,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        interpret=True,
    )
    assert bool(jnp.isnan(rec_unmasked[2]).any()) or bool(
        jnp.isnan(y_unmasked[0, :, :valid_len, :]).any()
    )


@pytest.mark.parametrize("in_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("rec_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("mimo_rank", [1, 4])
def test_ssd3_decode_inplace_correctness_interpret(
    in_dtype, rec_dtype, mimo_rank: int
) -> None:
    inputs = _make_decode_inputs(
        num_slots=10,
        k_cap=6,
        num_heads=4,
        mimo_rank=mimo_rank,
        head_dim=8,
        d_state=8,
        in_dtype=in_dtype,
        rec_dtype=rec_dtype,
    )
    rec_got, y_got = ssd3_decode_inplace_pallas(*inputs, interpret=True)
    rec_ref, y_ref = _decode_numpy_reference(*inputs)
    assert rec_got.dtype == rec_dtype
    assert y_got.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(y_got), y_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(rec_got.astype(jnp.float32)), rec_ref, rtol=1e-4, atol=1e-4
    )
    # Inactive rows (indices >= num_active=4) and prefill row (index 1) must be 0.
    np.testing.assert_array_equal(np.asarray(y_got[1]), 0.0)
    np.testing.assert_array_equal(np.asarray(y_got[4:]), 0.0)


@pytest.mark.parametrize("in_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("rec_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize(("is_mimo", "mimo_rank"), [(False, 1), (True, 1), (True, 4)])
def test_ssd3_fused_ragged_prefill_correctness_interpret(
    in_dtype, rec_dtype, is_mimo: bool, mimo_rank: int
) -> None:
    chunk_size = 4
    packed, D, mx, mo, mz, init_h, rec, n_act = _make_prefill_inputs(
        num_heads=4,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        head_dim=8,
        d_state=8,
        chunk_size=chunk_size,
        in_dtype=in_dtype,
        rec_dtype=rec_dtype,
    )
    y_got, rec_got = ssd3_fused_ragged_prefill_pallas(
        packed,
        D,
        mx,
        mo,
        mz,
        init_h,
        rec,
        chunk_size=chunk_size,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        interpret=True,
    )
    y_ref, rec_ref = _prefill_numpy_reference(
        packed,
        D,
        mx,
        mo,
        mz,
        init_h,
        rec,
        chunk_size=chunk_size,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
    )
    assert y_got.dtype == in_dtype
    assert rec_got.dtype == rec_dtype
    tol = 2e-2 if in_dtype == jnp.bfloat16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(y_got[:n_act].astype(jnp.float32)), y_ref[:n_act], rtol=tol, atol=tol
    )
    rec_tol = 2e-2 if rec_dtype == jnp.bfloat16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(rec_got.astype(jnp.float32)), rec_ref, rtol=rec_tol, atol=rec_tol
    )
    # Slot 0 belongs only to inactive chunk 3 and must remain untouched.
    np.testing.assert_array_equal(
        np.asarray(rec_got[0].astype(jnp.float32)),
        np.asarray(rec[0].astype(jnp.float32)),
    )
    # Omitting `is_mimo` must also infer MIMO rank-1 from non-None MIMO args.
    if is_mimo and mimo_rank == 1 and in_dtype == jnp.float32:
        y_inf, rec_inf = ssd3_fused_ragged_prefill_pallas(
            packed,
            D,
            mx,
            mo,
            mz,
            init_h,
            rec,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            interpret=True,
        )
        np.testing.assert_allclose(
            np.asarray(y_inf[:n_act]), np.asarray(y_got[:n_act]), rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(rec_inf), np.asarray(rec_got), rtol=1e-6, atol=1e-6
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("in_dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize(
    ("num_heads", "mimo_rank", "head_dim", "d_state", "rec_dtype"),
    [
        (4, 1, 16, 128, jnp.float32),
        (12, 4, 32, 128, jnp.float32),
        (8, 12, 16, 128, jnp.float32),
        (8, 4, 16, 128, jnp.bfloat16),
        (64, 1, 64, 128, jnp.float32),
        (64, 4, 64, 128, jnp.float32),
    ],
)
def test_ssd3_decode_inplace_pallas_tpu(
    in_dtype,
    num_heads: int,
    mimo_rank: int,
    head_dim: int,
    d_state: int,
    rec_dtype,
) -> None:
    inputs = _make_decode_inputs(
        num_slots=10,
        k_cap=6,
        num_heads=num_heads,
        mimo_rank=mimo_rank,
        head_dim=head_dim,
        d_state=d_state,
        in_dtype=in_dtype,
        rec_dtype=rec_dtype,
    )
    rec_got, y_got = jax.jit(ssd3_decode_inplace_pallas)(*inputs)
    rec_ref, y_ref = jax.jit(_ssd3_decode_inplace_reference)(*inputs)
    assert rec_got.dtype == rec_dtype
    assert y_got.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(y_got), np.asarray(y_ref), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(rec_got.astype(jnp.float32)),
        np.asarray(rec_ref.astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_array_equal(np.asarray(y_got[1]), 0.0)
    np.testing.assert_array_equal(np.asarray(y_got[4:]), 0.0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("in_dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize(
    (
        "num_heads",
        "is_mimo",
        "mimo_rank",
        "head_dim",
        "d_state",
        "chunk_size",
        "rec_dtype",
    ),
    [
        (4, False, 1, 16, 128, 32, jnp.float32),
        (8, True, 1, 16, 128, 32, jnp.float32),
        (12, True, 4, 32, 128, 16, jnp.float32),
        (8, True, 4, 16, 128, 16, jnp.bfloat16),
        (64, False, 1, 64, 128, 128, jnp.float32),
        (64, True, 4, 64, 128, 32, jnp.float32),
    ],
)
def test_ssd3_fused_ragged_prefill_pallas_tpu(
    in_dtype,
    num_heads: int,
    is_mimo: bool,
    mimo_rank: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    rec_dtype,
) -> None:
    packed, D, mx, mo, mz, init_h, rec, n_act = _make_prefill_inputs(
        num_heads=num_heads,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        head_dim=head_dim,
        d_state=d_state,
        chunk_size=chunk_size,
        in_dtype=in_dtype,
        rec_dtype=rec_dtype,
    )
    y_got, rec_got = jax.jit(
        lambda p, d, x, o, z, ih, r: ssd3_fused_ragged_prefill_pallas(
            p,
            d,
            x,
            o,
            z,
            ih,
            r,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            is_mimo=is_mimo,
        )
    )(packed, D, mx, mo, mz, init_h, rec)
    y_ref, rec_ref = jax.jit(
        lambda p, d, x, o, z, ih, r: _ssd3_fused_ragged_prefill_reference(
            p,
            d,
            x,
            o,
            z,
            ih,
            r,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            is_mimo=is_mimo,
        )
    )(packed, D, mx, mo, mz, init_h, rec)
    assert y_got.dtype == in_dtype
    assert rec_got.dtype == rec_dtype
    y_tol = 2e-2 if in_dtype == jnp.bfloat16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(y_got[:n_act].astype(jnp.float32)),
        np.asarray(y_ref[:n_act].astype(jnp.float32)),
        rtol=y_tol,
        atol=y_tol,
    )
    rec_tol = 2e-2 if rec_dtype == jnp.bfloat16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(rec_got.astype(jnp.float32)),
        np.asarray(rec_ref.astype(jnp.float32)),
        rtol=rec_tol,
        atol=rec_tol,
    )
    np.testing.assert_array_equal(
        np.asarray(rec_got[0].astype(jnp.float32)),
        np.asarray(rec[0].astype(jnp.float32)),
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(("is_mimo", "mimo_rank"), [(False, 1), (True, 1), (True, 4)])
def test_ssd3_prefill_safety_and_chunk0_reset_tpu(
    is_mimo: bool, mimo_rank: int
) -> None:
    """Verify chunk-0 reset, tail masking, OOB DMA guards, and f16 fallback on TPU."""
    chunk_size = 16
    valid_len = 2
    # Use H=16 (num_hg=2 with hg=8) to expose cross-head-group VMEM scratch reuse.
    packed, D, mx, mo, mz, init_h, rec, _ = _make_prefill_inputs(
        num_heads=16,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        head_dim=16,
        d_state=128,
        chunk_size=chunk_size,
        in_dtype=jnp.float32,
        rec_dtype=jnp.float32,
        seed=303 + mimo_rank + int(is_mimo),
    )
    if is_mimo:
        assert mx is not None
        mx = jnp.full_like(mx, 10.0)

    # 1. chunk_is_start[0] == 0 must zero VMEM s_ref (not read stale scratch).
    packed_nostart = packed._replace(
        chunk_is_start=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        chunk_has_init=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        chunk_out_slot=jnp.array([-1, 2, -1, -1], dtype=jnp.int32),
        num_active_chunks=jnp.int32(2),
        chunk_valid_len=jnp.array([chunk_size, chunk_size, 0, 0], dtype=jnp.int32),
    )
    y_ns, rec_ns = jax.jit(
        lambda p, d, x, o, z, ih, r: ssd3_fused_ragged_prefill_pallas(
            p,
            d,
            x,
            o,
            z,
            ih,
            r,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            is_mimo=is_mimo,
        )
    )(packed_nostart, D, mx, mo, mz, init_h, rec)
    y_ns_ref, rec_ns_ref = jax.jit(
        lambda p, d, x, o, z, ih, r: _ssd3_fused_ragged_prefill_reference(
            p,
            d,
            x,
            o,
            z,
            ih,
            r,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            is_mimo=is_mimo,
        )
    )(packed_nostart, D, mx, mo, mz, init_h, rec)
    np.testing.assert_allclose(
        np.asarray(y_ns[:2]), np.asarray(y_ns_ref[:2]), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(rec_ns), np.asarray(rec_ns_ref), rtol=1e-4, atol=1e-4
    )

    # 2. Poisoned tail (2e38 finite overflow, Inf, NaN) beyond chunk_valid_len.
    bl = chunk_size * mimo_rank
    valid_bl = valid_len * mimo_rank
    packed_clean = packed._replace(
        adt_c=packed.adt_c.at[0, :, valid_bl:].set(0.0),
        w_c=packed.w_c.at[0, :, valid_bl:].set(0.0),
        gamma_c=packed.gamma_c.at[0, :, valid_bl:].set(0.0),
        chunk_tok_start=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        chunk_is_start=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        chunk_has_init=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        chunk_out_slot=jnp.array([3, -1, -1, -1], dtype=jnp.int32),
        num_active_chunks=jnp.int32(1),
        chunk_valid_len=jnp.array([valid_len, 0, 0, 0], dtype=jnp.int32),
    )
    y_clean, rec_clean = jax.jit(
        lambda p, d, x, o, z, ih, r: ssd3_fused_ragged_prefill_pallas(
            p,
            d,
            x,
            o,
            z,
            ih,
            r,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            is_mimo=is_mimo,
        )
    )(packed_clean, D, mx, mo, mz, init_h, rec)
    for bad_val in (2.0e38, jnp.inf, jnp.nan):
        packed_bad = packed_clean._replace(
            v_packed=packed_clean.v_packed.at[:, valid_len:chunk_size, :].set(bad_val),
            B_packed=packed_clean.B_packed.at[:, valid_bl:bl, :].set(bad_val),
            C_packed=packed_clean.C_packed.at[:, valid_bl:bl, :].set(bad_val),
            z_packed=(
                packed_clean.z_packed.at[:, valid_len:chunk_size, :].set(bad_val)
                if packed_clean.z_packed is not None
                else None
            ),
        )
        y_bad, rec_bad = jax.jit(
            lambda p, d, x, o, z, ih, r: ssd3_fused_ragged_prefill_pallas(
                p,
                d,
                x,
                o,
                z,
                ih,
                r,
                chunk_size=chunk_size,
                mimo_rank=mimo_rank,
                is_mimo=is_mimo,
            )
        )(packed_bad, D, mx, mo, mz, init_h, rec)
        assert bool(jnp.isfinite(y_bad[0, :, :valid_len, :]).all())
        assert bool(jnp.isfinite(rec_bad[3]).all())
        np.testing.assert_allclose(
            np.asarray(y_bad[0, :, :valid_len, :]),
            np.asarray(y_clean[0, :, :valid_len, :]),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(rec_bad[3]), np.asarray(rec_clean[3]), rtol=1e-5, atol=1e-5
        )

    # 3. OOB out_slot and init_idx must leave cache untouched without faulting.
    packed_oob = packed._replace(
        chunk_is_start=jnp.array([1, 1, 1, 0], dtype=jnp.int32),
        chunk_has_init=jnp.array([1, 1, 0, 0], dtype=jnp.int32),
        chunk_init_idx=jnp.array([init_h.shape[0] + 3, -5, 0, 0], dtype=jnp.int32),
        chunk_out_slot=jnp.array(
            [rec.shape[0], -1, rec.shape[0] + 7, 0], dtype=jnp.int32
        ),
        num_active_chunks=jnp.int32(3),
    )
    _, rec_oob = jax.jit(
        lambda p, d, x, o, z, ih, r: ssd3_fused_ragged_prefill_pallas(
            p,
            d,
            x,
            o,
            z,
            ih,
            r,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            is_mimo=is_mimo,
        )
    )(packed_oob, D, mx, mo, mz, init_h, rec)
    np.testing.assert_array_equal(np.asarray(rec_oob), np.asarray(rec))

    # 4. Unsupported float16 dtype falls back cleanly to JAX reference on TPU.
    packed_f16 = packed_clean._replace(
        v_packed=packed_clean.v_packed.astype(jnp.float16),
        B_packed=packed_clean.B_packed.astype(jnp.float16),
        C_packed=packed_clean.C_packed.astype(jnp.float16),
        z_packed=(
            packed_clean.z_packed.astype(jnp.float16)
            if packed_clean.z_packed is not None
            else None
        ),
    )
    y_f16, rec_f16 = jax.jit(
        lambda p, d, x, o, z, ih, r: ssd3_fused_ragged_prefill_pallas(
            p,
            d,
            x,
            o,
            z,
            ih,
            r,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            is_mimo=is_mimo,
        )
    )(packed_f16, D, mx, mo, mz, init_h, rec.astype(jnp.float16))
    assert y_f16.dtype == jnp.float16
    assert rec_f16.dtype == jnp.float16
    assert bool(jnp.isfinite(y_f16[0, :, :valid_len, :]).all())


@pytest.mark.tpu_test
def test_ssd3_prefill_vmem_boundary_and_oom_fallback_tpu() -> None:
    """Verify VMEM head-block shrinking and OOM fallback on live TPU hardware."""
    from jax.experimental.pallas import tpu as pltpu

    tpu_info = pltpu.get_tpu_info()
    vmem_cap = int(tpu_info.vmem_capacity_bytes)
    sublanes = int(tpu_info.num_sublanes)
    lanes = int(tpu_info.num_lanes)

    # 1. Production 1.5B shapes keep head_block=8 on TPU.
    for is_mimo, chunk_size, rank in ((False, 128, 1), (True, 32, 4), (True, 128, 1)):
        assert (
            _select_prefill_head_block(
                64,
                64,
                128,
                chunk_size,
                rank,
                is_mimo=is_mimo,
                input_dtype=jnp.bfloat16,
                rec_dtype=jnp.float32,
                vmem_capacity_bytes=vmem_cap,
                num_sublanes=sublanes,
                num_lanes=lanes,
            )
            == 8
        )

    # 2. Large multi-head shape (H=8, P=512, N=2048, Q=128, bf16/bf16) shrinks
    #    head_block (<=4 on 128 MiB v6e) and compiles + matches reference cleanly.
    packed_h8, D_h8, mx_h8, mo_h8, mz_h8, init_h8, rec_h8, n_act_h8 = (
        _make_prefill_inputs(
            num_heads=8,
            mimo_rank=1,
            is_mimo=False,
            head_dim=512,
            d_state=2048,
            chunk_size=128,
            in_dtype=jnp.bfloat16,
            rec_dtype=jnp.bfloat16,
            seed=411,
        )
    )
    y_h8, rec_h8_got = jax.jit(
        lambda p, d, x, o, z, ih, r: ssd3_fused_ragged_prefill_pallas(
            p, d, x, o, z, ih, r, chunk_size=128, mimo_rank=1, is_mimo=False
        )
    )(packed_h8, D_h8, mx_h8, mo_h8, mz_h8, init_h8, rec_h8)
    y_h8_ref, rec_h8_ref = jax.jit(
        lambda p, d, x, o, z, ih, r: _ssd3_fused_ragged_prefill_reference(
            p, d, x, o, z, ih, r, chunk_size=128, mimo_rank=1, is_mimo=False
        )
    )(packed_h8, D_h8, mx_h8, mo_h8, mz_h8, init_h8, rec_h8)
    np.testing.assert_allclose(
        np.asarray(y_h8[:n_act_h8].astype(jnp.float32)),
        np.asarray(y_h8_ref[:n_act_h8].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(rec_h8_got.astype(jnp.float32)),
        np.asarray(rec_h8_ref.astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )

    # 3. Single-head shapes that exceed 128 MiB VMEM return False and fall back
    #    cleanly to the pure-JAX reference without VMEM OOM.
    if vmem_cap <= 128 * 1024 * 1024:
        for P, N, Q, in_dt, rec_dt in (
            (2048, 4096, 128, jnp.bfloat16, jnp.bfloat16),
            (2048, 4096, 128, jnp.bfloat16, jnp.float32),
            (128, 1024, 2048, jnp.bfloat16, jnp.bfloat16),
        ):
            assert not is_supported_by_ssd3_prefill_pallas(
                num_heads=1,
                head_dim=P,
                d_state=N,
                chunk_size=Q,
                mimo_rank=1,
                is_mimo=False,
                input_dtype=in_dt,
                rec_dtype=rec_dt,
            )
            packed_ex, D_ex, mx_ex, mo_ex, mz_ex, ih_ex, r_ex, _ = _make_prefill_inputs(
                num_heads=1,
                mimo_rank=1,
                is_mimo=False,
                head_dim=P,
                d_state=N,
                chunk_size=Q,
                in_dtype=in_dt,
                rec_dtype=rec_dt,
                seed=412,
            )
            y_ex, rec_ex = jax.jit(
                lambda p, d, x, o, z, ih, r, _q=Q: ssd3_fused_ragged_prefill_pallas(
                    p, d, x, o, z, ih, r, chunk_size=_q, mimo_rank=1, is_mimo=False
                )
            )(packed_ex, D_ex, mx_ex, mo_ex, mz_ex, ih_ex, r_ex)
            assert y_ex.dtype == in_dt
            assert rec_ex.dtype == rec_dt
            assert bool(jnp.isfinite(y_ex[0]).all())
            assert bool(jnp.isfinite(rec_ex).all())


@pytest.mark.parametrize(
    ("is_mimo", "mimo_rank", "chunk_size"), [(False, 1, 16), (True, 4, 8)]
)
@pytest.mark.parametrize("in_dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("num_active", [0, 1, 2, 3])
def test_ssd3_prefill_pallas_body_pingpong_edge_chunk_counts(
    monkeypatch: pytest.MonkeyPatch,
    is_mimo: bool,
    mimo_rank: int,
    chunk_size: int,
    in_dtype,
    num_active: int,
) -> None:
    """Exercise the real Pallas ping-pong DMA body across n_act={0,1,2,3}."""
    from vllm_torchtpu.kernels.ssd_scan import ssd3_fused_pallas as mod

    real_pallas_call = mod.pl.pallas_call
    captured_nbuf: list[int] = []

    def _interpret_pallas_call(*args, **kwargs):
        grid_spec = kwargs["grid_spec"]
        # scratch_shapes[1] is `v_buf` of shape `(nbuf, hg, chunk_size, P)`.
        captured_nbuf.append(int(grid_spec.scratch_shapes[1].shape[0]))
        kwargs["interpret"] = True
        return real_pallas_call(*args, **kwargs)

    monkeypatch.setattr(
        mod,
        "_get_tpu_vmem_geometry",
        lambda *, interpret: (64 * 1024 * 1024, 8, 128, 48 * 1024 * 1024),
    )
    monkeypatch.setattr(mod, "is_supported_by_ssd3_prefill_pallas", lambda **_: True)
    monkeypatch.setattr(mod.pl, "pallas_call", _interpret_pallas_call)

    H, P, N = 4, 8, 16
    packed, D, mx, mo, mz, init_h, rec, _ = _make_prefill_inputs(
        num_heads=H,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        head_dim=P,
        d_state=N,
        chunk_size=chunk_size,
        in_dtype=in_dtype,
        rec_dtype=jnp.float32,
        seed=505 + num_active + mimo_rank,
    )
    packed = packed._replace(num_active_chunks=jnp.int32(num_active))

    y_got, rec_got = ssd3_fused_ragged_prefill_pallas(
        packed,
        D,
        mx,
        mo,
        mz,
        init_h,
        rec,
        chunk_size=chunk_size,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
    )
    y_ref, rec_ref = _ssd3_fused_ragged_prefill_reference(
        packed,
        D,
        mx,
        mo,
        mz,
        init_h,
        rec,
        chunk_size=chunk_size,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
    )
    assert captured_nbuf == [2]
    assert y_got.dtype == in_dtype
    assert rec_got.dtype == jnp.float32
    if num_active > 0:
        np.testing.assert_allclose(
            np.asarray(y_got[:num_active].astype(jnp.float32)),
            np.asarray(y_ref[:num_active].astype(jnp.float32)),
            rtol=1e-5,
            atol=1e-5,
        )
    np.testing.assert_allclose(
        np.asarray(rec_got), np.asarray(rec_ref), rtol=1e-5, atol=1e-5
    )


def test_ssd3_prefill_pingpong_vmem_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify double-buffered DMA enables when VMEM fits and falls back when tight."""
    from vllm_torchtpu.kernels.ssd_scan import ssd3_fused_pallas as mod

    H, P, N, Q, R = 8, 64, 128, 32, 4
    est_single = mod._estimate_prefill_vmem_bytes(
        H, P, N, Q, R, is_mimo=True, input_dtype=jnp.bfloat16, rec_dtype=jnp.float32,
        num_sublanes=8, num_lanes=128, double_buffer=False,
    )
    est_double = mod._estimate_prefill_vmem_bytes(
        H, P, N, Q, R, is_mimo=True, input_dtype=jnp.bfloat16, rec_dtype=jnp.float32,
        num_sublanes=8, num_lanes=128, double_buffer=True,
    )
    assert est_double > est_single

    captured_nbuf: list[int] = []
    vmem_limit_box = [est_double]

    def _capture_pallas_call(kernel, *, grid_spec, out_shape, **_kwargs):
        del kernel
        captured_nbuf.append(int(grid_spec.scratch_shapes[1].shape[0]))
        return lambda *_args: [jnp.zeros(s.shape, dtype=s.dtype) for s in out_shape]

    monkeypatch.setattr(
        mod,
        "_get_tpu_vmem_geometry",
        lambda *, interpret: (64 * 1024 * 1024, 8, 128, vmem_limit_box[0]),
    )
    monkeypatch.setattr(mod, "is_supported_by_ssd3_prefill_pallas", lambda **_: True)
    monkeypatch.setattr(mod.pl, "pallas_call", _capture_pallas_call)

    packed, D, mx, mo, mz, init_h, rec, _ = _make_prefill_inputs(
        num_heads=H, mimo_rank=R, is_mimo=True, head_dim=P, d_state=N,
        chunk_size=Q, in_dtype=jnp.bfloat16, rec_dtype=jnp.float32, seed=606,
    )
    # Fits double-buffered -> nbuf = 2.
    ssd3_fused_ragged_prefill_pallas(
        packed, D, mx, mo, mz, init_h, rec, chunk_size=Q, mimo_rank=R, is_mimo=True
    )
    # Tight budget between single- and double-buffered -> falls back to nbuf = 1.
    vmem_limit_box[0] = est_single
    ssd3_fused_ragged_prefill_pallas(
        packed, D, mx, mo, mz, init_h, rec, chunk_size=Q, mimo_rank=R, is_mimo=True
    )
    assert captured_nbuf == [2, 1]
