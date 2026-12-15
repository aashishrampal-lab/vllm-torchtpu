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
"""Fused TPU Pallas kernels for Mamba-3 (SISO & MIMO) decode and ragged prefill.

Provides two specialized Mosaic TPU kernels that replace the unfused 4-stage
``Precision.HIGHEST`` hybrid SSD scan and serial ``fori_loop`` state gather/scatter:

1. ``ssd3_decode_inplace_pallas``:
   Cross-sequence double-buffered HBM-DMA Pallas kernel for 1-token decode
   sequences (both pure decode and decode rows inside mixed batches). Updates
   ``recurrent_state`` in-place via ``input_output_aliases`` without allocating
   intermediate ``(k_cap, H, P, N)`` HBM tensors, exploits RoPE orthogonality
   (``C_0 @ s_new``) to include the trapezoidal diagonal in a single readout,
   and skips inactive padding rows via a dynamic grid bound.

2. ``ssd3_fused_ragged_prefill_pallas`` (+ ``pack_ragged_ssd3_prefill``):
   Single-kernel fused trapezoidal SSD-3 prefill kernel operating on an
   8-sublane-aligned ragged token stream with a dynamic active-chunk grid
   ``(num_hg, max(1, num_active_chunks))``. Keeps the ``float32`` recurrent
   state resident in VMEM across chunks, fuses the trapezoidal diagonal and
   (for MIMO) ``D``-skip + ``silu(z * mimo_z) * mimo_o`` gating inside VMEM,
   uses native ``bfloat16`` MXU contractions on ``bfloat16`` activations (and
   ``Precision.HIGHEST`` on ``float32`` inputs), and writes final per-sequence
   states directly into ``recurrent_state`` in-place.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.layers.core.mamba_utils import (
    clip_query_start_loc,
    token_sequence_ids,
)
from vllm_torchtpu.math_utils import largest_divisor

# Native 128-lane TPU MXU block length for Mamba-3 fused prefill
# (`block_len = chunk_size * mimo_rank`: Q=128 for SISO, Q=32 for MIMO R=4).
TPU_SSD3_BLOCK_LEN = 128


def _can_use_decode_pallas(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    interpret: bool,
) -> bool:
    """Return True when shapes meet Mosaic TPU HBM DMA alignment rules."""
    return (
        (not interpret)
        and d_state % 128 == 0
        and head_dim % 8 == 0
        and num_heads >= 8
    )


def _can_use_prefill_pallas(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    mimo_rank: int,
    interpret: bool,
) -> bool:
    """Return True when prefill shapes meet Mosaic TPU VMEM/DMA alignment rules."""
    block_len = chunk_size * mimo_rank
    return (
        (not interpret)
        and d_state % 128 == 0
        and head_dim % 8 == 0
        and chunk_size % 8 == 0
        and block_len % 8 == 0
        and num_heads >= 8
    )


def ssd3_decode_inplace_pallas(
    recurrent_state: jax.Array,
    X_0: jax.Array,
    k_rot_0: jax.Array,
    q_rot_0: jax.Array,
    prev_x_0: jax.Array,
    prev_k_0: jax.Array,
    exp_adt_0: jax.Array,
    gamma_0: jax.Array,
    beta_0: jax.Array,
    compact_slots: jax.Array,
    compact_valid_slot: jax.Array,
    valid_init_compact: jax.Array,
    compact_is_decode: jax.Array,
    num_active: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Fused in-place double-buffered TPU Pallas kernel for 1-token Mamba-3 decode.

    Computes for every active decode row ``s`` (``s < num_active`` and
    ``compact_is_decode[s]``):
      - ``s_aug = (rec[slot] + beta_0 * outer(prev_x_0, prev_k_0)) if valid_init else 0``
      - ``s_new = s_aug * exp_adt_0 + gamma_0 * outer(X_0, k_rot_0)``
      - ``y_total = q_rot_0 @ s_new``  (includes trapezoidal diagonal via RoPE orthogonality)
      - ``rec[slot] = s_new`` (in-place when ``compact_valid_slot[s]`` is True)

    Args:
      recurrent_state: ``(num_slots, H, P, N)`` state cache (updated in-place).
      X_0: ``(k_cap, H, R, P)`` normalized 4D decode input (``R=1`` for SISO).
      k_rot_0: ``(k_cap, H, R, N)`` rotated unscaled key.
      q_rot_0: ``(k_cap, H, R, N)`` rotated query.
      prev_x_0: ``(k_cap, H, R, P)`` previous-token ``X`` from ``aux_state``.
      prev_k_0: ``(k_cap, H, R, N)`` previous-token ``k_rot`` from ``aux_state``.
      exp_adt_0: ``(k_cap, H)`` precomputed ``exp(A * dt)`` in ``float32``.
      gamma_0: ``(k_cap, H)`` trapezoidal ``dt * trap`` in ``float32``.
      beta_0: ``(k_cap, H)`` trapezoidal ``dt * (1 - trap)`` in ``float32``.
      compact_slots: ``(k_cap,)`` cache slot indices.
      compact_valid_slot: ``(k_cap,)`` boolean mask for writable slots.
      valid_init_compact: ``(k_cap,)`` boolean mask for slots carrying prior state.
      compact_is_decode: ``(k_cap,)`` boolean mask for 1-token decode rows.
      num_active: scalar ``int32`` count of non-empty sequences in compact order.
      interpret: Whether running in CPU interpret mode.

    Returns:
      ``(updated_recurrent_state, Y_1tok_with_diag)`` where ``Y_1tok_with_diag``
      has shape ``(k_cap, H, R, P)`` in ``float32``.
    """
    k_cap, H, R, P = X_0.shape
    N = k_rot_0.shape[-1]
    rec_dtype = recurrent_state.dtype

    if not _can_use_decode_pallas(
        num_heads=H, head_dim=P, d_state=N, interpret=interpret
    ):
        return _ssd3_decode_inplace_fallback(
            recurrent_state,
            X_0,
            k_rot_0,
            q_rot_0,
            prev_x_0,
            prev_k_0,
            exp_adt_0,
            gamma_0,
            beta_0,
            compact_slots,
            compact_valid_slot,
            valid_init_compact,
            compact_is_decode,
            num_active,
        )

    hg = largest_divisor(H, 32)
    num_hg = H // hg
    # Microbenchmarked on TPU v6e (H=64, P=64, N=128):
    # - SISO (R=1): pure fp32 VPU hits ~1,093 GB/s with 0.00e+00 error.
    # - MIMO (R>1): native bf16 MXU (padded to 8 sublanes) hits ~906 GB/s (2.4x faster than VPU).
    use_mxu = R > 1
    use_bf16 = X_0.dtype == jnp.bfloat16
    mat_dtype = jnp.bfloat16 if use_bf16 else jnp.float32
    dot_prec = jax.lax.Precision.DEFAULT if use_bf16 else jax.lax.Precision.HIGHEST
    R_pad = 8 if use_mxu else R

    def _pack_r(arr: jax.Array) -> jax.Array:
        if R_pad != R:
            arr = jnp.pad(arr, ((0, 0), (0, 0), (0, R_pad - R), (0, 0)))
        return jnp.swapaxes(
            arr.reshape(k_cap, num_hg, hg, R_pad, arr.shape[-1]), 0, 1
        ).reshape(num_hg, k_cap, hg * R_pad, arr.shape[-1])

    x_in = _pack_r(X_0)
    k_in = _pack_r(k_rot_0)
    q_in = _pack_r(q_rot_0)
    px_in = _pack_r(prev_x_0.astype(jnp.float32))
    pk_in = _pack_r(prev_k_0.astype(jnp.float32))

    scalars = jnp.zeros((k_cap, H, 8), dtype=jnp.float32)
    scalars = scalars.at[:, :, 0].set(exp_adt_0.astype(jnp.float32))
    scalars = scalars.at[:, :, 1].set(gamma_0.astype(jnp.float32))
    scalars = scalars.at[:, :, 2].set(beta_0.astype(jnp.float32))
    scalars_in = jnp.swapaxes(scalars.reshape(k_cap, num_hg, hg, 8), 0, 1)

    slots_i32 = compact_slots.astype(jnp.int32)
    valid_slot_i32 = compact_valid_slot.astype(jnp.int32)
    valid_init_i32 = valid_init_compact.astype(jnp.int32)
    is_dec_i32 = compact_is_decode.astype(jnp.int32)
    num_act_1d = jnp.reshape(
        jnp.clip(num_active.astype(jnp.int32), 0, k_cap), (1,)
    )

    def kernel(
        slots_ref,
        valid_slot_ref,
        valid_init_ref,
        is_dec_ref,
        num_act_ref,
        rec_hbm_ref,
        x_ref,
        k_ref,
        q_ref,
        px_ref,
        pk_ref,
        sc_ref,
        rec_out_hbm_ref,
        y_out_ref,
        s_read_buf,
        s_write_buf,
        read_sems,
        write_sems,
    ):
        del rec_hbm_ref  # aliased in-place with rec_out_hbm_ref
        g_i = pl.program_id(0)
        seq_i = pl.program_id(1)
        n_act = num_act_ref[0]
        h_off = g_i * hg

        cur = seq_i & 1
        nxt = (seq_i + 1) & 1

        # Prefetch seq 0 read on first iteration.
        @pl.when(seq_i == 0)
        def _prefetch_0():
            r0 = (0 < n_act) & (is_dec_ref[0] != 0) & (valid_init_ref[0] != 0)

            @pl.when(r0)
            def _s0():
                pltpu.make_async_copy(
                    rec_out_hbm_ref.at[slots_ref[0], pl.ds(h_off, hg)],
                    s_read_buf.at[0],
                    read_sems.at[0],
                ).start()

        # Prefetch seq_i + 1 read into alternate buffer.
        @pl.when((seq_i + 1) < n_act)
        def _prefetch_nxt():
            rn = (is_dec_ref[seq_i + 1] != 0) & (valid_init_ref[seq_i + 1] != 0)

            @pl.when(rn)
            def _sn():
                pltpu.make_async_copy(
                    rec_out_hbm_ref.at[slots_ref[seq_i + 1], pl.ds(h_off, hg)],
                    s_read_buf.at[nxt],
                    read_sems.at[nxt],
                ).start()

        # Always drain write from seq_i - 2 (even when seq_i is a non-decode
        # row in a mixed batch) so every start() has an exact 1-to-1 wait().
        @pl.when(seq_i >= 2)
        def _wait_w2():
            w2 = (is_dec_ref[seq_i - 2] != 0) & (valid_slot_ref[seq_i - 2] != 0)

            @pl.when(w2)
            def _ww2():
                pltpu.make_async_copy(
                    s_write_buf.at[cur],
                    rec_out_hbm_ref.at[slots_ref[seq_i - 2], pl.ds(h_off, hg)],
                    write_sems.at[cur],
                ).wait()

        do_compute = (seq_i < n_act) & (is_dec_ref[seq_i] != 0)
        do_read = do_compute & (valid_init_ref[seq_i] != 0)
        do_write = do_compute & (valid_slot_ref[seq_i] != 0)
        slot = slots_ref[seq_i]

        @pl.when(do_read)
        def _wait_cur():
            pltpu.make_async_copy(
                rec_out_hbm_ref.at[slot, pl.ds(h_off, hg)],
                s_read_buf.at[cur],
                read_sems.at[cur],
            ).wait()

        @pl.when(~do_compute)
        def _zero_y():
            y_out_ref[...] = jnp.zeros_like(y_out_ref[...])

        @pl.when(do_compute)
        def _compute():
            sc_g = sc_ref[...]
            exp_adt_g = sc_g[:, 0]
            gamma_g = sc_g[:, 1]
            beta_g = sc_g[:, 2]
            s_raw = s_read_buf[cur].astype(jnp.float32)

            if use_mxu:
                xr = x_ref[...].reshape(hg, R_pad, P)
                kr = k_ref[...].reshape(hg, R_pad, N)
                qr = q_ref[...].reshape(hg, R_pad, N)
                pxr = px_ref[...].reshape(hg, R_pad, P)
                pkr = pk_ref[...].reshape(hg, R_pad, N)

                trap = jax.lax.dot_general(
                    pxr.astype(mat_dtype),
                    pkr.astype(mat_dtype),
                    (((1,), (1,)), ((0,), (0,))),
                    precision=dot_prec,
                    preferred_element_type=jnp.float32,
                )
                s_aug = jnp.where(
                    do_read,
                    s_raw + trap * beta_g[:, None, None],
                    jnp.zeros((hg, P, N), dtype=jnp.float32),
                )
                kv = jax.lax.dot_general(
                    xr.astype(mat_dtype),
                    kr.astype(mat_dtype),
                    (((1,), (1,)), ((0,), (0,))),
                    precision=dot_prec,
                    preferred_element_type=jnp.float32,
                )
                s_new = s_aug * exp_adt_g[:, None, None] + kv * gamma_g[:, None, None]
                yg = jax.lax.dot_general(
                    qr.astype(mat_dtype),
                    s_new.astype(mat_dtype),
                    (((2,), (2,)), ((0,), (0,))),
                    precision=dot_prec,
                    preferred_element_type=jnp.float32,
                ).reshape(hg * R_pad, P)
            else:
                xg = x_ref[...].astype(jnp.float32)
                kg = k_ref[...].astype(jnp.float32)
                qg = q_ref[...].astype(jnp.float32)
                pxg = px_ref[...].astype(jnp.float32)
                pkg = pk_ref[...].astype(jnp.float32)

                trap = pxg[:, :, None] * pkg[:, None, :] * beta_g[:, None, None]
                s_aug = jnp.where(
                    do_read,
                    s_raw + trap,
                    jnp.zeros((hg, P, N), dtype=jnp.float32),
                )
                s_new = (
                    s_aug * exp_adt_g[:, None, None]
                    + xg[:, :, None] * kg[:, None, :] * gamma_g[:, None, None]
                )
                yg = jnp.sum(s_new * qg[:, None, :], axis=-1)

            y_out_ref[...] = yg
            s_write_buf[cur] = s_new.astype(rec_dtype)

            @pl.when(do_write)
            def _start_wcur():
                pltpu.make_async_copy(
                    s_write_buf.at[cur],
                    rec_out_hbm_ref.at[slot, pl.ds(h_off, hg)],
                    write_sems.at[cur],
                ).start()

        # Drain the last two in-flight writes on the final grid iteration.
        last_iter = seq_i == (jnp.maximum(n_act, jnp.int32(1)) - 1)

        @pl.when(last_iter)
        def _drain_writes():
            @pl.when(seq_i >= 1)
            def _drain_prev():
                wp = (
                    ((seq_i - 1) < n_act)
                    & (is_dec_ref[seq_i - 1] != 0)
                    & (valid_slot_ref[seq_i - 1] != 0)
                )

                @pl.when(wp)
                def _dwp():
                    pltpu.make_async_copy(
                        s_write_buf.at[nxt],
                        rec_out_hbm_ref.at[slots_ref[seq_i - 1], pl.ds(h_off, hg)],
                        write_sems.at[nxt],
                    ).wait()

            @pl.when(do_write)
            def _drain_cur():
                pltpu.make_async_copy(
                    s_write_buf.at[cur],
                    rec_out_hbm_ref.at[slot, pl.ds(h_off, hg)],
                    write_sems.at[cur],
                ).wait()

    grid_seqs = jnp.maximum(num_act_1d[0], jnp.int32(1))
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    rec_out, y_out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            in_specs=[
                hbm_spec,
                pl.BlockSpec((None, None, hg * R_pad, P), lambda g, s, *_: (g, s, 0, 0)),
                pl.BlockSpec((None, None, hg * R_pad, N), lambda g, s, *_: (g, s, 0, 0)),
                pl.BlockSpec((None, None, hg * R_pad, N), lambda g, s, *_: (g, s, 0, 0)),
                pl.BlockSpec((None, None, hg * R_pad, P), lambda g, s, *_: (g, s, 0, 0)),
                pl.BlockSpec((None, None, hg * R_pad, N), lambda g, s, *_: (g, s, 0, 0)),
                pl.BlockSpec((None, None, hg, 8), lambda g, s, *_: (g, s, 0, 0)),
            ],
            out_specs=[
                hbm_spec,
                pl.BlockSpec((None, None, hg * R_pad, P), lambda g, s, *_: (g, s, 0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, hg, P, N), rec_dtype),
                pltpu.VMEM((2, hg, P, N), rec_dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
            grid=(num_hg, grid_seqs),
        ),
        out_shape=[
            jax.ShapeDtypeStruct(recurrent_state.shape, rec_dtype),
            jax.ShapeDtypeStruct((num_hg, k_cap, hg * R_pad, P), jnp.float32),
        ],
        input_output_aliases={5: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            disable_bounds_checks=True,
        ),
        name="ssd3_decode_inplace_pallas",
    )(
        slots_i32,
        valid_slot_i32,
        valid_init_i32,
        is_dec_i32,
        num_act_1d,
        recurrent_state,
        x_in,
        k_in,
        q_in,
        px_in,
        pk_in,
        scalars_in,
    )
    y_reshaped = jnp.swapaxes(y_out, 0, 1).reshape(k_cap, H, R_pad, P)[:, :, :R, :]
    return rec_out, y_reshaped


def _ssd3_decode_inplace_fallback(
    recurrent_state: jax.Array,
    X_0: jax.Array,
    k_rot_0: jax.Array,
    q_rot_0: jax.Array,
    prev_x_0: jax.Array,
    prev_k_0: jax.Array,
    exp_adt_0: jax.Array,
    gamma_0: jax.Array,
    beta_0: jax.Array,
    compact_slots: jax.Array,
    compact_valid_slot: jax.Array,
    valid_init_compact: jax.Array,
    compact_is_decode: jax.Array,
    num_active: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX fallback for interpret mode or small non-aligned unit-test shapes."""
    from vllm_torchtpu.models.mamba.ops.mamba_utils import (
        gather_active_mamba_states,
        scatter_mamba_states,
    )

    num_slots = recurrent_state.shape[0]
    safe_slots = jnp.clip(compact_slots, 0, jnp.maximum(num_slots - 1, 0))
    should_read = compact_is_decode & valid_init_compact
    init_s = gather_active_mamba_states(
        recurrent_state, safe_slots, should_read, num_active=num_active
    )

    use_bf16 = X_0.dtype == jnp.bfloat16
    prec = jax.lax.Precision.DEFAULT if use_bf16 else jax.lax.Precision.HIGHEST
    trap = (
        jnp.einsum(
            "shrp,shrn->shpn",
            prev_x_0.astype(jnp.float32),
            prev_k_0.astype(jnp.float32),
            precision=prec,
            preferred_element_type=jnp.float32,
        )
        * beta_0[:, :, None, None]
    )
    s_aug = jnp.where(should_read[:, None, None, None], init_s + trap, 0.0)
    kv = (
        jnp.einsum(
            "shrp,shrn->shpn",
            X_0.astype(jnp.float32),
            k_rot_0.astype(jnp.float32),
            precision=prec,
            preferred_element_type=jnp.float32,
        )
        * gamma_0[:, :, None, None]
    )
    s_new = s_aug * exp_adt_0[:, :, None, None] + kv
    y_total = jnp.einsum(
        "shrn,shpn->shrp",
        q_rot_0.astype(jnp.float32),
        s_new,
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    y_total = jnp.where(compact_is_decode[:, None, None, None], y_total, 0.0)

    updated_rec = scatter_mamba_states(
        recurrent_state,
        compact_slots,
        compact_is_decode & compact_valid_slot,
        s_new,
        num_active=num_active,
    )
    return updated_rec, y_total


class PackedSSD3Prefill(NamedTuple):
    """8-sublane-aligned ragged prefill buffers and per-chunk descriptors."""

    v_packed: jax.Array          # (H, T_pad, P)
    B_packed: jax.Array          # (H, T_pad * R, N)
    C_packed: jax.Array          # (H, T_pad * R, N)
    adt_c: jax.Array             # (max_chunks, H, block_len) fp32
    w_c: jax.Array               # (max_chunks, H, block_len) fp32
    gamma_c: jax.Array           # (max_chunks, H, block_len) fp32
    z_packed: jax.Array | None   # (H, T_pad, P) for MIMO else None
    chunk_tok_start: jax.Array   # (max_chunks,) int32, multiple of 8
    chunk_is_start: jax.Array    # (max_chunks,) int32
    chunk_has_init: jax.Array    # (max_chunks,) int32
    chunk_init_idx: jax.Array    # (max_chunks,) int32
    chunk_out_slot: jax.Array    # (max_chunks,) int32
    num_active_chunks: jax.Array # () int32
    active_prefill_seq: jax.Array  # (num_seqs,) bool
    valid_prefill_tok: jax.Array # (num_tokens,) bool
    tok_c: jax.Array             # (num_tokens,) int32
    tok_l: jax.Array             # (num_tokens,) int32


def pack_ragged_ssd3_prefill(
    v: jax.Array,
    k_rot: jax.Array,
    q_rot: jax.Array,
    adt: jax.Array,
    w: jax.Array,
    gamma: jax.Array,
    z_raw: jax.Array | None,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    state_indices: jax.Array,
    valid_state_slot: jax.Array,
    has_initial_state: jax.Array,
    chunk_size: int,
    *,
    is_mimo: bool,
    mimo_rank: int,
    compute_dtype: jax.typing.DTypeLike,
) -> PackedSSD3Prefill:
    """Pack ragged prefill sequences (``q_len > 1``) into 8-sublane-aligned buffers."""
    num_tokens, H, P = v.shape
    num_seqs = query_start_loc.shape[0] - 1
    R = mimo_rank if is_mimo else 1
    N = k_rot.shape[-1]
    block_len = chunk_size * R

    num_valid_seqs, effective_qsl, seq_lengths = clip_query_start_loc(
        query_start_loc, distribution
    )
    last_valid_loc = effective_qsl[-1]
    prefill_lens = jnp.where(seq_lengths > 1, seq_lengths, 0)
    active_prefill_seq = (
        jnp.arange(num_seqs, dtype=jnp.int32) < num_valid_seqs
    ) & (prefill_lens > 0)

    # Align every prefill sequence start to 8 tokens (TPU sublane alignment).
    padded_8_lens = ((prefill_lens + 7) // 8) * 8
    seq_pack_start = jnp.cumsum(
        jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), padded_8_lens])
    )[:-1]
    max_active_prefill = min(num_seqs, max(1, num_tokens // 2))
    max_packed_8 = (((num_tokens + max_active_prefill * 7) + 7) // 8) * 8
    T_pad = max_packed_8 + chunk_size

    seq_num_chunks = (prefill_lens + chunk_size - 1) // chunk_size
    chunk_start_loc = jnp.cumsum(
        jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), seq_num_chunks])
    )
    num_active_chunks = chunk_start_loc[-1]
    max_chunks = max(
        1, (num_tokens + max_active_prefill * (chunk_size - 1)) // chunk_size
    )

    c_idx = jnp.arange(max_chunks, dtype=jnp.int32)
    c_seq = jnp.minimum(
        jnp.searchsorted(chunk_start_loc[1:], c_idx, side="right"),
        num_seqs - 1,
    )
    local_chunk = c_idx - chunk_start_loc[c_seq]
    is_active_c = c_idx < num_active_chunks

    chunk_tok_start = jnp.where(
        is_active_c, seq_pack_start[c_seq] + local_chunk * chunk_size, jnp.int32(0)
    )
    chunk_is_start = (is_active_c & (local_chunk == 0)).astype(jnp.int32)
    chunk_has_init = (
        is_active_c
        & (local_chunk == 0)
        & has_initial_state[c_seq]
        & valid_state_slot[c_seq]
    ).astype(jnp.int32)
    seq_ord = jnp.cumsum(active_prefill_seq.astype(jnp.int32)) - 1
    chunk_init_idx = jnp.where(
        is_active_c,
        jnp.clip(seq_ord[c_seq], 0, max_active_prefill - 1),
        jnp.int32(0),
    )
    is_last_chunk = is_active_c & (local_chunk == (seq_num_chunks[c_seq] - 1))
    chunk_out_slot = jnp.where(
        is_last_chunk & valid_state_slot[c_seq],
        state_indices[c_seq],
        jnp.int32(-1),
    )

    tok_idx = jnp.arange(num_tokens, dtype=jnp.int32)
    tok_seq = token_sequence_ids(effective_qsl, num_tokens, num_seqs)
    valid_prefill_tok = (tok_idx < last_valid_loc) & (prefill_lens[tok_seq] > 0)
    tok_in_seq = tok_idx - effective_qsl[tok_seq]

    pack_pos = jnp.where(
        valid_prefill_tok, seq_pack_start[tok_seq] + tok_in_seq, jnp.int32(T_pad)
    )
    tok_c_raw = chunk_start_loc[tok_seq] + (tok_in_seq // chunk_size)
    tok_c = jnp.where(valid_prefill_tok, tok_c_raw, jnp.int32(max_chunks))
    tok_l = tok_in_seq % chunk_size

    v_packed = (
        jnp.zeros((H, T_pad, P), dtype=compute_dtype)
        .at[:, pack_pos, :]
        .set(jnp.swapaxes(v, 0, 1).astype(compute_dtype), mode="drop")
    )

    if is_mimo:
        # k_rot / q_rot: (T, H, R, N) -> (H, T_pad, R, N) -> (H, T_pad * R, N)
        B_packed = (
            jnp.zeros((H, T_pad, R, N), dtype=compute_dtype)
            .at[:, pack_pos, :, :]
            .set(jnp.swapaxes(k_rot, 0, 1).astype(compute_dtype), mode="drop")
            .reshape(H, T_pad * R, N)
        )
        C_packed = (
            jnp.zeros((H, T_pad, R, N), dtype=compute_dtype)
            .at[:, pack_pos, :, :]
            .set(jnp.swapaxes(q_rot, 0, 1).astype(compute_dtype), mode="drop")
            .reshape(H, T_pad * R, N)
        )
        assert z_raw is not None
        z_3d = z_raw.reshape(num_tokens, H, P)
        z_packed: jax.Array | None = (
            jnp.zeros((H, T_pad, P), dtype=compute_dtype)
            .at[:, pack_pos, :]
            .set(jnp.swapaxes(z_3d, 0, 1).astype(compute_dtype), mode="drop")
        )
    else:
        B_packed = (
            jnp.zeros((H, T_pad, N), dtype=compute_dtype)
            .at[:, pack_pos, :]
            .set(jnp.swapaxes(k_rot, 0, 1).astype(compute_dtype), mode="drop")
        )
        C_packed = (
            jnp.zeros((H, T_pad, N), dtype=compute_dtype)
            .at[:, pack_pos, :]
            .set(jnp.swapaxes(q_rot, 0, 1).astype(compute_dtype), mode="drop")
        )
        z_packed = None

    # Pack per-chunk scalars with 0.0 on padded tail positions.
    adt_q = (
        jnp.zeros((max_chunks, H, chunk_size), dtype=jnp.float32)
        .at[tok_c, :, tok_l]
        .set(adt.astype(jnp.float32), mode="drop")
    )
    w_q = (
        jnp.zeros((max_chunks, H, chunk_size), dtype=jnp.float32)
        .at[tok_c, :, tok_l]
        .set(w.astype(jnp.float32), mode="drop")
    )
    gamma_q = (
        jnp.zeros((max_chunks, H, chunk_size), dtype=jnp.float32)
        .at[tok_c, :, tok_l]
        .set(gamma.astype(jnp.float32), mode="drop")
    )

    if is_mimo:
        adt_z = jnp.zeros((max_chunks, H, chunk_size, R - 1), dtype=jnp.float32)
        adt_c = jnp.concatenate([adt_q[..., None], adt_z], axis=-1).reshape(
            max_chunks, H, block_len
        )
        w_c = jnp.broadcast_to(
            w_q[..., None], (max_chunks, H, chunk_size, R)
        ).reshape(max_chunks, H, block_len)
        gamma_c = jnp.broadcast_to(
            gamma_q[..., None], (max_chunks, H, chunk_size, R)
        ).reshape(max_chunks, H, block_len)
    else:
        adt_c = adt_q
        w_c = w_q
        gamma_c = gamma_q

    return PackedSSD3Prefill(
        v_packed=v_packed,
        B_packed=B_packed,
        C_packed=C_packed,
        adt_c=adt_c,
        w_c=w_c,
        gamma_c=gamma_c,
        z_packed=z_packed,
        chunk_tok_start=chunk_tok_start,
        chunk_is_start=chunk_is_start,
        chunk_has_init=chunk_has_init,
        chunk_init_idx=chunk_init_idx,
        chunk_out_slot=chunk_out_slot,
        num_active_chunks=num_active_chunks,
        active_prefill_seq=active_prefill_seq,
        valid_prefill_tok=valid_prefill_tok,
        tok_c=tok_c,
        tok_l=tok_l,
    )


def ssd3_fused_ragged_prefill_pallas(
    packed: PackedSSD3Prefill,
    D_param: jax.Array,
    mimo_x: jax.Array | None,
    mimo_o: jax.Array | None,
    mimo_z: jax.Array | None,
    init_h_per_seq: jax.Array,
    recurrent_state: jax.Array,
    *,
    chunk_size: int,
    mimo_rank: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-kernel fused trapezoidal SSD-3 prefill kernel with dynamic active-chunk grid.

    Returns:
      ``(Y_out_chunks, updated_recurrent_state)`` where ``Y_out_chunks`` has shape
      ``(max_chunks, H, chunk_size, P)`` in ``v_packed.dtype`` and already includes
      the trapezoidal diagonal, ``D`` skip, and (for MIMO) ``silu(z * mimo_z) * mimo_o``
      rank reduction.
    """
    H, _, P = packed.v_packed.shape
    N = packed.B_packed.shape[-1]
    R = mimo_rank
    block_len = chunk_size * R
    max_chunks = packed.chunk_tok_start.shape[0]
    rec_dtype = recurrent_state.dtype
    is_mimo = R > 1

    if not _can_use_prefill_pallas(
        num_heads=H,
        head_dim=P,
        d_state=N,
        chunk_size=chunk_size,
        mimo_rank=R,
        interpret=interpret,
    ):
        return _ssd3_fused_ragged_prefill_fallback(
            packed,
            D_param,
            mimo_x,
            mimo_o,
            mimo_z,
            init_h_per_seq,
            recurrent_state,
            chunk_size=chunk_size,
            mimo_rank=R,
        )

    hg = largest_divisor(H, 8)
    num_hg = H // hg
    use_bf16 = packed.v_packed.dtype == jnp.bfloat16
    mat_dtype = jnp.bfloat16 if use_bf16 else jnp.float32
    dot_prec = jax.lax.Precision.DEFAULT if use_bf16 else jax.lax.Precision.HIGHEST

    adt_t = packed.adt_c.reshape(max_chunks, num_hg, hg, block_len)
    w_t = packed.w_c.reshape(max_chunks, num_hg, hg, block_len)
    gamma_t = packed.gamma_c.reshape(max_chunks, num_hg, hg, block_len)
    d_t = jnp.broadcast_to(
        D_param.reshape(num_hg, hg, 1).astype(jnp.float32),
        (num_hg, hg, P),
    )

    if is_mimo:
        assert packed.z_packed is not None
        assert mimo_x is not None and mimo_o is not None and mimo_z is not None
        mx_t = jnp.broadcast_to(
            mimo_x[:, None, :, :], (H, chunk_size, R, P)
        ).reshape(num_hg, hg, block_len, P).astype(mat_dtype)
        mo_t = jnp.broadcast_to(
            mimo_o[:, None, :, :], (H, chunk_size, R, P)
        ).reshape(num_hg, hg, block_len, P).astype(jnp.float32)
        mz_t = jnp.broadcast_to(
            mimo_z[:, None, :, :], (H, chunk_size, R, P)
        ).reshape(num_hg, hg, block_len, P).astype(jnp.float32)
        z_hbm = packed.z_packed
    else:
        mx_t = jnp.zeros((num_hg, hg, P), dtype=jnp.float32)
        mo_t = jnp.zeros((num_hg, hg, P), dtype=jnp.float32)
        mz_t = jnp.zeros((num_hg, hg, P), dtype=jnp.float32)
        z_hbm = packed.v_packed

    tok_start_div8 = (packed.chunk_tok_start // 8).astype(jnp.int32)
    is_start_i32 = packed.chunk_is_start.astype(jnp.int32)
    has_init_i32 = packed.chunk_has_init.astype(jnp.int32)
    init_idx_i32 = packed.chunk_init_idx.astype(jnp.int32)
    out_slot_i32 = packed.chunk_out_slot.astype(jnp.int32)
    num_act_1d = jnp.reshape(
        jnp.clip(packed.num_active_chunks.astype(jnp.int32), 0, max_chunks), (1,)
    )
    need_rec_cast = rec_dtype != jnp.float32

    def kernel(
        tok_start_ref,
        is_start_ref,
        has_init_ref,
        init_idx_ref,
        out_slot_ref,
        num_act_ref,
        v_hbm_ref,
        b_hbm_ref,
        c_hbm_ref,
        z_hbm_ref,
        init_h_hbm_ref,
        rec_hbm_ref,
        adt_ref,
        w_ref,
        gamma_ref,
        mx_ref,
        mo_ref,
        mz_ref,
        d_ref,
        y_out_hbm_ref,
        rec_out_hbm_ref,
        s_ref,
        s_out_buf,
        v_buf,
        b_buf,
        c_buf,
        z_buf,
        y_buf,
        sems,
    ):
        del rec_hbm_ref  # aliased in-place with rec_out_hbm_ref
        g_i = pl.program_id(0)
        c_i = pl.program_id(1)
        h_off = g_i * hg

        @pl.when(c_i < num_act_ref[0])
        def _run_chunk():
            t0_8 = tok_start_ref[c_i]
            t0 = t0_8 * 8
            t0_r = t0_8 * (8 * R)
            do_reset = is_start_ref[c_i] != 0
            do_init_read = do_reset & (has_init_ref[c_i] != 0)
            out_slot = out_slot_ref[c_i]

            c_v = pltpu.make_async_copy(
                v_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0, chunk_size)],
                v_buf,
                sems.at[0],
            )
            c_b = pltpu.make_async_copy(
                b_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0_r, block_len)],
                b_buf,
                sems.at[1],
            )
            c_c = pltpu.make_async_copy(
                c_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0_r, block_len)],
                c_buf,
                sems.at[2],
            )
            c_v.start()
            c_b.start()
            c_c.start()
            if is_mimo:
                c_z = pltpu.make_async_copy(
                    z_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0, chunk_size)],
                    z_buf,
                    sems.at[3],
                )
                c_z.start()

            @pl.when(do_init_read)
            def _load_init():
                c_init = pltpu.make_async_copy(
                    init_h_hbm_ref.at[init_idx_ref[c_i], pl.ds(h_off, hg)],
                    s_ref,
                    sems.at[4],
                )
                c_init.start()
                c_init.wait()

            @pl.when(do_reset & (~do_init_read))
            def _zero_init():
                s_ref[...] = jnp.zeros((hg, P, N), dtype=jnp.float32)

            c_v.wait()
            c_b.wait()
            c_c.wait()
            if is_mimo:
                c_z.wait()

            adt_bl = adt_ref[...].astype(jnp.float32)
            w_bl = w_ref[...].astype(jnp.float32)
            gamma_bl = gamma_ref[...].astype(jnp.float32)

            v_q = v_buf[...].astype(mat_dtype)
            b_rot = b_buf[...].astype(mat_dtype)
            c_rot = c_buf[...].astype(mat_dtype)

            tok_idx = jnp.arange(block_len, dtype=jnp.int32) // R
            if is_mimo:
                tok_q = jnp.arange(chunk_size, dtype=jnp.int32)
                e_tok_t = jnp.broadcast_to(
                    (tok_idx[:, None] == tok_q[None, :]).astype(mat_dtype)[
                        None, :, :
                    ],
                    (hg, block_len, chunk_size),
                )
                v_exp = jax.lax.dot_general(
                    e_tok_t,
                    v_q,
                    (((2,), (1,)), ((0,), (0,))),
                    precision=dot_prec,
                    preferred_element_type=jnp.float32,
                ).astype(mat_dtype)
                x = (v_exp * mx_ref[...]).astype(mat_dtype)
            else:
                x = v_q

            tok_row = tok_idx[:, None]
            tok_col = tok_idx[None, :]
            tril_strict = tok_row > tok_col
            tril_incl = tok_row >= tok_col
            diag_mask = tok_row == tok_col

            da_cumsum = jnp.sum(
                jnp.where(tril_incl[None, :, :], adt_bl[:, None, :], 0.0), axis=-1
            )

            cb = jax.lax.dot_general(
                c_rot,
                b_rot,
                (((2,), (2,)), ((0,), (0,))),
                precision=dot_prec,
                preferred_element_type=jnp.float32,
            )
            da_diff = da_cumsum[:, :, None] - da_cumsum[:, None, :]
            strict_decay = (
                jnp.exp(jnp.clip(da_diff, -100.0, 0.0)) * w_bl[:, None, :]
            )
            decay_mat = jnp.where(
                tril_strict[None, :, :],
                strict_decay,
                jnp.where(diag_mask[None, :, :], gamma_bl[:, :, None], 0.0),
            )
            intra_k = (cb * decay_mat).astype(mat_dtype)
            y_intra = jax.lax.dot_general(
                intra_k,
                x,
                (((2,), (1,)), ((0,), (0,))),
                precision=dot_prec,
                preferred_element_type=jnp.float32,
            )

            da_end = da_cumsum[:, -1:]
            decay_to_end = (
                jnp.exp(jnp.clip(da_end - da_cumsum, -100.0, 0.0)) * w_bl
            )
            b_dec = (
                b_rot.astype(jnp.float32) * decay_to_end[:, :, None]
            ).astype(mat_dtype)
            bx_dec = jax.lax.dot_general(
                x,
                b_dec,
                (((1,), (1,)), ((0,), (0,))),
                precision=dot_prec,
                preferred_element_type=jnp.float32,
            )

            s = s_ref[...]
            decay_from_start = jnp.exp(jnp.clip(da_cumsum, -100.0, 0.0))
            c_dec = (
                c_rot.astype(jnp.float32) * decay_from_start[:, :, None]
            ).astype(mat_dtype)
            y_inter = jax.lax.dot_general(
                c_dec,
                s.astype(mat_dtype),
                (((2,), (2,)), ((0,), (0,))),
                precision=dot_prec,
                preferred_element_type=jnp.float32,
            )

            y_tot = y_intra + y_inter + d_ref[...][:, None, :] * x.astype(jnp.float32)

            if is_mimo:
                z_q = z_buf[...].astype(mat_dtype)
                z_exp = jax.lax.dot_general(
                    e_tok_t,
                    z_q,
                    (((2,), (1,)), ((0,), (0,))),
                    precision=dot_prec,
                    preferred_element_type=jnp.float32,
                )
                y_gated = (
                    y_tot * jax.nn.silu(z_exp * mz_ref[...]) * mo_ref[...]
                ).astype(mat_dtype)
                e_tok = jnp.swapaxes(e_tok_t, 1, 2)
                y_out = jax.lax.dot_general(
                    e_tok,
                    y_gated,
                    (((2,), (1,)), ((0,), (0,))),
                    precision=dot_prec,
                    preferred_element_type=jnp.float32,
                )
                y_buf[...] = y_out.astype(packed.v_packed.dtype)
            else:
                y_buf[...] = y_tot.astype(packed.v_packed.dtype)

            chunk_total_decay = jnp.exp(jnp.clip(da_end[:, 0], -100.0, 0.0))
            s_new = s * chunk_total_decay[:, None, None] + bx_dec
            s_ref[...] = s_new

            c_y = pltpu.make_async_copy(
                y_buf, y_out_hbm_ref.at[c_i, pl.ds(h_off, hg)], sems.at[5]
            )
            c_y.start()

            @pl.when(out_slot >= 0)
            def _save_final():
                if need_rec_cast:
                    s_out_buf[...] = s_new.astype(rec_dtype)
                    src_s = s_out_buf
                else:
                    src_s = s_ref
                c_s = pltpu.make_async_copy(
                    src_s,
                    rec_out_hbm_ref.at[out_slot, pl.ds(h_off, hg)],
                    sems.at[4],
                )
                c_s.start()
                c_s.wait()

            c_y.wait()

    grid_chunks = jnp.maximum(num_act_1d[0], jnp.int32(1))
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    buf1 = pl.Buffered(buffer_count=1)
    mimo_spec = pl.BlockSpec(
        (None, hg, block_len, P) if is_mimo else (None, hg, P),
        lambda g, c, *_: (g, 0, 0, 0) if is_mimo else (g, 0, 0),
        pipeline_mode=buf1,
    )

    y_out, rec_out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            in_specs=[
                hbm_spec,
                hbm_spec,
                hbm_spec,
                hbm_spec,
                hbm_spec,
                hbm_spec,
                pl.BlockSpec((None, None, hg, block_len), lambda g, c, *_: (c, g, 0, 0)),
                pl.BlockSpec((None, None, hg, block_len), lambda g, c, *_: (c, g, 0, 0)),
                pl.BlockSpec((None, None, hg, block_len), lambda g, c, *_: (c, g, 0, 0)),
                mimo_spec,
                mimo_spec,
                mimo_spec,
                pl.BlockSpec((None, hg, P), lambda g, c, *_: (g, 0, 0), pipeline_mode=buf1),
            ],
            out_specs=[hbm_spec, hbm_spec],
            scratch_shapes=[
                pltpu.VMEM((hg, P, N), jnp.float32),
                pltpu.VMEM((hg, P, N), rec_dtype) if need_rec_cast else pltpu.VMEM((8, 128), jnp.float32),
                pltpu.VMEM((hg, chunk_size, P), packed.v_packed.dtype),
                pltpu.VMEM((hg, block_len, N), packed.B_packed.dtype),
                pltpu.VMEM((hg, block_len, N), packed.C_packed.dtype),
                pltpu.VMEM((hg, chunk_size, P), packed.v_packed.dtype),
                pltpu.VMEM((hg, chunk_size, P), packed.v_packed.dtype),
                pltpu.SemaphoreType.DMA((6,)),
            ],
            grid=(num_hg, grid_chunks),
        ),
        out_shape=[
            jax.ShapeDtypeStruct(
                (max_chunks, H, chunk_size, P), packed.v_packed.dtype
            ),
            jax.ShapeDtypeStruct(recurrent_state.shape, rec_dtype),
        ],
        input_output_aliases={11: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            disable_bounds_checks=True,
        ),
        name="ssd3_fused_ragged_prefill_pallas",
    )(
        tok_start_div8,
        is_start_i32,
        has_init_i32,
        init_idx_i32,
        out_slot_i32,
        num_act_1d,
        packed.v_packed,
        packed.B_packed,
        packed.C_packed,
        z_hbm,
        init_h_per_seq,
        recurrent_state,
        adt_t,
        w_t,
        gamma_t,
        mx_t,
        mo_t,
        mz_t,
        d_t,
    )
    return y_out, rec_out


def _ssd3_fused_ragged_prefill_fallback(
    packed: PackedSSD3Prefill,
    D_param: jax.Array,
    mimo_x: jax.Array | None,
    mimo_o: jax.Array | None,
    mimo_z: jax.Array | None,
    init_h_per_seq: jax.Array,
    recurrent_state: jax.Array,
    *,
    chunk_size: int,
    mimo_rank: int,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX fallback matching ``ssd3_fused_ragged_prefill_pallas``."""
    H, _, P = packed.v_packed.shape
    N = packed.B_packed.shape[-1]
    R = mimo_rank
    block_len = chunk_size * R
    max_chunks = packed.chunk_tok_start.shape[0]
    is_mimo = R > 1
    use_bf16 = packed.v_packed.dtype == jnp.bfloat16
    prec = jax.lax.Precision.DEFAULT if use_bf16 else jax.lax.Precision.HIGHEST
    num_slots = recurrent_state.shape[0]

    tok_idx = jnp.arange(block_len, dtype=jnp.int32) // R
    tok_row = tok_idx[:, None]
    tok_col = tok_idx[None, :]
    tril_strict = tok_row > tok_col
    tril_incl = tok_row >= tok_col
    diag_mask = tok_row == tok_col

    init_s = jnp.zeros((H, P, N), dtype=jnp.float32)

    def _scan_body(carry, c_i):
        s_prev, rec_cur = carry
        is_act = c_i < packed.num_active_chunks
        t0 = packed.chunk_tok_start[c_i]
        do_reset = packed.chunk_is_start[c_i] != 0
        do_init_read = do_reset & (packed.chunk_has_init[c_i] != 0)
        init_idx = packed.chunk_init_idx[c_i]
        out_slot = packed.chunk_out_slot[c_i]

        s = jnp.where(
            do_reset,
            jnp.where(do_init_read, init_h_per_seq[init_idx], jnp.zeros_like(s_prev)),
            s_prev,
        )

        v_q = jax.lax.dynamic_slice(packed.v_packed, (0, t0, 0), (H, chunk_size, P))
        b_rot = jax.lax.dynamic_slice(
            packed.B_packed, (0, t0 * R, 0), (H, block_len, N)
        )
        c_rot = jax.lax.dynamic_slice(
            packed.C_packed, (0, t0 * R, 0), (H, block_len, N)
        )
        adt_bl = packed.adt_c[c_i]
        w_bl = packed.w_c[c_i]
        gamma_bl = packed.gamma_c[c_i]

        if is_mimo:
            assert packed.z_packed is not None
            assert mimo_x is not None and mimo_o is not None and mimo_z is not None
            x = (
                v_q[:, :, None, :].astype(jnp.float32)
                * mimo_x[:, None, :, :].astype(jnp.float32)
            ).reshape(H, block_len, P)
        else:
            x = v_q.astype(jnp.float32)

        da_cumsum = jnp.sum(
            jnp.where(tril_incl[None, :, :], adt_bl[:, None, :], 0.0), axis=-1
        )
        cb = jax.lax.dot_general(
            c_rot.astype(jnp.float32),
            b_rot.astype(jnp.float32),
            (((2,), (2,)), ((0,), (0,))),
            precision=prec,
            preferred_element_type=jnp.float32,
        )
        da_diff = da_cumsum[:, :, None] - da_cumsum[:, None, :]
        strict_decay = jnp.exp(jnp.clip(da_diff, -100.0, 0.0)) * w_bl[:, None, :]
        decay_mat = jnp.where(
            tril_strict[None, :, :],
            strict_decay,
            jnp.where(diag_mask[None, :, :], gamma_bl[:, :, None], 0.0),
        )
        y_intra = jax.lax.dot_general(
            cb * decay_mat,
            x,
            (((2,), (1,)), ((0,), (0,))),
            precision=prec,
            preferred_element_type=jnp.float32,
        )
        da_end = da_cumsum[:, -1:]
        decay_to_end = jnp.exp(jnp.clip(da_end - da_cumsum, -100.0, 0.0)) * w_bl
        b_dec = b_rot.astype(jnp.float32) * decay_to_end[:, :, None]
        bx_dec = jax.lax.dot_general(
            x,
            b_dec,
            (((1,), (1,)), ((0,), (0,))),
            precision=prec,
            preferred_element_type=jnp.float32,
        )
        decay_from_start = jnp.exp(jnp.clip(da_cumsum, -100.0, 0.0))
        c_dec = c_rot.astype(jnp.float32) * decay_from_start[:, :, None]
        y_inter = jax.lax.dot_general(
            c_dec,
            s,
            (((2,), (2,)), ((0,), (0,))),
            precision=prec,
            preferred_element_type=jnp.float32,
        )
        y_tot = y_intra + y_inter + D_param.astype(jnp.float32)[:, None, None] * x

        if is_mimo:
            assert packed.z_packed is not None
            assert mimo_o is not None and mimo_z is not None
            z_q = jax.lax.dynamic_slice(
                packed.z_packed, (0, t0, 0), (H, chunk_size, P)
            ).astype(jnp.float32)
            y_4d = y_tot.reshape(H, chunk_size, R, P)
            gated = y_4d * jax.nn.silu(
                z_q[:, :, None, :] * mimo_z[:, None, :, :].astype(jnp.float32)
            )
            y_out = jnp.sum(
                gated * mimo_o[:, None, :, :].astype(jnp.float32), axis=2
            ).astype(packed.v_packed.dtype)
        else:
            y_out = y_tot.astype(packed.v_packed.dtype)

        chunk_total_decay = jnp.exp(jnp.clip(da_end[:, 0], -100.0, 0.0))
        s_new = s * chunk_total_decay[:, None, None] + bx_dec
        s_next = jnp.where(is_act, s_new, s_prev)
        write_slot = jnp.where(is_act & (out_slot >= 0), out_slot, num_slots)
        rec_next = rec_cur.at[write_slot].set(
            s_new.astype(recurrent_state.dtype), mode="drop"
        )
        y_out = jnp.where(is_act, y_out, jnp.zeros_like(y_out))
        return (s_next, rec_next), y_out

    (_, rec_out), y_chunks = jax.lax.scan(
        _scan_body,
        (init_s, recurrent_state),
        jnp.arange(max_chunks, dtype=jnp.int32),
    )
    return y_chunks, rec_out
