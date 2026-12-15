# Copyright (c) 2026, Dao AI Lab, Goombalab.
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
"""JAX/Pallas implementation of the Mamba-3 Mixer core for TPU.

Uses our fused TPU Pallas kernels:
  - ``ssd3_decode_inplace_pallas``: double-buffered in-place HBM-DMA decode with
    RoPE-orthogonality single-contraction readout (fusing the trapezoidal diagonal).
  - ``ssd3_fused_ragged_prefill_pallas``: single-kernel fused trapezoidal SSD-3
    prefill on an 8-sublane-aligned ragged stream with a dynamic active-chunk grid,
    VMEM-resident ``float32`` state, fused diagonal/``D``-skip/MIMO gating, native
    ``bfloat16`` MXU contractions on ``bfloat16`` inputs, and direct in-place
    HBM state writes.
  - Pure-decode fast path skips ``jax.lax.associative_scan`` and avoids redundant
    state gather/scatter passes.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.ssd_scan.ssd3_fused_pallas import (
    TPU_SSD3_BLOCK_LEN,
    pack_ragged_ssd3_prefill,
    ssd3_decode_inplace_pallas,
    ssd3_fused_ragged_prefill_pallas,
)
from vllm_torchtpu.layers.core.mamba_utils import token_sequence_ids
from vllm_torchtpu.models.mamba.ops.mamba_utils import (
    broadcast_groups_to_heads,
    gather_active_mamba_states,
    jax_gated_rms_norm,
    pack_active_chunk_initial_states,
    prepare_mamba_batch_metadata,
    run_replicated_shard_map,
    scatter_mamba_states,
)

_TWO_PI = float(2.0 * math.pi)
_INV_TWO_PI = float(1.0 / (2.0 * math.pi))


def _wrap_2pi(x: jax.Array) -> jax.Array:
    """Branchless float32 modulo ``2 * pi`` guaranteed strictly in ``[0, 2*pi)``."""
    w = x - _TWO_PI * jnp.floor(x * _INV_TWO_PI)
    return jnp.where(w >= _TWO_PI, jnp.zeros_like(w), w)


def jax_heavy_tail_activation(x: jax.Array) -> jax.Array:
    """Upstream ``mamba_ssm.modules.mamba3.heavy_tail_activation`` in float32."""
    x_f32 = x.astype(jnp.float32)
    neg = jnp.minimum(x_f32, 0.0)
    pos = jnp.maximum(x_f32, 0.0)
    return pos + jnp.reciprocal(1.0 - neg)


def jax_rms_norm_per_feature(
    x: jax.Array,
    weight: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
    """Apply RMSNorm over the trailing ``d_state`` axis for ``B`` and ``C``."""
    x_f32 = x.astype(jnp.float32)
    variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    return (x_f32 * jax.lax.rsqrt(variance + eps) * weight.astype(jnp.float32)).astype(
        x.dtype
    )


def _rotate_pairs_siso(
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    num_rope_angles: int,
) -> jax.Array:
    """Apply 2D rotary embedding to interleaved pairs ``(2i, 2i+1)`` for SISO."""
    num_tokens, num_heads, d_state = x.shape
    rot_dim = 2 * num_rope_angles
    x_rot_part = x[..., :rot_dim].reshape(num_tokens, num_heads, num_rope_angles, 2)
    x0 = x_rot_part[..., 0].astype(jnp.float32)
    x1 = x_rot_part[..., 1].astype(jnp.float32)
    xo0 = x0 * cos - x1 * sin
    xo1 = x0 * sin + x1 * cos
    rotated = jnp.stack([xo0, xo1], axis=-1).reshape(num_tokens, num_heads, rot_dim)
    rotated = rotated.astype(x.dtype)
    if rot_dim < d_state:
        return jnp.concatenate([rotated, x[..., rot_dim:]], axis=-1)
    return rotated


def _rotate_split_half_mimo(
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    num_rope_angles: int,
) -> jax.Array:
    """Apply 2D split-half rotary embedding across rank channels for MIMO."""
    half = x.shape[-1] // 2
    x0 = x[..., :num_rope_angles].astype(jnp.float32)
    x_mid = x[..., num_rope_angles:half]
    x1 = x[..., half : half + num_rope_angles].astype(jnp.float32)
    x_tail = x[..., half + num_rope_angles :]
    xo0 = (x0 * cos - x1 * sin).astype(x.dtype)
    xo1 = (x0 * sin + x1 * cos).astype(x.dtype)
    return jnp.concatenate([xo0, x_mid, xo1, x_tail], axis=-1)


def _project_and_norm_qkv(
    j_projected_states: jax.Array,
    j_B_norm_weight: jax.Array,
    j_C_norm_weight: jax.Array,
    j_B_bias: jax.Array,
    j_C_bias: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    r: int,
    is_mimo: bool,
    rms_norm_eps: float,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Split projected states and compute RMS-normalized Q/K pre-rotations."""
    num_tokens = j_projected_states.shape[0]
    local_intermediate = num_heads * head_dim
    local_bc = r * n_groups * d_state

    s1 = local_intermediate
    s2 = s1 + local_intermediate
    s3 = s2 + local_bc
    s4 = s3 + local_bc
    s5 = s4 + num_heads
    s6 = s5 + num_heads
    s7 = s6 + num_heads
    (
        z_raw,
        v_raw,
        B_raw,
        C_raw,
        dd_dt,
        dd_A,
        trap_raw,
        angle_raw,
    ) = jnp.split(
        j_projected_states,
        [s1, s2, s3, s4, s5, s6, s7],
        axis=-1,
    )

    v = v_raw.reshape(num_tokens, num_heads, head_dim)
    if is_mimo:
        B_unpacked = B_raw.reshape(num_tokens, r, n_groups, d_state).transpose(
            0, 2, 1, 3
        )
        C_unpacked = C_raw.reshape(num_tokens, r, n_groups, d_state).transpose(
            0, 2, 1, 3
        )
    else:
        B_unpacked = B_raw.reshape(num_tokens, n_groups, d_state)
        C_unpacked = C_raw.reshape(num_tokens, n_groups, d_state)

    B_grouped = jax_rms_norm_per_feature(B_unpacked, j_B_norm_weight, eps=rms_norm_eps)
    C_grouped = jax_rms_norm_per_feature(C_unpacked, j_C_norm_weight, eps=rms_norm_eps)

    B_normed = broadcast_groups_to_heads(B_grouped, num_heads)
    C_normed = broadcast_groups_to_heads(C_grouped, num_heads)
    q_pre = C_normed + j_C_bias.astype(C_normed.dtype)[None, ...]
    k_pre = B_normed + j_B_bias.astype(B_normed.dtype)[None, ...]
    return z_raw, v, q_pre, k_pre, dd_dt, dd_A, trap_raw, angle_raw


def _discretize_and_apply_rope(
    v: jax.Array,
    q_pre: jax.Array,
    k_pre: jax.Array,
    dd_dt: jax.Array,
    dd_A: jax.Array,
    trap_raw: jax.Array,
    angle_raw: jax.Array,
    j_dt_bias: jax.Array,
    j_mimo_x: jax.Array | None,
    prev_angle_seqs: jax.Array,
    effective_query_start_loc: jax.Array,
    seq_start_tokens: jax.Array,
    valid_init_seq: jax.Array,
    *,
    max_reqs: int,
    num_rope_angles: int,
    A_floor: float,
    is_mimo: bool,
    skip_angle_scan: jax.Array | None = None,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Compute trapezoidal discretization and segmented cumulative 2D RoPE."""
    num_tokens = v.shape[0]

    A = jnp.minimum(-jax_heavy_tail_activation(dd_A), -A_floor)
    dt = jax.nn.softplus(dd_dt.astype(jnp.float32) + j_dt_bias.astype(jnp.float32))
    adt = A * dt
    trap = jax.nn.sigmoid(trap_raw.astype(jnp.float32))
    gamma = dt * trap
    beta = dt * (1.0 - trap)

    token_indices = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_id = token_sequence_ids(effective_query_start_loc, num_tokens, max_reqs)
    seq_start_for_token = effective_query_start_loc[seq_id]
    seq_end_for_token = effective_query_start_loc[seq_id + 1]

    angle_delta = (
        jnp.tanh(angle_raw.astype(jnp.float32))[:, None, :] * jnp.pi * dt[:, :, None]
    )
    seeded_prev_angles = jnp.where(valid_init_seq[:, None, None], prev_angle_seqs, 0.0)
    angle_init_offsets = (
        jnp.zeros_like(angle_delta)
        .at[seq_start_tokens]
        .add(seeded_prev_angles, mode="drop")
    )
    step_angles = _wrap_2pi(angle_delta + angle_init_offsets)
    is_seq_start = token_indices == seq_start_for_token

    def _run_seg_scan(_: None) -> jax.Array:
        def _seg_angle_combine(
            left: tuple[jax.Array, jax.Array],
            right: tuple[jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            a_l, r_l = left
            a_r, r_r = right
            combined_angle = jnp.where(r_r[:, None, None], a_r, _wrap_2pi(a_l + a_r))
            return combined_angle, r_l | r_r

        angles, _ = jax.lax.associative_scan(
            _seg_angle_combine, (step_angles, is_seq_start), axis=0
        )
        return angles

    if skip_angle_scan is None:
        angle_cumsum = _run_seg_scan(None)
    else:
        angle_cumsum = jax.lax.cond(
            skip_angle_scan, lambda _: step_angles, _run_seg_scan, operand=None
        )

    cos = jnp.cos(angle_cumsum)
    sin = jnp.sin(angle_cumsum)

    is_last_token_in_seq = token_indices == (seq_end_for_token - 1)
    beta_shifted = jnp.pad(beta[1:], ((0, 1), (0, 0)))
    scale = gamma + jnp.where(is_last_token_in_seq[:, None], 0.0, beta_shifted)

    if is_mimo:
        if j_mimo_x is None:
            raise ValueError("j_mimo_x is required when is_mimo=True.")
        cos_mimo = cos[:, :, None, :]
        sin_mimo = sin[:, :, None, :]
        q_rot = _rotate_split_half_mimo(q_pre, cos_mimo, sin_mimo, num_rope_angles)
        k_rot = _rotate_split_half_mimo(k_pre, cos_mimo, sin_mimo, num_rope_angles)
        k_scaled = (k_rot.astype(jnp.float32) * scale[:, :, None, None]).astype(v.dtype)
        X_scan = (
            v[:, :, None, :].astype(jnp.float32)
            * j_mimo_x[None, ...].astype(jnp.float32)
        ).astype(v.dtype)
    else:
        q_rot = _rotate_pairs_siso(q_pre, cos, sin, num_rope_angles)
        k_rot = _rotate_pairs_siso(k_pre, cos, sin, num_rope_angles)
        k_scaled = (k_rot.astype(jnp.float32) * scale[:, :, None]).astype(v.dtype)
        X_scan = v

    return X_scan, q_rot, k_rot, k_scaled, adt, gamma, beta, angle_cumsum


def _augment_initial_states_trapezoidal(
    init_states_compact: jax.Array,
    prev_x_compact: jax.Array,
    prev_k_compact: jax.Array,
    beta: jax.Array,
    safe_start_tokens: jax.Array,
    valid_init_compact: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    r: int,
    is_mimo: bool,
) -> jax.Array:
    """Add cross-step trapezoidal tail ``beta_start * outer(prev_x, prev_k)``."""
    k_cap = valid_init_compact.shape[0]
    beta_at_seq_start = beta[safe_start_tokens]

    if is_mimo:
        prev_x_r = prev_x_compact.reshape(k_cap, num_heads, r, head_dim)
        prev_k_r = prev_k_compact.reshape(k_cap, num_heads, r, d_state)
        trap_tail = (
            jnp.einsum(
                "shrp,shrn->shpn",
                prev_x_r,
                prev_k_r,
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )
            * beta_at_seq_start[:, :, None, None]
        )
    else:
        trap_tail = (
            prev_x_compact[:, :, :, None]
            * prev_k_compact[:, :, None, :]
            * beta_at_seq_start[:, :, None, None]
        )

    return jnp.where(
        valid_init_compact[:, None, None, None],
        init_states_compact + trap_tail,
        0.0,
    )


def _finalize_decode_output(
    Y_1tok_with_diag: jax.Array,  # (k_cap, H, R, P) fp32
    X_0: jax.Array,               # (k_cap, H, R, P)
    z_raw: jax.Array,             # (T, H * P)
    safe_start_tokens: jax.Array, # (k_cap,)
    j_D: jax.Array,               # (H,)
    j_mimo_o: jax.Array | None,
    j_mimo_z: jax.Array | None,
    *,
    num_heads: int,
    head_dim: int,
    is_mimo: bool,
    output_dtype: jax.typing.DTypeLike,
) -> jax.Array:
    """Add ``D`` skip and (for MIMO) apply ``silu(z * mimo_z) * mimo_o`` reduction."""
    if is_mimo:
        if j_mimo_o is None or j_mimo_z is None:
            raise ValueError("j_mimo_o and j_mimo_z are required when is_mimo=True.")
        k_cap = Y_1tok_with_diag.shape[0]
        y_full = (
            Y_1tok_with_diag
            + j_D.astype(jnp.float32)[None, :, None, None] * X_0.astype(jnp.float32)
        )
        z_0 = z_raw[safe_start_tokens].reshape(k_cap, num_heads, 1, head_dim).astype(
            jnp.float32
        )
        gated = y_full * jax.nn.silu(z_0 * j_mimo_z[None, ...].astype(jnp.float32))
        y_comb = jnp.sum(gated * j_mimo_o[None, ...].astype(jnp.float32), axis=2)
        return y_comb.astype(output_dtype)

    y_full = (
        Y_1tok_with_diag[:, :, 0, :]
        + j_D.astype(jnp.float32)[None, :, None] * X_0[:, :, 0, :].astype(jnp.float32)
    )
    return y_full.astype(output_dtype)


def _update_aux_state(
    aux_state: jax.Array,
    X_last: jax.Array,
    k_rot_last: jax.Array,
    angle_last: jax.Array,
    compact_slots: jax.Array,
    compact_valid_slot: jax.Array,
    num_nonempty_seqs: jax.Array,
    *,
    num_heads: int,
    dim_x_aux: int,
    dim_k_aux: int,
) -> jax.Array:
    """Scatter updated boundary auxiliary states for active rows."""
    k_cap = compact_slots.shape[0]
    new_prev_x = X_last.reshape(k_cap, num_heads, dim_x_aux).astype(aux_state.dtype)
    new_prev_k = k_rot_last.reshape(k_cap, num_heads, dim_k_aux).astype(aux_state.dtype)
    new_prev_angle = angle_last.astype(aux_state.dtype)
    new_aux_for_seqs = jnp.concatenate(
        [new_prev_x, new_prev_k, new_prev_angle], axis=-1
    )
    return scatter_mamba_states(
        aux_state,
        compact_slots,
        compact_valid_slot,
        new_aux_for_seqs,
        num_active=num_nonempty_seqs,
    )


def run_jax_mamba_mixer3_local(
    j_projected_states: jax.Array,
    aux_state: jax.Array,
    recurrent_state: jax.Array,
    j_B_norm_weight: jax.Array,
    j_C_norm_weight: jax.Array,
    j_B_bias: jax.Array,
    j_C_bias: jax.Array,
    j_D: jax.Array,
    j_dt_bias: jax.Array,
    j_norm_weight: jax.Array | None,
    j_mimo_x: jax.Array | None,
    j_mimo_o: jax.Array | None,
    j_mimo_z: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    num_rope_angles: int,
    chunk_size: int,
    is_mimo: bool = False,
    mimo_rank: int = 1,
    A_floor: float = 1e-4,
    rms_norm_eps: float = 1e-5,
    apply_rms_norm: bool = True,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run local per-rank Mamba-3 mixer over a ragged batch using fused Pallas kernels."""
    r = mimo_rank if is_mimo else 1
    num_tokens = j_projected_states.shape[0]
    max_reqs = seq_lens.shape[0]
    num_slots = recurrent_state.shape[0]
    local_intermediate = num_heads * head_dim
    output_dtype = j_projected_states.dtype

    meta = prepare_mamba_batch_metadata(
        query_start_loc,
        seq_lens,
        distribution,
        state_indices,
        num_tokens=num_tokens,
        num_slots=num_slots,
    )
    no_prefill_seqs = ~jnp.any(meta.is_prefill_seq)

    compact_ids = meta.compact_seq_ids
    compact_slots = state_indices[compact_ids]
    compact_safe_slots = meta.safe_state_indices[compact_ids]
    compact_valid_slot = meta.compact_valid & meta.valid_state_slot[compact_ids]
    valid_init_compact = compact_valid_slot & meta.has_initial_state[compact_ids]
    compact_is_decode = meta.compact_valid & meta.is_decode_seq[compact_ids]
    k_cap = compact_ids.shape[0]

    safe_start_tokens = jnp.clip(
        meta.effective_query_start_loc[compact_ids],
        0,
        jnp.maximum(num_tokens - 1, 0),
    )
    seq_start_tokens = jnp.where(meta.compact_valid, safe_start_tokens, num_tokens)
    decode_tok_indices = jnp.where(compact_is_decode, safe_start_tokens, num_tokens)

    z_raw, v, q_pre, k_pre, dd_dt, dd_A, trap_raw, angle_raw = _project_and_norm_qkv(
        j_projected_states,
        j_B_norm_weight,
        j_C_norm_weight,
        j_B_bias,
        j_C_bias,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        r=r,
        is_mimo=is_mimo,
        rms_norm_eps=rms_norm_eps,
    )

    dim_x_aux = r * head_dim
    dim_k_aux = r * d_state
    aux_for_seqs = gather_active_mamba_states(
        aux_state,
        compact_safe_slots,
        valid_init_compact,
        num_active=meta.num_nonempty_seqs,
    )
    prev_x_seqs = aux_for_seqs[..., :dim_x_aux]
    prev_k_seqs = aux_for_seqs[..., dim_x_aux : dim_x_aux + dim_k_aux]
    prev_angle_seqs = aux_for_seqs[..., dim_x_aux + dim_k_aux :]

    X_scan, q_rot, k_rot, _k_scaled, adt, gamma, beta, angle_cumsum = (
        _discretize_and_apply_rope(
            v,
            q_pre,
            k_pre,
            dd_dt,
            dd_A,
            trap_raw,
            angle_raw,
            j_dt_bias,
            j_mimo_x,
            prev_angle_seqs,
            meta.effective_query_start_loc,
            seq_start_tokens,
            valid_init_compact,
            max_reqs=max_reqs,
            num_rope_angles=num_rope_angles,
            A_floor=A_floor,
            is_mimo=is_mimo,
            skip_angle_scan=no_prefill_seqs,
        )
    )

    # Helper to prepare 4D `(k_cap, H, R, ...)` decode slices and invoke the
    # fused in-place double-buffered decode Pallas kernel.
    def _run_decode_inplace(rec_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        if is_mimo:
            if j_mimo_x is None:
                raise ValueError("j_mimo_x is required when is_mimo=True.")
            X_0 = (
                v[safe_start_tokens][:, :, None, :].astype(jnp.float32)
                * j_mimo_x[None, ...].astype(jnp.float32)
            ).astype(v.dtype)
            k_rot_0 = k_rot[safe_start_tokens]
            q_rot_0 = q_rot[safe_start_tokens]
        else:
            X_0 = v[safe_start_tokens][:, :, None, :]
            k_rot_0 = k_rot[safe_start_tokens][:, :, None, :]
            q_rot_0 = q_rot[safe_start_tokens][:, :, None, :]

        prev_x_0 = prev_x_seqs.reshape(k_cap, num_heads, r, head_dim)
        prev_k_0 = prev_k_seqs.reshape(k_cap, num_heads, r, d_state)
        exp_adt_0 = jnp.exp(adt[safe_start_tokens])
        gamma_0 = gamma[safe_start_tokens]
        beta_0 = beta[safe_start_tokens]

        rec_out, Y_1tok_with_diag = ssd3_decode_inplace_pallas(
            rec_in,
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
            meta.num_nonempty_seqs,
            interpret=interpret,
        )
        Y_1tok_final = _finalize_decode_output(
            Y_1tok_with_diag,
            X_0,
            z_raw,
            safe_start_tokens,
            j_D,
            j_mimo_o,
            j_mimo_z,
            num_heads=num_heads,
            head_dim=head_dim,
            is_mimo=is_mimo,
            output_dtype=output_dtype,
        )
        return rec_out, Y_1tok_final

    def _pure_decode_branch(rec_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        rec_out, Y_1tok_final = _run_decode_inplace(rec_in)
        y_zeros = jnp.zeros((num_tokens, num_heads, head_dim), dtype=output_dtype)
        y_merged = y_zeros.at[decode_tok_indices].set(Y_1tok_final, mode="drop")
        return y_merged.reshape(num_tokens, local_intermediate), rec_out

    def _general_ragged_branch(rec_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        # 1. Update any 1-token decode rows in-place (skipped on pure prefill).
        has_decodes = jnp.any(compact_is_decode)
        rec_after_dec, Y_1tok_final = jax.lax.cond(
            has_decodes,
            _run_decode_inplace,
            lambda r_st: (
                r_st,
                jnp.zeros((k_cap, num_heads, head_dim), dtype=output_dtype),
            ),
            operand=rec_in,
        )

        # 2. Compute per-token trapezoidal weight `w = gamma + beta_next`
        # (with `beta_next = 0` on each sequence's final token).
        token_indices = jnp.arange(num_tokens, dtype=jnp.int32)
        seq_id = token_sequence_ids(meta.effective_query_start_loc, num_tokens, max_reqs)
        seq_end_for_token = meta.effective_query_start_loc[seq_id + 1]
        is_last_tok = token_indices == (seq_end_for_token - 1)
        beta_shifted = jnp.pad(beta[1:], ((0, 1), (0, 0)))
        w = gamma + jnp.where(is_last_tok[:, None], 0.0, beta_shifted)

        # 3. Pack prefill sequences (`q_len > 1`) into 8-aligned ragged buffers.
        packed = pack_ragged_ssd3_prefill(
            v,
            k_rot,
            q_rot,
            adt,
            w,
            gamma,
            z_raw if is_mimo else None,
            query_start_loc,
            distribution,
            state_indices,
            meta.valid_state_slot,
            meta.has_initial_state,
            chunk_size,
            is_mimo=is_mimo,
            mimo_rank=r,
            compute_dtype=v.dtype,
        )

        # 4. Gather & augment initial states ONLY for continuing prefill seqs
        # (0 HBM reads on fresh prefills where `has_init_prefill` is False!).
        active_prefill_compact = meta.compact_valid & packed.active_prefill_seq[compact_ids]
        valid_init_prefill = valid_init_compact & active_prefill_compact
        has_init_prefill = jnp.any(valid_init_prefill)
        init_states_prefill = gather_active_mamba_states(
            rec_after_dec,
            compact_safe_slots,
            valid_init_prefill,
            num_active=meta.num_nonempty_seqs,
        )
        init_states_aug = jax.lax.cond(
            has_init_prefill,
            lambda s_in: _augment_initial_states_trapezoidal(
                s_in,
                prev_x_seqs,
                prev_k_seqs,
                beta,
                safe_start_tokens,
                valid_init_prefill,
                num_heads=num_heads,
                head_dim=head_dim,
                d_state=d_state,
                r=r,
                is_mimo=is_mimo,
            ),
            lambda s_in: s_in,
            operand=init_states_prefill,
        )
        init_h_per_seq = pack_active_chunk_initial_states(
            init_states_aug,
            active_prefill_compact,
            has_init_prefill,
            num_active=meta.num_nonempty_seqs,
            max_chunk_seqs=min(max_reqs, max(1, num_tokens // 2)),
        )

        # 5. Single fused Pallas kernel (active chunks only, in-place rec write!).
        Y_out_chunks, rec_out = ssd3_fused_ragged_prefill_pallas(
            packed,
            j_D,
            j_mimo_x,
            j_mimo_o,
            j_mimo_z,
            init_h_per_seq,
            rec_after_dec,
            chunk_size=chunk_size,
            mimo_rank=r,
            interpret=interpret,
        )

        # 6. Unpack prefill outputs safely and merge any mixed decode outputs.
        safe_c = jnp.where(packed.valid_prefill_tok, packed.tok_c, jnp.int32(0))
        safe_l = jnp.where(packed.valid_prefill_tok, packed.tok_l, jnp.int32(0))
        Y_prefill = jnp.where(
            packed.valid_prefill_tok[:, None, None],
            Y_out_chunks[safe_c, :, safe_l, :].astype(output_dtype),
            jnp.zeros((), dtype=output_dtype),
        )
        Y_merged = Y_prefill.at[decode_tok_indices].set(Y_1tok_final, mode="drop")
        return Y_merged.reshape(num_tokens, local_intermediate), rec_out

    if num_tokens <= 1:
        Y_final, updated_recurrent_state = _pure_decode_branch(recurrent_state)
    else:
        Y_final, updated_recurrent_state = jax.lax.cond(
            no_prefill_seqs,
            _pure_decode_branch,
            _general_ragged_branch,
            operand=recurrent_state,
        )

    last_token_indices = jnp.clip(
        meta.effective_query_start_loc[compact_ids + 1] - 1,
        0,
        jnp.maximum(num_tokens - 1, 0),
    )
    if is_mimo:
        if j_mimo_x is None:
            raise ValueError("j_mimo_x is required when is_mimo=True.")
        X_last = (
            v[last_token_indices][:, :, None, :].astype(jnp.float32)
            * j_mimo_x[None, ...].astype(jnp.float32)
        ).astype(v.dtype)
    else:
        X_last = v[last_token_indices]
    updated_aux_state = _update_aux_state(
        aux_state,
        X_last,
        k_rot[last_token_indices],
        angle_cumsum[last_token_indices],
        compact_slots,
        compact_valid_slot,
        meta.num_nonempty_seqs,
        num_heads=num_heads,
        dim_x_aux=dim_x_aux,
        dim_k_aux=dim_k_aux,
    )

    gate_for_norm = None if is_mimo else z_raw
    if apply_rms_norm:
        Y_out = jax_gated_rms_norm(
            x=Y_final,
            gate=gate_for_norm,
            weight=j_norm_weight,
            eps=rms_norm_eps,
            n_groups=n_groups,
        )
    else:
        Y_out = Y_final.astype(output_dtype)

    return updated_aux_state, updated_recurrent_state, Y_out


def run_jax_mamba_mixer3(
    j_projected_states: jax.Array,
    aux_state: jax.Array,
    recurrent_state: jax.Array,
    j_B_norm_weight: jax.Array,
    j_C_norm_weight: jax.Array,
    j_B_bias: jax.Array,
    j_C_bias: jax.Array,
    j_D: jax.Array,
    j_dt_bias: jax.Array,
    j_norm_weight: jax.Array | None,
    j_mimo_x: jax.Array | None,
    j_mimo_o: jax.Array | None,
    j_mimo_z: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    num_rope_angles: int,
    chunk_size: int = TPU_SSD3_BLOCK_LEN,
    is_mimo: bool = False,
    mimo_rank: int = 1,
    A_floor: float = 1e-4,
    rms_norm_eps: float = 1e-5,
    apply_rms_norm: bool = True,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run Mamba-3 mixer over the worker's single-device TPU mesh."""
    local_fn = functools.partial(
        run_jax_mamba_mixer3_local,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        num_rope_angles=num_rope_angles,
        chunk_size=chunk_size,
        is_mimo=is_mimo,
        mimo_rank=mimo_rank,
        A_floor=A_floor,
        rms_norm_eps=rms_norm_eps,
        apply_rms_norm=apply_rms_norm,
        interpret=interpret,
    )
    return run_replicated_shard_map(
        local_fn,
        mesh,
        j_projected_states,
        aux_state,
        recurrent_state,
        j_B_norm_weight,
        j_C_norm_weight,
        j_B_bias,
        j_C_bias,
        j_D,
        j_dt_bias,
        j_norm_weight,
        j_mimo_x,
        j_mimo_o,
        j_mimo_z,
        state_indices,
        query_start_loc,
        distribution,
        seq_lens,
    )
