# MiniMax-M2 / M2.5 (`minimax_m25`)

TPU model directory for
[`MiniMaxAI/MiniMax-M2.5`](https://huggingface.co/MiniMaxAI/MiniMax-M2.5)
(`MiniMaxM2ForCausalLM`, `model_type: minimax_m2`): 62 decoder layers, GQA
attention (48 query / 8 KV heads of 128) with RMSNorm over all Q and all K
heads and partial RoPE (64 of 128 dims), and a 256-expert top-8 MoE with
sigmoid scores and a selection bias. The checkpoint is FP8 with 128x128 block
scales; its MTP modules are not loaded.

- **Support tier**: `Experimental`

## Directory Layout

- `model.py`: the model. It follows upstream vLLM's `minimax_m2.py` layer by
  layer and keeps its parameter names; the Q/K norm is plain torch around a TP
  all-reduce instead of upstream's `minimax_qk_norm_fusion` op (Triton / CUDA).
  The MoE block, attention, linear layers and LM head are the stock vLLM layers.
- `variants.py`, `plans.py`: the supported variant and the parallel plans it
  is validated on, as plain data; each plan equals
  `validation/plan_snapshots/<plan>.json` (checked by `tests/models/minimax_m25`).
- `experimental/`: a sandbox nothing outside it imports. Its `profiles.py` and
  `variants.py` follow the experimental-plan contract
  (`tests/models/test_experimental_contract.py`); nothing reads a profile at
  serve time yet.
- `kernels/`: model-owned kernels (none yet).

## Serving

The validated plan is `tp4_dp2_ep8` on one tpu7x 2x2x1 host:

    vllm serve MiniMaxAI/MiniMax-M2.5 --tensor-parallel-size 4 \
        --data-parallel-size 2 --enable-expert-parallel --kv-cache-dtype fp8 \
        --block-size 128 --max-model-len 131072

The chat template always opens a `<think>` block.
