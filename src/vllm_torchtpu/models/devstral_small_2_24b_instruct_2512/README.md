# Devstral Small 2 (`devstral_small_2_24b_instruct_2512`)

TPU model directory for Mistral AI's
[Devstral Small 2 24B Instruct 2512](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512):
a 40-layer dense decoder (hidden 5120, 32 query heads and 8 KV heads of
dimension 128, SwiGLU MLP of width 32768, vocabulary 131072) with YaRN RoPE
and the Llama 4 attention-temperature scaling, shipped with FP8 weights
(per-tensor scales) and a Pixtral vision encoder.

- **Support tier**: `Experimental`
- **Supported**: the `default` variant ([variants.py](variants.py)), text only,
  on the plans in [plans.py](plans.py), each pinned by a snapshot under
  `validation/plan_snapshots/`.

## Serving

```bash
vllm serve mistralai/Devstral-Small-2-24B-Instruct-2512 \
    --tensor-parallel-size 8 --kv-cache-dtype fp8 --block-size 128 \
    --language-model-only \
    --tokenizer-mode mistral --config-format mistral --load-format mistral
```

- **Mistral format.** The checkpoint ships both formats. `params.json` gives
  `MistralForCausalLM` its `llama_4_scaling` (the query temperature
  `1 + 0.1 * log(1 + floor(pos / 8192))`). The Hugging Face `config.json`
  stores the same setting as `rope_parameters.llama_4_scaling_beta`, which
  `MistralForCausalLM` does not read, so the HF format would drop the scaling
  for positions past 8192. vLLM picks the Mistral format on its own when
  `consolidated*.safetensors` are present; the flags pin it, so a
  `--load-format dummy` boot, which has no weight files, resolves the same
  classes.
- **Text only.** `--language-model-only` skips the vision encoder; image inputs
  are outside what this directory validates.
- The FP8 linears run as vllm-torchtpu's `VllmFp8LinearMethodTPU`: the
  per-tensor checkpoint weights are requantized per output channel at load,
  and activations are quantized per token at run time (the checkpoint's static
  activation scales are not used).

## Directory layout

- `model.py`: the vLLM classes that serve the checkpoint (no TPU-specific
  layer is needed).
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plans.
- `experimental/`: a sandbox nothing outside it imports. Select a profile at
  launch with `--additional-config '{"model_plan": {"profile": "<name>"}}'`.
