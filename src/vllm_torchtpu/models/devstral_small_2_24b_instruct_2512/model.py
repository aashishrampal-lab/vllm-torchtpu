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
"""The model classes that serve Devstral Small 2 on TPU.

With `--config-format mistral`, vLLM reads the checkpoint's `params.json` and
resolves it to `PixtralForConditionalGeneration`, whose language model is
`MistralForCausalLM`: GQA attention with YaRN RoPE and the Llama 4
attention-temperature scaling (`llama_4_scaling`), a SwiGLU MLP and RMSNorm.
Its linear, attention and norm layers run on the TPU layers this package
registers; no Devstral-specific layer is needed.
"""

from vllm.model_executor.models.mistral import MistralForCausalLM
from vllm.model_executor.models.pixtral import PixtralForConditionalGeneration

__all__ = ["MistralForCausalLM", "PixtralForConditionalGeneration"]
