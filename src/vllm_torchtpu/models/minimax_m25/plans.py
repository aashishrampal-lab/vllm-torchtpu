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
"""The parallel plans this model is validated on, as plain data.

Each plan equals `validation/plan_snapshots/<plan>.json` (checked by
`tests/models/minimax_m25`), so a change to a served layout shows up in review
as a snapshot diff.
"""

PLANS = {
    "tp4_dp2_ep8": {
        "accelerator": "tpu7x",
        "topology": "2x2x1",
        "tp": 4,
        "dp": 2,
        "ep": 8,
        "pp": 1,
        "enable_expert_parallel": True,
        "kv_cache_dtype": "fp8",
        "quantization": "fp8",
        "variant": "default",
    }
}
