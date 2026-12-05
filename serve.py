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

"""Serve entry point for the PLE harness.

Thin wrapper only: the protocol lives in ``ple_bridge`` and the agent loop
in ``harness``. The evaluator starts this file with ``$PORT`` set and
expects the WebSocket to accept a connection within 120 seconds.
"""

import harness
import ple_bridge

if __name__ == "__main__":
    ple_bridge.run(harness.solve)
