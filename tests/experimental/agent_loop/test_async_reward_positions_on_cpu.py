# Copyright 2026 Individual Contributor: lumen183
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

import asyncio
from types import SimpleNamespace

import pytest
import torch

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker


class PositionProcessor:
    def get_rope_index(self, input_ids, attention_mask, **kwargs):
        positions = torch.arange(input_ids.size(1)).reshape(1, 1, -1)
        return positions + torch.arange(1, 4).reshape(3, 1, 1), None


def make_output(length):
    return AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=list(range(1, length - 1)),
        response_mask=[1] * (length - 2),
        metrics=AgentLoopMetrics(),
    )


@pytest.mark.parametrize("lengths", [(5, 7), (7, 5), (5, 5)])
@pytest.mark.parametrize("multichannel", [True, False])
def test_variable_length_score_positions(lengths, multichannel):
    captured = []

    async def score(batch):
        captured.append(batch.batch)
        return {"reward_score": 1.0, "reward_extra_info": {}}

    worker = object.__new__(AgentLoopWorker)
    worker.processor = PositionProcessor() if multichannel else None
    worker.mm_processor_kwargs = {}
    worker._compute_multi_modal_inputs = lambda output, ids: {}
    worker.reward_loop_worker_handles = [SimpleNamespace(compute_score=SimpleNamespace(remote=score))]
    outputs = [make_output(length) for length in lengths]
    asyncio.run(worker._compute_score(outputs, {}))
    (batch,) = captured
    expected = torch.zeros((len(lengths), 4, max(lengths)), dtype=torch.long)
    for index, length in enumerate(lengths):
        for channel in range(4):
            expected[index, channel, :length] = torch.arange(length) + channel
    torch.testing.assert_close(batch["position_ids"], expected if multichannel else expected[:, 0])
    assert outputs[-1].reward_score == 1.0
