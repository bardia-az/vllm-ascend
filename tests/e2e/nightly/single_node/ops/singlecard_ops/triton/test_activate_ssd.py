# SPDX-License-Identifier: Apache-2.0
"""Compare fused SSD graph input activation to the individual reference copies."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.v2.spec_decode.activate_ssd import activate_ssd
from vllm_ascend.worker.v2.input_batch import AscendInputBuffers


@pytest.mark.skipif(not HAS_TRITON, reason="requires Ascend Triton")
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("width", range(1, 16))
def test_activate_ssd(groups, width):
    device = torch.device("npu:0")
    ids = torch.arange(6 * 16, dtype=torch.int64).reshape(6, 16) + 128000
    slots = torch.arange(groups * 31, dtype=torch.int32).reshape(groups, 31) * 17 + 5
    device_ids, device_slots = ids.to(device), slots.to(device)
    buffers = AscendInputBuffers(1, 32, device)
    live_slots = torch.full((groups, 32), -1, dtype=torch.int32, device=device)
    q = width + 1
    for row, offset in ((0, 0), (2, 7), (5, 15)):
        position = 121 + offset
        activate_ssd(device_ids, device_slots, buffers, live_slots, row, offset, position, q)
        expected_ids = torch.zeros(32, dtype=torch.int32)
        expected_ids[:q] = ids[row, :q]
        expected_positions = torch.zeros(32, dtype=torch.int64)
        expected_positions[:q] = torch.arange(position, position + q)
        expected_slots = torch.full((groups, 32), -1, dtype=torch.int32)
        expected_slots[:, :q] = slots[:, offset : offset + q]
        assert torch.equal(buffers.input_ids.cpu(), expected_ids)
        assert torch.equal(buffers.positions.cpu(), expected_positions)
        assert buffers.query_start_loc.tolist() == [0, q, q]
        assert buffers.seq_lens.tolist() == [position + q]
        assert torch.equal(live_slots.cpu(), expected_slots)
