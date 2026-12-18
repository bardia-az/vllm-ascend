# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.ops.triton import dflex_tree_commit
from vllm_ascend.worker.v2.spec_decode.dflash.tree_attention import TreeAttention, page_view


@pytest.mark.parametrize("heads, head_dim, dtype", [(8, 128, torch.bfloat16), (9, 128, torch.float16)])
def test_cross_layer_commit(heads, head_dim, dtype):
    # Moves 15 -> 14 and 16 -> 15 overlap and cross a page boundary.
    slots = torch.tensor([21, 14, 15, 16, 30, 0, 63, 53, 65], dtype=torch.int32)
    # A second attention group uses a different physical mapping and stride.
    other_slots = torch.stack((slots, 79 - slots), dim=1).to(device="npu", dtype=torch.int64)[:, 1]
    slots = slots.to("npu")
    source = torch.tensor([2, 3, 4, 8], device="npu")
    dest = torch.tensor([1, 2, 3, 6], device="npu")
    runner = TreeAttention([], write_target=True)
    expected = []
    rng = torch.Generator().manual_seed(27)
    for i, mapping in enumerate((slots, slots.view(-1), other_slots)):
        for head_major in (False, True):
            shape = (2, 5, heads, 16, head_dim) if head_major else (2, 5, 16, heads, head_dim)
            storage = torch.randn(shape, generator=rng).to(dtype).to("npu")
            key, value = (page_view(cache, head_major) for cache in storage)
            runner.target_layers[i, head_major] = (key, value, mapping)
            for cache in (key, value):
                before = cache.cpu()
                after = before.clone()
                for d, s in zip(mapping[dest].tolist(), mapping[source].tolist()):
                    after[d // 16, d % 16] = before[s // 16, s % 16]
                expected.append((cache, after))

    def unexpected_fallback(*_):
        layouts = {
            (cache.device, cache.dtype, cache.shape, cache.stride(), torch_npu.get_npu_format(cache),
             cache.data_ptr() % 32, mapping.dtype, mapping.stride())
            for key, value, mapping in runner.target_layers.values()
            for cache in (key, value)
        }
        pytest.fail(f"Cross-layer commit fell back for cache layouts {layouts}")

    with patch.object(runner, "_commit_eager", side_effect=unexpected_fallback):
        runner.commit(dest, source)
    for cache, reference in expected:
        torch.testing.assert_close(cache.cpu(), reference, rtol=0, atol=0)


def test_unsupported_cache_uses_eager_without_a_partial_move():
    slots = torch.arange(8, device="npu", dtype=torch.int32)
    runner = TreeAttention([], write_target=True)
    for layer, dtype in enumerate((torch.float16, torch.float32)):
        kv = torch.arange(2 * 8 * 32).reshape(2, 2, 4, 1, 32).to(dtype).to("npu")
        runner.target_layers[layer] = (*kv.unbind(0), slots)
    dest = torch.tensor([0, 1], device="npu")
    source = torch.tensor([1, 2], device="npu")
    with patch.object(dflex_tree_commit, "_copy_rows") as kernel:
        runner.commit(dest, source)
        kernel.__getitem__.assert_not_called()
    for key, _, _ in runner.target_layers.values():
        torch.testing.assert_close(key[0, :2].cpu().flatten().float(), torch.arange(32, 96).float())
