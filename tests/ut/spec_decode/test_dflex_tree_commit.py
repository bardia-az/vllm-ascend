# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from vllm_ascend.worker.v2.spec_decode.dflash.tree_attention import TreeAttention, page_view


class TreeCommitTest(unittest.TestCase):
    def test_overlapping_moves_preserve_other_slots_across_layers_and_layouts(self):
        runner = TreeAttention([], write_target=True)
        slots = torch.tensor([6, 7, 0, 1, 2], dtype=torch.int32)
        source = torch.tensor([2, 3, 4])
        dest = torch.tensor([1, 2, 3])
        expected = []
        for i, mapping in enumerate((slots, slots.view(-1), slots.flip(0))):
            for head_major in (False, True):
                storage = torch.arange(2 * 4 * 2 * 3 * 4).reshape(2, 4, 2, 3, 4) + 1000 * i
                if head_major:
                    storage = storage.transpose(2, 3).contiguous()
                key, value = (page_view(cache, head_major) for cache in storage)
                runner.target_layers[i, head_major] = (key, value, mapping)
                for cache in (key, value):
                    before = cache.clone()
                    after = before.clone()
                    for d, s in zip(mapping[dest].tolist(), mapping[source].tolist()):
                        after[d // 2, d % 2] = before[s // 2, s % 2]
                    expected.append((cache, after))
        runner.commit(dest, source)
        for actual, reference in expected:
            torch.testing.assert_close(actual, reference)
