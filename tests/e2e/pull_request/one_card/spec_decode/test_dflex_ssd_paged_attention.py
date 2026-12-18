# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
from vllm_ascend.worker.v2.spec_decode.dflash.tree_attention import attend_paged_branch


@pytest.mark.parametrize("head_major", [False, True])
@pytest.mark.parametrize("length,rows,ar_rows", [(0, 16, 0), (1, 16, 0), (128, 90, 16), (257, 180, 16)])
def test_dflex_ssd_paged_attention(head_major, length, rows, ar_rows):
    """Compare direct page reads and masked branch rows against one dense softmax."""
    generator = torch.Generator().manual_seed(29)
    heads, kv_heads, dim, page_size = 4, 2, 128, 128

    def tensor(*shape):
        return torch.randn(shape, generator=generator).bfloat16()

    query = tensor(rows, heads, dim)
    table = torch.tensor([[2, 0, 3]], dtype=torch.int32)[:, : (length + page_size - 1) // page_size]
    pages = [tensor(4, page_size, kv_heads, dim) for _ in range(2)]
    tails = [tensor(ar_rows + rows, kv_heads, dim) for _ in range(2)]
    index = torch.arange(rows)
    visible = (index[:, None] >= index) & (index[:, None] // 15 == index // 15)
    mask = torch.cat((torch.arange(ar_rows)[None, :] <= (index % 16)[:, None], visible), 1) if ar_rows else None
    local_mask = mask if mask is not None else (index[:, None] >= index)
    allowed = torch.cat((torch.ones(rows, length, dtype=torch.bool), local_mask), dim=1)
    dense = []
    for cache, tail in zip(pages, tails):
        prefix = cache.index_select(0, table[0].long()).flatten(0, 1)[:length]
        dense.append(torch.cat((prefix, tail)).float().repeat_interleave(heads // kv_heads, dim=1))
    scores = torch.einsum("qhd,khd->qhk", query.float(), dense[0]) * dim**-0.5
    reference = torch.einsum("qhk,khd->qhd", scores.masked_fill(~allowed[:, None, :], -torch.inf).softmax(-1), dense[1])

    impl = SimpleNamespace(num_heads=heads, num_kv_heads=kv_heads, scale=dim**-0.5, use_bnsd_kv_cache=head_major)
    impl._get_kv_cache_view = AscendAttentionBackendImpl._get_kv_cache_view.__get__(impl)
    device_pages = [(x.transpose(1, 2).contiguous() if head_major else x).to("npu") for x in pages]
    tail_parts = [list(x.to("npu").split([ar_rows, rows])) if ar_rows else [x.to("npu")] for x in tails]
    actual = attend_paged_branch(
        impl, query.to("npu"), *device_pages, table.to("npu"), length, *tail_parts,
        mask.to("npu") if mask is not None else None,
    )
    torch.testing.assert_close(actual.cpu().float(), reference, rtol=0.02, atol=0.008)
