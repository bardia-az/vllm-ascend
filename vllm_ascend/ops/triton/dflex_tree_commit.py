# SPDX-License-Identifier: Apache-2.0
"""Two-phase copies of displaced DFlex rows across paged KV caches."""

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON, tl, triton


# Unbinding a five-dimensional K/V allocation can leave a four-dimensional
# cache view with the parent storage's plain NCDHW format.
_PLAIN_CACHE_FORMATS = (torch_npu.Format.ND, torch_npu.Format.NCHW, torch_npu.Format.NCDHW)


@triton.jit
def _copy_rows(
    caches, slots, rows, scratch,
    SLOT_STRIDE: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGES: tl.constexpr,
    PAGE_STRIDE: tl.constexpr, TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
    HEAD_DIM: tl.constexpr, ROW_WIDTH: tl.constexpr, TILE: tl.constexpr,
    GATHER: tl.constexpr,
):
    plane = tl.program_id(0)
    move = tl.program_id(1)
    col = tl.program_id(2) * TILE + tl.arange(0, TILE)
    row = tl.load(rows + move)
    slot = tl.load(slots + row * SLOT_STRIDE).to(tl.int64)
    base = tl.load(caches + plane).to(tl.pointer_type(scratch.dtype.element_ty))
    token = (slot // PAGE_SIZE) * PAGE_STRIDE + (slot % PAGE_SIZE) * TOKEN_STRIDE
    cache_row = base + token + (col // HEAD_DIM) * HEAD_STRIDE + col % HEAD_DIM
    tmp_row = scratch + (plane.to(tl.int64) * tl.num_programs(1) + move) * ROW_WIDTH + col
    valid = (col < ROW_WIDTH) & (slot >= 0) & (slot < PAGES * PAGE_SIZE)
    if GATHER:
        values = tl.load(cache_row, mask=valid, other=0)
        tl.store(tmp_row, values, mask=col < ROW_WIDTH)
    else:
        values = tl.load(tmp_row, mask=col < ROW_WIDTH, other=0)
        tl.store(cache_row, values, mask=valid)


def try_commit_tree_kv(layers, dest, source):
    """Return False before any writes if these caches require the eager copy."""
    if not source.numel():
        return True
    if not HAS_TRITON or dest.device != source.device or not (dest.is_contiguous() and source.is_contiguous()):
        return False

    # Metadata is rebuilt on moving rounds so the table always points to the
    # current worker's live tensors, even after a cache or slot map is replaced.
    groups = {}
    for key, value, slots in layers:
        if slots.device != dest.device or slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64):
            return False
        for cache in (key, value):
            if (
                cache.device != dest.device
                or cache.ndim != 4
                or cache.dtype not in (torch.bfloat16, torch.float16)
                or cache.stride(-1) != 1
                or cache.shape[-1] % 16
                or cache.data_ptr() % 32
                or any(stride % 16 for stride in cache.stride()[:3])
                or torch_npu.get_npu_format(cache) not in _PLAIN_CACHE_FORMATS
            ):
                return False
            signature = (slots.data_ptr(), slots.stride(0), slots.dtype, cache.shape, cache.stride(), cache.dtype)
            groups.setdefault(signature, (slots, []))[1].append(cache)

    pending = []
    for slots, caches in groups.values():
        cache = caches[0]
        pages, page_size, heads, head_dim = cache.shape
        width = heads * head_dim
        tile = min(1024, triton.next_power_of_2(width))
        grid = (len(caches), source.numel(), triton.cdiv(width, tile))
        pointers = torch.tensor([t.data_ptr() for t in caches], dtype=torch.int64, device=dest.device)
        scratch = cache.new_empty((len(caches), source.numel(), width))
        layout = (slots.stride(0), page_size, pages, *cache.stride()[:3], head_dim, width, tile)
        _copy_rows[grid](pointers, slots, source, scratch, *layout, GATHER=True)
        pending.append((grid, pointers, slots, scratch, layout))

    # Launch order on the worker stream is the barrier between all reads and
    # any writes. A barrier inside a single program cannot order other programs.
    for grid, pointers, slots, scratch, layout in pending:
        _copy_rows[grid](pointers, slots, dest, scratch, *layout, GATHER=False)
    return True
