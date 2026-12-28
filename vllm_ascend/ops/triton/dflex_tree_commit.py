# SPDX-License-Identifier: Apache-2.0
"""Two-phase copies of displaced DFlex rows across paged KV caches."""

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON, tl, triton


# Unbinding a five-dimensional K/V allocation can leave a four-dimensional
# cache view with the parent storage's plain NCDHW format.
_PLAIN_CACHE_FORMATS = (torch_npu.Format.ND, torch_npu.Format.NCHW, torch_npu.Format.NCDHW)


@triton.jit(do_not_specialize=["begin", "context", "padded", "columns", "stride"])
def _stage_tree_mask(mask, visible, begin, context, padded, columns, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offset = tl.arange(0, BLOCK)
    pos = begin + offset
    local = pos - context
    valid = (local >= 0) & (local < columns)
    allowed = tl.load(visible + row * columns + local, valid, other=0)
    blocked = (local >= 0) & (pos < padded) & (allowed == 0)
    tl.store(mask + row * stride + pos, blocked, pos < stride)


def stage_tree_mask(mask, visible, context, padded, previous):
    """Rewrite the union of the last and next dirty columns, including page padding."""
    if not HAS_TRITON:
        return False
    left, right = previous or (context, padded)
    start = min(left, context) // 32 * 32
    if max(right, padded) - start > 512:
        return False
    _stage_tree_mask[(visible.shape[0],)](
        mask, visible, start, context, padded, visible.shape[1], mask.stride(-2), BLOCK=512,
    )
    return True


@triton.jit
def _select_path(winners, parents, visible, tokens, positions, source, new_ids, new_pos,
                 ROWS: tl.constexpr, BLOCK: tl.constexpr, VOCAB: tl.constexpr):
    # A row belongs to the greedy path iff every incoming edge on its
    # ancestry matches its own parent's target argmax. Siblings are unique.
    i = tl.arange(0, BLOCK)
    valid = i < ROWS
    parent = tl.load(parents + i, valid, other=0).to(tl.int32)
    choice = tl.load(winners + parent, valid, other=0).to(tl.int32)
    ids = tl.load(tokens + i, valid, other=0).to(tl.int32)
    pos = tl.load(positions + i, valid, other=0)
    start = tl.load(positions)
    depth = (pos - start).to(tl.int32)
    mismatch = (i != 0) & (choice != ids)
    ancestor = tl.load(visible + i[:, None] * ROWS + i[None, :],
                       valid[:, None] & valid[None, :], other=0)
    bad = tl.sum(((ancestor != 0) & mismatch[None, :]).to(tl.int32), axis=1)
    keep = valid & (bad == 0)
    length = tl.sum(keep.to(tl.int32), axis=0)
    on_path = keep[:, None] & (depth[:, None] == i[None, :])
    rows = tl.max(tl.where(on_path, i[:, None], 0), axis=0)
    src = tl.where(i < length, rows, i)
    final = tl.max(tl.where(keep, i, 0), axis=0)
    bonus = tl.load(winners + final).to(tl.int32)
    # The first unused packed row may coincidentally contain the bonus.
    # The sampler must see a mismatch there. It supplies the real token.
    picked = tl.gather(ids, src, axis=0)
    tl.store(source + i, src, valid)
    tl.store(new_ids + i, tl.where(i == length, (bonus + 1) % VOCAB, picked), valid)
    tl.store(new_pos + i, tl.where(i < length, start + i, pos), valid)


def select_path(winners, parents, visible, tokens, positions, vocab):
    """Build a gather index and sampler inputs without a device-to-host read."""
    rows = winners.numel()
    source = torch.empty_like(winners)
    ids = torch.empty_like(tokens)
    pos = torch.empty_like(positions)
    _select_path[(1,)](
        winners, parents, visible, tokens, positions, source, ids, pos,
        ROWS=rows, BLOCK=triton.next_power_of_2(rows), VOCAB=vocab,
    )
    return source, ids, pos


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


def _prepare(layers, device):
    groups = {}
    for key, value, slots in layers:
        if slots.device != device or slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64):
            return None
        for cache in (key, value):
            if (
                cache.device != device
                or cache.ndim != 4
                or cache.dtype not in (torch.bfloat16, torch.float16)
                or cache.stride(-1) != 1
                or cache.shape[-1] % 16
                or cache.data_ptr() % 32
                or any(stride % 16 for stride in cache.stride()[:3])
                or torch_npu.get_npu_format(cache) not in _PLAIN_CACHE_FORMATS
            ):
                return None
            signature = (slots.data_ptr(), slots.stride(0), slots.dtype, cache.shape, cache.stride(), cache.dtype)
            groups.setdefault(signature, (slots, []))[1].append(cache)

    plan = []
    for slots, caches in groups.values():
        cache = caches[0]
        pages, page_size, heads, head_dim = cache.shape
        width = heads * head_dim
        tile = min(1024, triton.next_power_of_2(width))
        pointers = torch.tensor([t.data_ptr() for t in caches], dtype=torch.int64, device=device)
        layout = (slots.stride(0), page_size, pages, *cache.stride()[:3], head_dim, width, tile)
        plan.append((slots, caches, pointers, layout))
    return plan


def try_commit_tree_kv(layers, dest, source, graph_plan=None):
    """Only a captured graph owns stable layer allocations and a stable slot buffer."""
    if not source.numel():
        return True
    if not HAS_TRITON or dest.device != source.device or not (dest.is_contiguous() and source.is_contiguous()):
        return False
    if graph_plan:
        plan = graph_plan
    else:
        plan = _prepare(layers, dest.device)
        if plan is None:
            return False
        if graph_plan is not None:
            graph_plan.extend(plan)
    pending = []
    for slots, caches, pointers, layout in plan:
        width, tile = layout[-2:]
        grid = (len(caches), source.numel(), triton.cdiv(width, tile))
        scratch = caches[0].new_empty((len(caches), source.numel(), width))
        _copy_rows[grid](pointers, slots, source, scratch, *layout, GATHER=True)
        pending.append((grid, pointers, slots, scratch, layout))

    # Launch order on the worker stream is the barrier between all reads and
    # any writes. A barrier inside a single program cannot order other programs.
    for grid, pointers, slots, scratch, layout in pending:
        _copy_rows[grid](pointers, slots, dest, scratch, *layout, GATHER=False)
    return True
