# SPDX-License-Identifier: Apache-2.0
"""Activate one validated split SSD candidate in the graph's fixed buffers."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["row", "offset", "position", "q"])
def _activate_ssd_kernel(
    ids,
    slots,
    input_ids,
    positions,
    query_start_loc,
    seq_lens,
    slot_mappings,
    row,
    offset,
    position,
    q,
    ID_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    valid = i < q
    tokens = tl.load(ids + row * ID_STRIDE + i, valid, other=0)
    tl.store(input_ids + i, tokens, valid)
    tl.store(positions + i, position + i, valid)
    # FIA requires an extra boundary even for an unpadded single request.
    tl.store(query_start_loc + i, tl.where(i == 0, 0, q), i < 3)
    tl.store(seq_lens, position + q)
    for group in tl.static_range(GROUPS):
        slot = tl.load(slots + group * SLOT_STRIDE + offset + i, valid, other=0)
        tl.store(slot_mappings + group * OUTPUT_STRIDE + i, slot, valid)


def activate_ssd(ids, slots, buffers, slot_mappings, row, offset, position, q):
    _activate_ssd_kernel[(1,)](
        ids,
        slots,
        buffers.input_ids,
        buffers.positions,
        buffers.query_start_loc,
        buffers.seq_lens,
        slot_mappings,
        row,
        offset,
        position,
        q,
        ID_STRIDE=ids.stride(0),
        SLOT_STRIDE=slots.stride(0),
        OUTPUT_STRIDE=slot_mappings.stride(0),
        GROUPS=slots.shape[0],
        BLOCK=triton.next_power_of_2(max(3, ids.shape[1])),
    )


@triton.jit(do_not_specialize=["position", "q", "num_ids", "num_blocks", "anchor"])
def _activate_repair_kernel(
    ids, input_ids, positions, query_start_loc, seq_lens, slot_mappings, table, gathered,
    position, q, num_ids, num_blocks, anchor,
    PAGE: tl.constexpr, TABLE_SIZE: tl.constexpr, BLOCK: tl.constexpr,
):
    # Physical rows follow the packed order. The verifier replaces the
    # positions with actual RoPE depths once the tree is available.
    i = tl.arange(0, BLOCK)
    pos = position + i
    token = tl.load(ids + i, i < num_ids, other=0)
    token = tl.where((i == 0) & (num_ids == 0), anchor, token)
    page = tl.load(table + pos // PAGE, i < q, other=0)
    tl.store(input_ids + i, token, i < q)
    tl.store(positions + i, pos, i < q)
    tl.store(query_start_loc + i, tl.where(i == 0, 0, q), i < 3)
    tl.store(seq_lens, position + q)
    tl.store(slot_mappings + i, page * PAGE + pos % PAGE, i < q)
    blocks = tl.load(table + i, i < num_blocks, other=0)
    tl.store(gathered + i, blocks, i < TABLE_SIZE)


def activate_repair(ids, buffers, tables, position, q, num_blocks, *, anchor=None):
    if anchor is not None:
        # Deferred trees need just a scalar. The remaining lanes are
        # overwritten before verification, after the ordered worker reply.
        num_ids = 0
        ids = buffers.input_ids
    else:
        anchor = 0
        num_ids = ids.numel()
    table = tables.block_tables[0].gpu
    gathered = tables.input_block_tables[0]
    _activate_repair_kernel[(1,)](
        ids, buffers.input_ids, buffers.positions, buffers.query_start_loc, buffers.seq_lens,
        tables.slot_mappings, table, gathered, position, q, num_ids, num_blocks, anchor,
        PAGE=tables.kernel_block_sizes[0], TABLE_SIZE=table.shape[1],
        BLOCK=triton.next_power_of_2(max(table.shape[1], 128)),
    )
