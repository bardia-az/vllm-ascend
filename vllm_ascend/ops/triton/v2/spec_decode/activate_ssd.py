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
