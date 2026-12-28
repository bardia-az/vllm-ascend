# SPDX-License-Identifier: Apache-2.0
"""Construct candidate trees between the parallel and causal DFlex passes."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["stop0", "stop1", "stop2", "stop3"])
def _frontier(
    predictions, ids, depths, parents, visible, stop0, stop1, stop2, stop3,
    FILTER: tl.constexpr,
    WIDTH: tl.constexpr, K: tl.constexpr, NODES: tl.constexpr, KEEP: tl.constexpr,
    ROWS: tl.constexpr, HISTORY: tl.constexpr, BLOCK: tl.constexpr, TABLE: tl.constexpr,
):
    # Each lane owns one possible parent. Only its best unused child
    # competes with other prefixes. Break ties by creation order.
    future = tl.program_id(0)
    start = future * (NODES + 1)
    col = tl.arange(0, BLOCK)
    base = tl.load(depths + start).to(tl.int32)
    prob = tl.where(col == 0, 1.0, -1.0)
    level = tl.full((BLOCK,), 0, tl.int32)
    rank = tl.full((BLOCK,), 0, tl.int32)
    path = tl.full((BLOCK,), 1, tl.int32)
    token = tl.full((BLOCK,), 0, tl.int32)
    parent = tl.full((BLOCK,), 0, tl.int32)
    table = predictions + future * WIDTH * K * 2
    offsets = tl.arange(0, TABLE)
    values = tl.load(table + offsets, offsets < WIDTH * K * 2, other=0.0)
    if FILTER:
        # For each marginal rank compute the next permitted sibling.
        slot = offsets % (K * 2)
        begin = offsets - slot
        for j in tl.static_range(4):
            inside = (slot < K) & (begin < WIDTH * K * 2)
            examined = tl.gather(values, tl.where(inside, begin + slot + K, 0), axis=0)
            skip = (
                (examined == stop0) | (examined == stop1) | (examined == stop2) | (examined == stop3)
            )
            slot = tl.where((slot < K) & skip, slot + 1, slot)
    for i in range(1, NODES + 1):
        valid = (prob >= 0.0) & (rank < K) & (level < WIDTH)
        off = level * (2 * K) + rank
        if FILTER:
            usable = tl.gather(slot, tl.where(valid, off, 0), axis=0)
            valid = valid & (usable < K)
            off = level * (2 * K) + usable
        p = tl.gather(values, tl.where(valid, off, 0), axis=0)
        mass = tl.where(valid, prob * p, -1.0)
        winner = tl.argmax(mass, axis=0)
        if KEEP > 0:
            winner = tl.where(i <= KEEP, i - 1, winner)
        selected = col == winner
        score = tl.max(tl.where(selected, mass, 0.0), axis=0)
        depth = 1 + tl.max(tl.where(selected, level, 0), axis=0)
        mask = tl.max(tl.where(selected, path, 0), axis=0) | (1 << i)
        candidate = tl.gather(values, tl.where(valid, off + K, 0), axis=0)
        picked = tl.max(tl.where(selected, candidate, 0.0), axis=0).to(tl.int32)
        created = col == i
        token = tl.where(created, picked, token)
        parent = tl.where(created, winner, parent)
        level = tl.where(created, depth, level)
        if FILTER:
            rank = tl.where(selected, usable + 1, rank)
        else:
            rank = tl.where(selected, rank + 1, rank)
        prob = tl.where(created, score, prob)
        path = tl.where(created, mask, path)

    row = start + col
    active = (col > 0) & (col <= NODES)
    tl.store(ids + row, token, active)
    tl.store(parents + row, parent + start, active)
    tl.store(depths + row, level + base, active)
    # The host already supplied the history columns for each future.
    dest = visible + row[:, None] * (HISTORY + ROWS) + HISTORY + start + col[None, :]
    valid_pair = (col[:, None] <= NODES) & (col[None, :] <= NODES)
    tl.store(dest, ((path[:, None] >> col[None, :]) & 1) != 0, valid_pair)


def build_frontier(predictions, data, count, history, nodes, protect, width, stops=()):
    """Replace the local chain columns and header in a packed secondary bank."""
    k = predictions.shape[1] // 2
    rows = predictions.shape[0] // width * (nodes + 1)
    split = 8 * (1 + 3 * rows)
    assert 0 < count <= predictions.shape[0] // width
    assert predictions.is_contiguous() and predictions.shape[1] == 2 * k
    choices = k - len(stops)
    assert len(stops) <= 4 and choices >= 2
    assert 0 < nodes <= 30 and nodes <= sum(choices**i for i in range(1, width + 1))
    ids, depths, parents = data[8:split].view(torch.long).view(3, rows).unbind()
    exclude = list(stops) + [-1] * (4 - len(stops))
    _frontier[(count,)](
        predictions, ids, depths, parents, data[split:], *exclude, FILTER=bool(stops),
        WIDTH=width, K=k, NODES=nodes, KEEP=min(nodes, protect, width),
        ROWS=rows, HISTORY=history, BLOCK=triton.next_power_of_2(nodes + 1),
        TABLE=triton.next_power_of_2(width * k * 2),
    )
