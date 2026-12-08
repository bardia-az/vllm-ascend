# SPDX-License-Identifier: Apache-2.0
"""Eager attention for ragged DFlex trees on top of verified paged context."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class TreeSegment:
    request: int
    start: int
    end: int
    context: int
    # Columns after the committed context are cached AR rows, then fresh rows.
    visible: torch.Tensor | None = None
    cached_rows: list[int] | slice = field(default_factory=list)


def ancestor_mask(tree, rows, columns, device):
    column_index = {node: i for i, node in enumerate(columns)}
    mask = [[False] * len(columns) for _ in rows]
    for i, node in enumerate(rows):
        for parent in tree.path(node):
            mask[i][column_index[parent]] = True
    return torch.tensor(mask, dtype=torch.bool, device=device)


def page_view(cache, head_major):
    return cache.transpose(1, 2) if head_major else cache


class TreeAttention:
    """Explicit ancestor mask, with optional read-only K/V from the causal AR pass."""

    def __init__(self, segments, *, write_target=False, capture_ar=False, ar_cache=None, context_kv=None):
        self.segments = segments
        self.write_target = write_target
        self.capture_ar = capture_ar
        self.ar_cache = ar_cache or {}
        self.context_kv = context_kv
        self.saved = {}
        self.target_layers = {}

    def forward(self, impl, layer, query, key, value, kv_cache, metadata, output):
        key_cache, value_cache = (page_view(x, impl.use_bnsd_kv_cache) for x in kv_cache)
        if key_cache.ndim != 4 or key_cache.dtype != key.dtype:
            raise ValueError("DFlex trees require unquantized four-dimensional paged KV")
        name = layer.layer_name
        if self.write_target:
            impl.reshape_and_cache(query, key, value, kv_cache, metadata, output)
            self.target_layers[name] = (key_cache, value_cache, metadata.slot_mapping)
        if self.capture_ar:
            self.saved[name] = (key, value)
        for seg in self.segments:
            start, end = seg.start, seg.end
            size = key_cache.shape[1]
            n = seg.context
            if self.context_kv is None:
                blocks = metadata.block_tables[seg.request, : (n + size - 1) // size].long()
                prefix_k = key_cache.index_select(0, blocks).flatten(0, 1)[:n]
                prefix_v = value_cache.index_select(0, blocks).flatten(0, 1)[:n]
            else:
                prefix_k, prefix_v = self.context_kv[name]
            keys, values = [prefix_k], [prefix_v]
            if seg.cached_rows:
                ar_k, ar_v = self.ar_cache[name]
                keys.append(ar_k[seg.cached_rows])
                values.append(ar_v[seg.cached_rows])
            keys.append(key[start:end])
            values.append(value[start:end])
            k = torch.cat(keys).transpose(0, 1)
            v = torch.cat(values).transpose(0, 1)
            q = query[start:end].transpose(0, 1)
            # Bound temporary attention scores even when a decode shares a batch
            # with a long prefill. GQA groups broadcast the KV head dimension.
            q = q.reshape(impl.num_kv_heads, impl.num_queries_per_kv, end - start, impl.head_size)
            for offset in range(0, end - start, 128):
                length = min(128, end - start - offset)
                if seg.visible is None:
                    rows = torch.arange(offset, offset + length, device=q.device)
                    mask = torch.arange(k.shape[1], device=q.device) <= n + rows[:, None]
                else:
                    mask = F.pad(seg.visible[offset : offset + length], (n, 0), value=True)
                # Preserve the absolute RoPE of each row. The attention mask alone
                # defines tree ancestry; storage order can differ from logical depth.
                out = F.scaled_dot_product_attention(
                    q[:, :, offset : offset + length],
                    k[:, None],
                    v[:, None],
                    attn_mask=mask,
                    scale=impl.scale,
                )
                output[start + offset : start + offset + length].copy_(
                    out.reshape(impl.num_heads, length, impl.head_size)
                    .transpose(0, 1)
                    .reshape_as(output[start + offset : start + offset + length])
                )
        return output

    def commit(self, dest, source):
        """Gather first so overlapping copies of a winning path are safe."""
        for key, value, slots in self.target_layers.values():
            src, dst = slots[source].long(), slots[dest].long()
            size = key.shape[1]
            for cache in (key, value):
                cache[dst // size, dst % size] = cache[src // size, src % size]
