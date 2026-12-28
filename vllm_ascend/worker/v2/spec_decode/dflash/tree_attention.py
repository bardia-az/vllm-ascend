# SPDX-License-Identifier: Apache-2.0
"""Attention for DFlex trees on top of verified paged context."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class TreeSegment:
    request: int
    start: int
    end: int
    context: int | torch.Tensor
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


class _TreeLength:
    """Each graph task needs its own provider for the single ContextSource."""

    def __init__(self, columns):
        self.columns = columns

    def resolve(self, context):
        return {"actual_seq_lengths_kv": [context + self.columns]}


class PagedTreeMask:
    """A single request's logical KV mask, shared by every attention layer."""

    def __init__(self, rows, max_length, device, previous=0, *, page_replay=False, fused=False):
        self.rows = rows
        self.columns = previous + rows
        self.limit = max_length
        self.page_size = None if page_replay else 1
        self.fused = fused
        self.dirty = None
        self.last_update = None
        self.mask = torch.zeros((1, 1, rows, (max_length + 127) // 128 * 128), dtype=torch.bool, device=device)

    def stage(self, context, visible):
        # Graphs see a stable mask address. Clear the previous branch columns
        # before moving the tree, including when the new prefix is shorter.
        end = context + visible.shape[1]
        if context < 0 or end > self.limit or visible.shape != (self.rows, self.columns):
            raise ValueError("DFlex attention mask exceeds the logical KV range")
        padded = self.graph_context(context) + self.columns
        if self.fused:
            # Each graph owns a zero-initialized mask. Outside the union
            # of these two spans no bit could have changed on this replay.
            previous, self.dirty = self.dirty, (context, padded)
            if (
                self.mask.device.type == "npu"
                and visible.device == self.mask.device
                and visible.dtype == torch.bool
                and visible.is_contiguous()
            ):
                from vllm_ascend.ops.triton.dflex_tree_commit import stage_tree_mask

                if stage_tree_mask(self.mask, visible, context, padded, previous):
                    return
        self.mask.zero_()
        self.mask[0, 0, :, context:end].copy_(~visible)
        if padded > end:
            self.mask[0, 0, :, end:padded].fill_(True)

    def graph_context(self, context):
        """Round only within the last page already owned by this request."""
        page = self.page_size or 1
        end = context + self.columns
        return min(self.limit, (end + page - 1) // page * page) - self.columns

    def can_reuse(self, graph, context):
        if not self.page_size or self.page_size == 1:
            return False
        key = (id(graph), context)
        if self.last_update == key:
            return True
        # Other graph tasks may depend on more than the length. They must
        # always run the full update protocol.
        if graph.tasks and all(
            isinstance(task.provider, _TreeLength) and task.provider.columns == self.columns
            for task in graph.tasks
        ):
            self.last_update = key
        else:
            self.last_update = None
        return False

    @staticmethod
    def release_tasks(graph, update_stream):
        # Captured waits reset the external events at each replay, even
        # when every kernel's parameters are unchanged.
        with torch.npu.stream(update_stream):
            for task in graph.tasks:
                task.event.record(update_stream)

    def attend(self, impl, query, kv_cache, table, context, output):
        import torch_npu

        from vllm_ascend.compilation.updatable_graph import get_capture_resource, register_task

        key, value, page_size = impl._get_kv_cache_view(*kv_cache)
        # Paged TND only supports compressed causal masks here. BSND accepts
        # a dense mask in logical order, independent of the physical page IDs.
        replay = isinstance(context, torch.Tensor)
        if replay and self.page_size != 1:
            if self.page_size is not None and self.page_size != page_size:
                raise ValueError("DFlex graph layers must agree on the KV page size")
            self.page_size = page_size
        length = _TreeLength(self.columns)
        args = dict(
            query=query.unsqueeze(0), key=key, value=value, block_table=table, block_size=page_size,
            input_layout="BSND", actual_seq_lengths=[len(query)], num_heads=impl.num_heads,
            num_key_value_heads=impl.num_kv_heads, scale=impl.scale, atten_mask=self.mask, sparse_mode=0,
            **length.resolve(1 if replay else context),
        )
        if not replay:
            output.copy_(torch_npu.npu_fused_infer_attention_score(**args)[0][0])
            return
        workspace = get_capture_resource(
            ("dflex_masked", query.shape, key.shape, query.dtype),
            lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(**args),
        )
        lse = torch.empty(1, dtype=query.dtype, device=query.device)
        register_task(
            torch_npu.npu_fused_infer_attention_score.out,
            dict(**args, workspace=workspace, out=[output.unsqueeze(0), lse]),
            length,
        )


def attend_paged_branch(impl, query, key_cache, value_cache, block_table, length, keys, values, visible):
    """Merge attention over committed pages and over the visible private branch rows."""
    q = query.contiguous()
    key = torch.cat(keys) if len(keys) > 1 else keys[0].contiguous()
    value = torch.cat(values) if len(values) > 1 else values[0].contiguous()
    if visible is None:
        mask = torch.ones((len(q), len(key)), dtype=torch.bool, device=q.device).triu(1)
    else:
        mask = ~visible

    # Fixed-shape fusion attention supports the arbitrary tree mask. Its
    # max/sum statistics give the normalization mass of the private rows.
    # A device-resident position denotes the draft worker's captured path.
    # Keep mask generation on the capture stream, including during warmup.
    replay = isinstance(length, torch.Tensor)
    options = {"gen_mask_parallel": False, "sync": True} if replay else {}
    branch, maxima, sums, *_ = torch.ops.npu.npu_fusion_attention(
        q.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0), impl.num_heads, "BSND",
        atten_mask=mask, scale=impl.scale, keep_prob=1.0, **options,
    )
    branch = branch.squeeze(0)
    if not replay and not length:
        return branch

    k_pages, v_pages, page_size = impl._get_kv_cache_view(key_cache, value_cache)
    prefix_args = dict(
        block_table=block_table, block_size=page_size, input_layout="TND",
        actual_seq_lengths=[len(q)], num_heads=impl.num_heads,
        num_key_value_heads=impl.num_kv_heads, scale=impl.scale, sparse_mode=0, softmax_lse_flag=True,
    )
    if replay:
        from .ssd_graph import capture_prefix_attention

        prefix, prefix_lse = capture_prefix_attention(q, k_pages, v_pages, **prefix_args)
    else:
        prefix, prefix_lse = torch.ops.npu.npu_fused_infer_attention_score(
            q, k_pages, v_pages, actual_seq_lengths_kv=[length], **prefix_args
        )
    # BSND statistics have shape [batch, heads, rows, 8] with repeated lanes.
    branch_lse = (maxima[0, :, :, :1] + sums[0, :, :, :1].log()).transpose(0, 1)
    weight = torch.sigmoid(branch_lse - prefix_lse)
    return torch.lerp(prefix.to(weight.dtype), branch.to(weight.dtype), weight).to(q.dtype)


class TreeAttention:
    """Explicit ancestor mask, with optional read-only K/V from the causal AR pass."""

    def __init__(self, segments, *, write_target=False, capture_ar=False, ar_cache=None, block_tables=None):
        self.segments = segments
        self.write_target = write_target
        self.capture_ar = capture_ar
        self.ar_cache = ar_cache or {}
        self.block_tables = block_tables
        self.saved = {}
        self.target_layers = {}
        self.graph_plan = None
        self.paged_mask = None
        self.private_slots = None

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
            if self.paged_mask is not None:
                if self.private_slots is not None:
                    # The isolated worker owns its entire page table. Every
                    # pass overwrites its private suffix beyond the prefix.
                    from vllm_ascend.device.device_op import DeviceOperator

                    private = self.ar_cache.get(name)
                    if private is not None:
                        key = torch.cat((private[0], key))
                        value = torch.cat((private[1], value))
                    if len(key) != self.private_slots.numel():
                        raise RuntimeError("DFlex private attention slot mismatch")
                    DeviceOperator.reshape_and_cache(
                        key=key, value=value, key_cache=kv_cache[0], value_cache=kv_cache[1],
                        slot_mapping=self.private_slots, use_bnsd=impl.use_bnsd_kv_cache,
                    )
                self.paged_mask.attend(
                    impl, query[start:end], kv_cache, self.block_tables[name], n, output[start:end]
                )
                continue
            keys, values = [], []
            if seg.cached_rows:
                ar_k, ar_v = self.ar_cache[name]
                keys.append(ar_k[seg.cached_rows])
                values.append(ar_v[seg.cached_rows])
            keys.append(key[start:end])
            values.append(value[start:end])
            if self.block_tables is not None:
                block_table = self.block_tables[name]
                if isinstance(block_table, tuple):
                    block_table = block_table[seg.request]
                output[start:end].copy_(attend_paged_branch(
                    impl, query[start:end], *kv_cache, block_table, n, keys, values, seg.visible,
                ))
                continue
            blocks = metadata.block_tables[seg.request, : (n + size - 1) // size].long()
            keys.insert(0, key_cache.index_select(0, blocks).flatten(0, 1)[:n])
            values.insert(0, value_cache.index_select(0, blocks).flatten(0, 1)[:n])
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
        """Move accepted rows, gathering each source before writing any destination in that cache."""
        if not self.target_layers or not source.numel():
            return
        if dest.device.type == "npu":
            from vllm_ascend.ops.triton.dflex_tree_commit import try_commit_tree_kv

            if try_commit_tree_kv(self.target_layers.values(), dest, source, self.graph_plan):
                return
        self._commit_eager(dest, source)

    def _commit_eager(self, dest, source):
        rows = torch.stack((source, dest))
        slot_pairs = {}
        page_indices = {}
        for key, value, slots in self.target_layers.values():
            # Layers in the same attention group can have distinct views of
            # the same slot mapping. Separate mappings (or strides) stay independent.
            mapping = (slots.data_ptr(), slots.stride(0), slots.dtype)
            if mapping not in slot_pairs:
                slot_pairs[mapping] = slots[rows].long().unbind()
            src, dst = slot_pairs[mapping]
            for cache in (key, value):
                if cache.is_contiguous():
                    tokens = cache.view(-1, *cache.shape[2:])
                    tokens.index_copy_(0, dst, tokens.index_select(0, src))
                else:
                    # A head-major page has strided tokens. Flattening it
                    # would copy the entire cache and discard the write.
                    size = cache.shape[1]
                    layout = (mapping, size)
                    if layout not in page_indices:
                        page_indices[layout] = (src // size, src % size, dst // size, dst % size)
                    sp, so, dp, do = page_indices[layout]
                    cache[dp, do] = cache[sp, so]
