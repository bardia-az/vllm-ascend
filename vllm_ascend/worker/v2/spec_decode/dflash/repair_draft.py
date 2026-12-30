# SPDX-License-Identifier: Apache-2.0
"""Packed AR and refill passes in the private DFlex SSD process."""

import json
from array import array
from itertools import combinations_with_replacement
from pathlib import Path

import torch
from vllm.platforms import current_platform
from vllm.v1.spec_decode.dflex_repair import (
    DeferredCorrection,
    DeferredTail,
    Forest,
    Scores,
    chain,
    pack,
    parallel_tree,
    repair_fresh,
    successors,
    unpack_tree,
)

from .ssd_graph import _DraftStage
from .tree_attention import PagedTreeMask, TreeAttention, TreeSegment

# Extra excluded tokens covered by the captured shortlist. Longer stop
# lists use exact eager scoring for the whole round.
_CAPTURE_STOP_SLOTS = 4


def pack_inputs(layout, position):
    """One host transfer for positions, token IDs, parent rows and visibility."""
    size = len(layout.tokens)
    columns = layout.previous + size
    raw = bytearray(array("q", [position, *layout.tokens, *layout.depths, *layout.parents]).tobytes())
    offset = len(raw)
    raw.extend(bytes(columns * size))
    for i, visible in enumerate(layout.visible):
        for j in visible:
            raw[offset + i * columns + j] = 1
    return torch.frombuffer(raw, dtype=torch.uint8)


def pack_chains(tokens, prefixes, width, size, previous, mask):
    """Pack parallel placeholders directly without constructing temporary trees."""
    ids, depths, visible, parents, starts = [], [], [], [], []
    widths = [width] * len(tokens) if isinstance(width, int) else width
    for token, path, width in zip(tokens, prefixes, widths, strict=True):
        if width < 1:
            raise ValueError("Empty DFlex refill slot")
        if any(not 0 <= i < previous for i in path):
            raise ValueError("Invalid DFlex private history")
        start = len(ids)
        starts.append(start)
        ids.extend([token] + [mask] * (width - 1))
        depths.extend(range(len(path), len(path) + width))
        parents.append(start)
        parents.extend(range(start, start + width - 1))
        row = path
        for i in range(previous + start, previous + start + width):
            row = [*row, i]
            visible.append(row)
    if len(ids) > size:
        raise ValueError("Packed DFlex row budget exceeded")
    for i in range(len(ids), size):
        ids.append(0)
        depths.append(0)
        visible.append([previous + i])
        parents.append(i)
    return Forest(ids, depths, visible, parents, starts, previous)


def _spine_indices(futures, budget, width, device):
    """Precompute destinations after inserting a causal anchor before each chain."""
    indices = {}
    # Bound setup for larger configurations. Those use contiguous per-chain copies.
    if futures > 4 or width > 15:
        return indices
    for count in range(1, futures + 1):
        for lengths in combinations_with_replacement(range(1, width + 1), count):
            if sum(lengths) != min(budget, count * width):
                continue
            # Ranked masses and rank-order tie breaks give nonincreasing widths.
            widths = lengths[::-1]
            positions = []
            for i, n in enumerate(widths):
                start = len(positions) + i + 1
                positions.extend(range(start, start + n))
            indices[widths] = torch.tensor(positions, dtype=torch.long, device=device)
    return indices


def draft_vocabulary(path, limit, size, device):
    """Map the approximate private head to full token IDs in both directions."""
    tokens = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(tokens, list) or len(tokens) < limit:
        raise ValueError("Short draft vocabulary")
    tokens = tokens[:limit]
    if any(type(t) is not int or not 0 <= t < size for t in tokens) or len(set(tokens)) != limit:
        raise ValueError("Invalid draft vocabulary IDs")
    vocab = torch.tensor(tokens, dtype=torch.long, device="cpu")
    inverse = torch.full((size,), limit, dtype=torch.long, device="cpu")
    inverse[vocab] = torch.arange(limit, device="cpu")
    return vocab.to(device), inverse.to(device)


def score_table(logits, ids, parents, k, *, limited=False, vocab=None, inverse=None, include_ids=False):
    """Return only the edge probability and shortlist for each AR query."""
    original_ids = ids
    probs = logits.float().softmax(dim=-1)
    values, tokens = probs.topk(k, dim=-1)
    if vocab is not None:
        tokens = vocab.index_select(0, tokens.flatten()).view_as(tokens)
        ids = inverse.index_select(0, ids)
    # The verifier's bonus token may be outside the private shortlist.
    # Never let it alias a different row in the flat probability table.
    columns = ids.clamp_max(probs.shape[-1] - 1) if limited else ids
    indices = parents * probs.shape[-1] + columns
    edge = probs.flatten().index_select(0, indices)
    if limited:
        edge = edge.masked_fill(ids >= probs.shape[-1], 0)
    columns = (edge[:, None], values, tokens.float())
    if include_ids:
        # Reuse the existing readback of the secondary scores. The draft
        # IDs must remain in target space even with a frequency shortlist.
        columns += (original_ids[:, None].float(),)
    return torch.cat(columns, dim=1)


class RepairDraft:
    """Four fixed shapes. Only verified target features enter persistent pages."""

    ar_topk = None

    def __init__(self, worker, pages, config, draft_graphs):
        self.worker = worker
        self.policy = policy = config.repair
        self.width = width = worker.num_speculative_steps
        self.spine_width = policy.spine_width or width
        self.ar_topk = policy.ar_topk
        self.capacity = config.node_capacity(width)
        self.tree_handoff = self._supports_frontier(policy) and policy.rescore_nodes <= sum(
            min(policy.spine_topk, worker.vocab_size) ** i for i in range(1, self.spine_width + 1)
        )
        self.fresh_width = self.capacity if policy.fresh_topk > 1 else width
        self.int8_head = None
        self.short_head = None
        self.vocab = self.inverse = None
        limit = policy.draft_vocab_limit
        if policy.int8_draft_head or (limit is not None and limit < worker.vocab_size):
            model = worker.model
            processor = model.logits_processor
            weight = model.lm_head.weight
            if (
                model.draft_id_to_target_id is not None
                or weight.shape[0] < worker.vocab_size
                or weight.dtype != torch.bfloat16
                or processor.scale != 1.0
                or processor.soft_cap is not None
                or processor.head_dtype not in (None, torch.bfloat16)
            ):
                raise ValueError("DFlex head overrides need an unscaled full BF16 draft head with identity token IDs")
            if policy.int8_draft_head:
                import torch_npu

                # One scale per vocabulary row. Keep the transposed view:
                # materializing a transposed copy changes the matmul layout.
                quantized, scales = torch_npu.npu_dynamic_quant(
                    weight[: worker.vocab_size].contiguous(), dst_type=torch.int8
                )
                self.int8_head = quantized.t(), scales
            elif policy.draft_vocab_path is None:
                self.short_head = weight[:limit].contiguous()
            else:
                self.vocab, self.inverse = draft_vocabulary(
                    policy.draft_vocab_path, limit, worker.vocab_size, weight.device
                )
                self.short_head = weight.index_select(0, self.vocab).contiguous()
        self.tables = {name: pages.device[gid] for name, gid in worker.layer_groups.items()}
        self.buffers = {}
        self.staging = {}
        self.graphs = {}
        self.context_update = None
        self.banks = {}
        self.stop_slots = _CAPTURE_STOP_SLOTS
        self.sizes = {
            "fresh": width,
            "primary": self.capacity + 1,
            "spines": policy.spine_budget or policy.futures * self.spine_width,
        }
        if policy.repairs:
            self.sizes["secondary"] = policy.futures * ((policy.rescore_nodes or width) + 1)
            if policy.spine_budget is not None:
                self.sizes["secondary"] = policy.spine_budget + policy.futures
            if policy.tail:
                self.sizes["tails"] = policy.tail_budget or policy.repairs * policy.tail
        if max(self.sizes.values()) > worker.max_num_tokens:
            raise ValueError("Increase max_num_batched_tokens to fit the packed DFlex repair passes")
        if worker.model.model.dflex_prefix_mode not in ("ar_fusion", "ar_fusion_shared"):
            raise ValueError("DFlex repairs require an AR-fusion checkpoint")
        self.masks = {}
        self.offsets = {}
        self.history = {
            stage: (self.sizes["primary"] if stage in ("spines", "secondary", "tails") else 0)
            + (self.sizes["secondary"] if stage == "tails" else 0)
            for stage in self.sizes
        }
        # DraftSession supplies consecutive, exclusive pages starting at 1.
        # Use only the authorized context allocation, even for padded rows.
        self.max_private = max(n + self.history[s] for s, n in self.sizes.items())
        page_sizes = {worker.block_tables.kernel_block_sizes[gid] for gid in worker.layer_groups.values()}
        if len(page_sizes) == 1 and self.max_private < worker.max_model_len:
            page_size = page_sizes.pop()
            for stage, rows in self.sizes.items():
                mask = PagedTreeMask(
                    rows, worker.max_model_len, worker.device, self.history[stage],
                    page_replay=policy.page_replay, fused=policy.fused_inputs,
                )
                self.masks[stage] = mask
                self.offsets[stage] = torch.arange(
                    page_size, page_size + mask.columns, dtype=torch.int32, device=worker.device
                )
        model = worker.model.model
        self.context_data = None
        if (
            policy.graph_context and model.use_aux_hidden_state
            and model.context_mode != "per_layer" and self.masks
            and worker.max_model_len > width
        ):
            # Keep the BF16 projection shape identical in eager and graph
            # execution. Shape-dependent rounding can change the ranked exits.
            self.context_width = width + 1
            self.context_cols = model.fc.input_size
            self.context_data = torch.zeros(
                8 + self.context_width * self.context_cols * 2, device=worker.device, dtype=torch.uint8
            )
            self.context_offsets = torch.arange(self.context_width, device=worker.device)
            self.context_base = [
                worker.block_tables.kernel_block_sizes[worker.layer_groups[name]]
                for name in worker.model.get_draft_kv_cache_layer_names()
            ]
        if draft_graphs:
            if policy.spine_budget is not None:
                self.spine_indices = _spine_indices(
                    policy.futures, policy.spine_budget, width, worker.device
                )
            update = torch.npu.Stream(device=worker.device)
            pool = current_platform.graph_pool_handle()
            if self.context_data is not None:
                self.context_update = _DraftStage(self._write_context, worker.side, update, pool)
            for stage, rows in self.sizes.items():
                layout = pack([], rows, self.history[stage])
                self.staging[stage] = pack_inputs(layout, 1).pin_memory()
                self.buffers[stage] = self.staging[stage].to(worker.device)
                graph = _DraftStage(
                    lambda name=stage: self._forward(name, self.buffers[name], None), worker.side, update, pool
                )
                self.graphs[stage] = graph
                if stage in ("primary", "secondary"):
                    self.banks[stage] = graph.output[1:]
        self.captured_banks = self.banks.copy()

    @staticmethod
    def _supports_frontier(policy):
        if not policy.device_frontier:
            return False
        from vllm.triton_utils import HAS_TRITON

        return HAS_TRITON

    def _write_context(self):
        start = self.context_data[:8].view(torch.int64)
        pos = self.context_offsets + start
        features = self.context_data[8:].view(torch.bfloat16).view(self.context_width, self.context_cols)
        hidden = self.worker.model.combine_hidden_states(features)
        slots = [(pos + offset).int() for offset in self.context_base]
        self.worker.model.precompute_and_store_context_kv(hidden, pos, slots)

    def update_context(self, old, end, cols, raw):
        """Project into dedicated pages. Extra rows are outside the visible prefix.

        Each operation following this one overwrites any private rows it
        reads. The next committed update always starts at the true end.
        """
        if (
            self.context_data is None or cols != self.context_cols
            or end - old > self.context_width or old + self.context_width > self.worker.max_model_len
        ):
            return False
        data = bytearray(array("q", [old]).tobytes())
        data.extend(raw)
        host = torch.frombuffer(data, dtype=torch.uint8).pin_memory()
        self.context_data[:len(data)].copy_(host, non_blocking=True)
        if self.context_update is None:
            self._write_context()
        else:
            self.context_update.run(old)
        return True

    def _logits(self, hidden):
        if self.int8_head is not None:
            import torch_npu

            weight, scales = self.int8_head
            x, per_token = torch_npu.npu_dynamic_quant(hidden, dst_type=torch.int8)
            return torch_npu.npu_quant_matmul(
                x, weight, scales, pertoken_scale=per_token, output_dtype=torch.bfloat16
            )
        if self.short_head is not None:
            return torch.nn.functional.linear(hidden, self.short_head)
        logits = self.worker.model.compute_logits(hidden)
        if (
            self.policy.tail_allocation in ("harmonic", "calibrated")
            and logits.shape[-1] != self.worker.vocab_size
        ):
            raise RuntimeError(
                "Compact DFlex tails require full-vocabulary draft logits"
            )
        return logits

    def _forward(self, stage, data, context):
        w, policy = self.worker, self.policy
        rows = self.sizes[stage]
        split = (1 + 3 * rows) * 8
        meta = data[:split].view(torch.long)
        ids, depths, parents = meta[1:].view(3, rows).unbind()
        visible = data[split:].view(torch.bool).view(rows, -1)
        positions = (meta[:1] + depths).clamp_max(w.max_model_len - 1)
        score = stage in ("primary", "secondary")
        private = None
        if stage in ("spines", "secondary"):
            native, projected = self.banks["primary"]
            private = native if stage == "secondary" and policy.history == "native" else projected
        elif stage == "tails":
            private = self.banks["secondary"][1]
        segment = TreeSegment(
            0, 0, rows, meta[:1] if context is None else context, visible, slice(None) if private else []
        )
        attention = TreeAttention(
            [segment], capture_ar=stage == "primary" and policy.history == "native",
            ar_cache=private, block_tables=self.tables,
        )
        if self.masks and (context is None or context + self.max_private <= w.max_model_len):
            attention.paged_mask = self.masks[stage]
            attention.private_slots = self.offsets[stage] + meta[:1].int()
            if context is not None:
                attention.paged_mask.stage(context, visible)
        result = w._draft_forward(
            ids, positions, attention, w._blind_metadata, private_rope=True, fuse_ar=score
        )
        if not score:
            logits = self._logits(result)
            k = policy.fresh_topk if stage == "fresh" else policy.spine_topk
            if stage == "tails":
                k = policy.tail_topk
            if k == 1:
                best = logits.argmax(-1)
                return best if self.vocab is None else self.vocab.index_select(0, best)
            values, tokens = logits.float().softmax(-1).topk(min(k, logits.shape[-1]), dim=-1)
            if self.vocab is not None:
                tokens = self.vocab.index_select(0, tokens.flatten()).view_as(tokens)
            return torch.cat((values, tokens.float()), dim=1)

        hidden, features = result
        projected = w.model.model.project_ar_prefix(features, positions)
        if stage == "secondary":
            # Native KV is for rescoring only. Both parts of a refill history
            # must come from the trained AR-fusion projection.
            prior = self.banks["primary"][1]
            projected = {
                name: tuple(torch.cat((old, new)) for old, new in zip(prior[name], kv, strict=True))
                for name, kv in projected.items()
            }
        # Any current node can have a spine child and all per-future repairs.
        count = policy.branches + policy.tips + (policy.spine_topk if policy.rescore_nodes else 1)
        if stage == "primary":
            max_children = max(
                count, policy.fresh_repairs + policy.tips + 1, policy.spine_topk, policy.fresh_topk, policy.tail_topk
            )
            count = policy.futures + policy.tail_futures + max_children + int(policy.lookup_tokens > 0)
        logits = self._logits(hidden)
        k = min(logits.shape[-1], self.ar_topk or (count + self.stop_slots))
        table = score_table(
            logits, ids, parents, k, limited=self.short_head is not None, vocab=self.vocab, inverse=self.inverse,
            include_ids=stage == "secondary" and context is None and (not policy.rescore_nodes or self.tree_handoff),
        )
        if stage == "secondary" and context is None and self.tree_handoff:
            table = torch.cat((table, parents[:, None].float()), dim=1)
        return table, attention.saved, projected

    def _use_graph(self):
        # Switch the entire round near the context limit. Captured secondary
        # passes must never read primary banks produced by an eager forward.
        fits = not self.masks or self.position + self.max_private <= self.worker.max_model_len
        return bool(self.graphs) and self.stop_slots == _CAPTURE_STOP_SLOTS and fits

    def _stage(self, stage, layout, *, defer_mask=False):
        # Stage and replay use the same stream. A blocking upload here also
        # waits for the preceding context graph or mask update to finish.
        # Each stage has a dedicated host slot. Its previous upload was
        # drained by the corresponding score or token readback, including
        # the linked spines/secondary pair, before we reuse it.
        data = self.staging[stage]
        data.copy_(pack_inputs(layout, self.position))
        self.buffers[stage].copy_(data, non_blocking=True)
        if not defer_mask:
            self._stage_mask(stage)
        return self.graphs[stage]

    def _stage_mask(self, stage):
        if self.masks:
            mask = self.masks[stage]
            visible = self.buffers[stage][(1 + 3 * mask.rows) * 8 :].view(torch.bool).view(mask.rows, -1)
            mask.stage(self.position, visible)

    def _replay(self, stage, runner):
        mask = self.masks.get(stage)
        context = mask.graph_context(self.position) if mask else self.position
        if mask and mask.can_reuse(runner.graph, context):
            runner.update_stream.wait_stream(runner.stream)
            runner.graph.replay()
            mask.release_tasks(runner.graph, runner.update_stream)
        else:
            runner.run(context)

    def _run(self, stage, layout):
        if self._use_graph():
            graph = self._stage(stage, layout)
            self._replay(stage, graph)
            return graph.output
        return self._forward(stage, pack_inputs(layout, self.position).to(self.worker.device), self.position)

    def score(self, trees, count, prior=None, prefixes=None):
        stage = "primary" if prior is None else "secondary"
        previous = 0 if prior is None else len(prior.tokens)
        layout = pack(trees, self.sizes[stage], previous, prefixes)
        table, native, projected = self._run(stage, layout)
        self.banks[stage] = native, projected
        return self._scores(table, layout, count, [len(t.tokens) for t in trees]), layout

    def _scores(self, table, layout, count, lengths, predictions=None):
        tree_rows = bool(layout.previous and getattr(self, "tree_handoff", False) and self._use_graph())
        k = (table.shape[1] - 1 - 2 * tree_rows) // 2
        if k < min(count, self.ar_topk or count, self.worker.vocab_size):
            raise RuntimeError("DFlex shortlist is smaller than the requested exit budget")
        # This single readback is the boundary between AR and CPU ranking.
        values = table.tolist()
        scores = []
        for length, start in zip(lengths, layout.starts, strict=True):
            top, edge = [], []
            if predictions is not None and tree_rows:
                rows = values[start : start + length]
                tree = unpack_tree(
                    [int(row[-2]) for row in rows],
                    [-1] + [int(row[-1]) - start for row in rows[1:]],
                    length - 1, self.worker.vocab_size,
                )
                predictions.append(tree)
                # Pass four gathers from the original graph rows. Replace
                # only the placeholder ancestry, including the prior bank.
                for i, parent in enumerate(tree.parents[1:], 1):
                    layout.visible[start + i] = [*layout.visible[start + parent], layout.previous + start + i]
            elif predictions is not None:
                # Skip each future's anchor and all padding rows.
                predictions.append([int(row[-1]) for row in values[start + 1 : start + length]])
            for row in values[start : start + length]:
                edge.append(row[0])
                top.append(list(zip(map(int, row[k + 1 : 2 * k + 1]), row[1 : k + 1], strict=True)))
            scores.append(Scores(top, edge))
        return scores

    def refill_and_score(self, bank, prefixes, tokens, stops=(), *, widths=None):
        """Queue both middle passes before reading the scores or draft IDs."""
        if not self._use_graph():
            return None
        width = self.spine_width
        if stops and widths is None:
            # Reserve a full tree only if every marginal has enough legal
            # choices, even when all stop tokens occur in its top-k.
            k = min(self.policy.spine_topk, self.worker.vocab_size) - len(stops)
            if not self.tree_handoff or k < 2 or self.policy.rescore_nodes > sum(k**i for i in range(1, width + 1)):
                return None
        previous = len(bank.tokens)
        mask = self.worker.parallel_drafting_token_id
        spines = pack_chains(
            tokens, prefixes, widths or width, self.sizes["spines"], previous, mask
        )
        first = self._stage("spines", spines)
        self._replay("spines", first)
        # Build the next layout while the parallel graph executes. All
        # writes to the secondary buffers share its ordered device stream.
        nodes = self.policy.rescore_nodes or width
        lengths = [n + 1 for n in widths] if widths else [nodes + 1] * len(tokens)
        secondary = pack_chains(
            tokens, prefixes, lengths, self.sizes["secondary"], previous, mask
        )
        second = self._stage("secondary", secondary, defer_mask=self.tree_handoff)
        count = len(tokens)
        if self.tree_handoff:
            from vllm_ascend.ops.triton.dflex_frontier import build_frontier

            build_frontier(
                first.output, self.buffers["secondary"], count, previous, nodes, self.policy.protect, width, stops
            )
            self._stage_mask("secondary")
        elif widths:
            size = self.sizes["secondary"]
            ids = self.buffers["secondary"][:8 * (1 + size)].view(torch.long)[1:]
            index = self.spine_indices.get(tuple(widths))
            predictions = first.output.flatten()
            if index is not None:
                ids.index_copy_(0, index, predictions[:sum(widths)])
            else:
                offset = 0
                for start, n in zip(secondary.starts, widths, strict=True):
                    ids[start + 1 : start + 1 + n].copy_(
                        predictions[offset : offset + n]
                    )
                    offset += n
        else:
            ids = self.buffers["secondary"][:8 * (1 + count * (width + 1))].view(torch.long)[1:]
            predictions = first.output.view(-1, width)[:count]
            ids.view(count, width + 1)[:, 1:].copy_(predictions)
        self._replay("secondary", second)
        table, native, projected = second.output
        self.banks["secondary"] = native, projected
        drafts = []
        scores = self._scores(
            table, secondary, self.policy.branches + self.policy.tips, lengths, drafts
        )
        return drafts, scores, secondary

    def refill(self, bank, prefixes, tokens, width):
        stage = "tails" if bank.previous else "spines"
        layout = pack_chains(
            tokens, prefixes, width, self.sizes[stage], bank.previous + len(bank.tokens),
            self.worker.parallel_drafting_token_id,
        )
        output = self._run(stage, layout)
        if isinstance(width, list):
            # One readback, even with different lengths. Never include padded rows.
            values = output.tolist()
            return [values[start : start + n] for start, n in zip(layout.starts, width, strict=True)]
        return output.view(-1, width, *output.shape[1:])[: len(tokens)].tolist()

    def fresh(self, anchor, position, stop_at, stops):
        self.position = position
        self.stop_slots = max(_CAPTURE_STOP_SLOTS, len(stops))
        layout = pack_chains([anchor], [[]], self.width, self.width, 0, self.worker.parallel_drafting_token_id)
        tokens = self._run("fresh", layout).tolist()
        limit = min(self.capacity, stop_at - position - 1)
        if self.policy.fresh_topk > 1:
            tree = parallel_tree(anchor, tokens, limit, stops, self.policy.protect)
            return tree.tokens[1:], tree.parents
        spine = chain(anchor, tokens[:limit], stops)
        if not self.policy.fresh_repairs:
            return spine.tokens[1:], None
        try:
            tree = repair_fresh(self, self.policy, spine, stops, limit)
            return tree.tokens[1:], tree.parents
        finally:
            self.banks = self.captured_banks.copy()

    def prepare(self, position, tokens, parents, stops, deadline, *, defer_tails=False):
        self.position = position
        self.stop_slots = max(_CAPTURE_STOP_SLOTS, len(stops))
        tree = unpack_tree(tokens, parents, self.capacity, self.worker.vocab_size)
        try:
            trees = successors(
                self, self.policy, tree, stops, deadline.is_set, self.capacity, defer_tails=defer_tails
            )
            return [
                [row, token, t, None]
                if isinstance(t, (DeferredTail, DeferredCorrection))
                else [row, token, t.tokens, t.parents]
                for (row, token), t in trees.items()
            ]
        finally:
            self.banks = self.captured_banks.copy()
