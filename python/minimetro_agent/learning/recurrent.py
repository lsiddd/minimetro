"""Recurrent sequence execution and update-scoped prefix state."""

from contextlib import contextmanager

import torch


def observed(row):
    return (
        row["decision"].training.get("observation", row["observation"])
        if "decision" in row
        else row["observation"]
    )


def current_prefix_memory(model, trace, end):
    """Current recurrent state from a true episode boundary, without gradients."""
    return current_prefix_memories(model, [(trace, end)])[0]


def recurrent_sequences(cell, sequences, hidden):
    """Run a GRUCell's existing parameters as whole independent sequences.

    The temporary meta module allocates no random weights and registers no new
    model parameters. Checkpoint names and optimizer ownership remain unchanged.
    Padding is discarded before returning, so it contributes no gradient.
    """
    if not sequences:
        return []
    recurrent = torch.nn.GRU(cell.input_size, cell.hidden_size, batch_first=True, device="meta")
    recurrent.weight_ih_l0 = cell.weight_ih
    recurrent.weight_hh_l0 = cell.weight_hh
    recurrent.bias_ih_l0 = cell.bias_ih
    recurrent.bias_hh_l0 = cell.bias_hh
    recurrent.train(cell.training)
    padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    output, _ = recurrent(padded, hidden.unsqueeze(0))
    return [output[index, : len(sequence)] for index, sequence in enumerate(sequences)]


@contextmanager
def recurrent_workspace(model):
    """Bounded, update-local states, invalidated by any parameter mutation."""
    previous = getattr(model, "_prefix_workspace", None)
    model._prefix_workspace = {"version": None, "states": {}, "traces": {}}
    try:
        yield
    finally:
        model._prefix_workspace = previous


def current_prefix_memories(model, requests):
    """Rebuild overlapping prefixes once per episode, under the current weights.

    Requests can use fresh collector rows or archived public replay rows.
    An optional workspace shares prefixes across objectives, but never across
    parameter mutations. Episode rows remain immutable throughout an update.
    """
    groups = {}
    for trace, end in requests:
        if not 0 <= end <= len(trace):
            raise ValueError("prefix boundary is outside the episode")
        groups.setdefault(id(trace), (trace, set()))[1].add(end)
    cache = getattr(model, "_prefix_workspace", None)
    if cache is not None:
        version = model.parameter_version
        if cache["version"] != version:
            cache.update(version=version, states={}, traces={})
        result = cache["states"]
        groups = {
            identity: (trace, ends)
            for identity, (trace, ends) in groups.items()
            if any((identity, end) not in result for end in ends)
        }
        cache["traces"].update({identity: trace for identity, (trace, _) in groups.items()})
    else:
        result = {}
    with torch.no_grad():
        entries = [
            (identity, trace, boundaries) for identity, (trace, boundaries) in groups.items()
        ]
        hidden = [model.initial_state() for _ in entries]
        ends = [max(boundaries) for _, _, boundaries in entries]
        for index, (identity, _, _) in enumerate(entries):
            result[(identity, 0)] = hidden[index]
        for start in range(0, max(ends, default=0), 64):
            rows, offsets, lengths = [], [], []
            for (_, trace, _), end in zip(entries, ends):
                offsets.append(len(rows))
                segment = trace[start : min(end, start + 64)]
                lengths.append(len(segment))
                rows.extend(segment)
            contexts = [
                (row["decision"].training if "decision" in row else row).get("context", [0.0] * 32)
                for row in rows
            ]
            encoded = model.encode_batch([observed(row) for row in rows], contexts=contexts)
            active = [index for index, length in enumerate(lengths) if length]
            sequences = [
                encoded[2][offsets[index] : offsets[index] + lengths[index]] for index in active
            ]
            outputs = recurrent_sequences(
                model.memory, sequences, torch.cat([hidden[index] for index in active])
            )
            for index, output in zip(active, outputs):
                hidden[index] = output[-1:]
                identity, _, boundaries = entries[index]
                for boundary in (
                    range(start + 1, start + len(output) + 1) if cache is not None else boundaries
                ):
                    if start < boundary <= start + len(output):
                        result[(identity, boundary)] = output[
                            boundary - start - 1 : boundary - start
                        ].detach()
    memories = [result[(id(trace), end)] for trace, end in requests]
    if cache is not None and len(result) > 4096:
        cache.update(states={}, traces={})
    return memories


def sequence_scores(model, chunks, burn_in, *, diagnostics=None, selected_only=False):
    """Batch graphs, unroll each game independently, and refresh prefix memory."""
    observations = [observed(item) for chunk in chunks for item in chunk["items"]]
    actions = [
        (
            [item["decision"].training["catalog"][item["decision"].training["action_index"]]]
            if selected_only
            else item["decision"].training["catalog"]
        )
        for chunk in chunks
        for item in chunk["items"]
    ]
    encoded = model.encode_batch(
        observations,
        contexts=[
            item["decision"].training.get("context", [0.0] * 32)
            for chunk in chunks
            for item in chunk["items"]
        ],
    )
    if diagnostics is not None:
        from minimetro_agent.learning.diagnostics import representation_health

        diagnostics.update(representation_health(encoded[2]))
    hidden_states, offsets, offset = [], [], 0
    prefixes = current_prefix_memories(
        model, [(chunk["trace"], chunk["start"]) for chunk in chunks]
    )
    for chunk_index, chunk in enumerate(chunks):
        hidden = prefixes[chunk_index]
        hidden_states.append(hidden)
        offsets.append(offset)
        offset += len(chunk["items"])
    # Each slot is one independent truncated-BPTT sequence. Batching the GRU
    # across slots preserves the detach boundary and never crosses episodes.
    sequences = [
        encoded[2][offset : offset + len(chunk["items"])] for offset, chunk in zip(offsets, chunks)
    ]
    memories = recurrent_sequences(model.memory, sequences, torch.cat(hidden_states))
    return model.score_batch(observations, actions, encoded, torch.cat(memories))


def selected_sequence_scores(model, chunks, *, diagnostics=None):
    """Exact selected likelihood; entropy objectives must use the full support."""
    from minimetro_agent.features.graph import adjacent_stops
    from minimetro_agent.features.plans import commands

    items = [item for chunk in chunks for item in chunk["items"]]
    observations = [observed(item) for item in items]
    training = [item["decision"].training for item in items]
    encoded = model.encode_batch(
        observations, contexts=[row.get("context", [0.0] * 32) for row in training]
    )
    if diagnostics is not None:
        from minimetro_agent.learning.diagnostics import representation_health

        diagnostics.update(representation_health(encoded[2]))
    full_routes = any(
        ("station", a) in identity and ("station", b) in identity
        for row, identity in zip(training, encoded[1])
        for candidate in row["catalog"]
        for action in commands(candidate)
        for a, b in adjacent_stops(action.get("stops", []), action.get("closed", False))
    )
    prefixes = current_prefix_memories(
        model, [(chunk["trace"], chunk["start"]) for chunk in chunks]
    )
    sequences, offset = [], 0
    for chunk in chunks:
        sequences.append(encoded[2][offset : offset + len(chunk["items"])])
        offset += len(chunk["items"])
    memories = torch.cat(recurrent_sequences(model.memory, sequences, torch.cat(prefixes)))
    metadata = model.selected_log_probabilities(
        observations,
        [row["catalog"] for row in training],
        [row["action_index"] for row in training],
        encoded,
        memories,
        explorations=[row["exploration"] for row in training],
    )
    return (
        metadata["log_probability"],
        model.value_head(memories).squeeze(-1) * model.return_scale,
        full_routes,
    )
