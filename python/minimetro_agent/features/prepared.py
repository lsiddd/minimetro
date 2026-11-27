"""Immutable public inputs and byte-bounded, weight-independent preparation."""

import sys
from collections import OrderedDict

import torch


class FrozenDict(dict):
    __slots__ = ("_input_bytes",)
    _input_bytes: int

    def _immutable(self, *args, **kwargs):
        raise TypeError("prepared inputs are immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable

    def __deepcopy__(self, memo):
        from copy import deepcopy

        return {key: deepcopy(value, memo) for key, value in self.items()}


class FrozenList(list):
    __slots__ = ("_input_bytes",)
    _input_bytes: int

    def _immutable(self, *args, **kwargs):
        raise TypeError("prepared inputs are immutable")

    __setitem__ = __delitem__ = append = extend = insert = pop = remove = reverse = sort = clear = (
        __iadd__
    ) = __imul__ = _immutable

    def __deepcopy__(self, memo):
        from copy import deepcopy

        return [deepcopy(value, memo) for value in self]


def freeze(value):
    if isinstance(value, (FrozenDict, FrozenList)):
        return value
    if isinstance(value, dict):
        return FrozenDict((key, freeze(item)) for key, item in value.items())
    if isinstance(value, list):
        return FrozenList(freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(freeze(item) for item in value)
    return value


def immutable(value):
    return (
        isinstance(value, (FrozenDict, FrozenList, str, int, float, bool, type(None)))
        or isinstance(value, tuple)
        and all(immutable(item) for item in value)
    )


def byte_size(value, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, torch.Tensor):
        if value.requires_grad or value.grad_fn is not None:
            raise ValueError("prepared inputs cannot retain an autograd graph")
        size += value.numel() * value.element_size()
    elif isinstance(value, dict):
        size += sum(byte_size(key, seen) + byte_size(item, seen) for key, item in value.items())
    elif isinstance(value, (list, tuple)):
        size += sum(byte_size(item, seen) for item in value)
    return size


def input_bytes(value):
    """Measure each immutable observation or catalog only once across caches."""
    if not isinstance(value, (FrozenList, FrozenDict)):
        return byte_size(value)
    if not hasattr(value, "_input_bytes"):
        value._input_bytes = byte_size(value)
    return value._input_bytes


class PreparedFeatures:
    def __init__(self, max_bytes=64 * 1024 * 1024, max_entries=4096):
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.entries = OrderedDict()
        self.bytes = 0

    def _insert(self, key, entry):
        size = entry[2]
        if size > self.max_bytes:
            return
        if key in self.entries:
            self.bytes -= self.entries.pop(key)[2]
        self.entries[key] = entry
        self.bytes += size
        while self.bytes > self.max_bytes or len(self.entries) > self.max_entries:
            _, (_, _, removed) = self.entries.popitem(last=False)
            self.bytes -= removed

    def get(self, kind, inputs, prepare):
        if not all(immutable(value) for value in inputs):
            return prepare()
        key = (kind, tuple(id(value) for value in inputs))
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key][1]
        value = prepare()
        # Count shared roots conservatively per entry so its measured size
        # remains valid if an earlier entry is evicted or it changes caches.
        size = sys.getsizeof(inputs) + sum(map(input_bytes, inputs)) + byte_size(value)
        self._insert(key, (inputs, value, size))
        return value

    def transfer_from(self, other, kinds=None):
        if self is other:
            return
        for key, entry in other.entries.items():
            if kinds is None or key[0] in kinds:
                self._insert(key, entry)

    def clear(self):
        self.entries.clear()
        self.bytes = 0
