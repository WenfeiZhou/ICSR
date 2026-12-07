"""Reuse exact, unmodified Tensor-object CPU saves inside one coordination call.

No compression, pinned RAM, GPU cache, storage-pointer aliasing, or math changes.
Weak references prevent either the source GPU tensor or an otherwise dead save
from being kept alive by the cache. A version/metadata change is a cache miss.
"""

import weakref
import torch


class _SavedCPU:
    __slots__ = ("device", "value", "__weakref__")

    def __init__(self, device, value):
        self.device, self.value = device, value


class IdentityCPUOffload(torch.autograd.graph.saved_tensors_hooks):
    def __init__(self):
        self._cache = {}
        super().__init__(self._pack, self._unpack)

    def _pack(self, tensor):
        if tensor.device.type != "cuda" or tensor.layout != torch.strided or tensor.is_inference():
            return _SavedCPU(tensor.device, tensor.detach().cpu())
        # Object identity is checked again through a weakref: an allocator or
        # Python id reuse cannot turn another tensor into a cache hit.
        key = (
            id(tensor),
            tensor._version,
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.storage_offset(),
            tensor.dtype,
            tensor.device,
        )
        entry = self._cache.get(key)
        if entry is not None and entry[0]() is tensor:
            saved = entry[1]()
            if saved is not None:
                return saved
        saved = _SavedCPU(tensor.device, tensor.detach().cpu())
        self._cache[key] = (weakref.ref(tensor), weakref.ref(saved))
        return saved

    @staticmethod
    def _unpack(saved):
        # Preserve the original synchronous unpinned host-to-device transfer.
        return saved.value.to(saved.device, non_blocking=False)
