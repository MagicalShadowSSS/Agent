"""Blocking full-precision KV placement, with no asynchronous copy dependency.

This is an explicit engineering alternative to the installed native offloaded
cache. It changes neither attention inputs nor cache dtype/values. Each layer's
CPU round trip finishes before another stream or attention step can consume it.
"""
from transformers.cache_utils import DynamicCache


class SynchronousOffloadedCache(DynamicCache):
    def __init__(self, config):
        # Native prefetch/offload streams stay disabled. update handles placement.
        super().__init__(config=config, offloading=False)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx < len(self.layers):
            layer = self.layers[layer_idx]
            if layer.is_initialized:
                layer.keys = layer.keys.to(key_states.device, non_blocking=False)
                layer.values = layer.values.to(value_states.device, non_blocking=False)
        keys, values = super().update(key_states, value_states, layer_idx, cache_kwargs)
        # Returned GPU tensors remain alive for the actual attention operation.
        # Stored tensors are exact CPU copies, ready before the next update.
        layer = self.layers[layer_idx]
        layer.keys = keys.to('cpu', non_blocking=False)
        layer.values = values.to('cpu', non_blocking=False)
        return keys, values
