"""Optional lossless KV-cache placement for unusually long local requests.

These policies never truncate inputs, quantize the cache, change image resolution
or retry with a weaker prompt. Output equivalence still requires verification:
the installed native asynchronous path showed a regression in actual probes.
The blocking alternative is explicit; the default remains the dynamic GPU cache.
"""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time


def cache_plan(model, input_tokens, max_new_tokens, batch_size=1):
    mode = getattr(model, 'long_context_cache', 'default')
    threshold = int(getattr(model, 'cache_offload_threshold', 16384))
    if mode not in ('default', 'offloaded_long', 'synchronous_offloaded_long') or threshold < 1:
        raise ValueError('Unsupported long-context cache policy')
    offload = mode != 'default' and input_tokens + max_new_tokens > threshold
    if offload and getattr(model, 'backend', None) != 'qwen3':
        raise ValueError('Offloaded long-context cache has only been wired for Qwen3')
    stats = {'cache_policy': mode, 'cache_implementation': 'offloaded' if offload else 'dynamic',
             'cache_offload_threshold': threshold, 'cache_input_tokens': input_tokens,
             'cache_batch_size': batch_size, 'cache_quantized': False,
             'cache_inputs_truncated': False, 'cache_lock_wait_seconds': 0.0}
    if offload:
        stats['cache_transfer_mode'] = ('blocking_full_precision'
            if mode == 'synchronous_offloaded_long' else 'native_async')
    return ({'cache_implementation': 'offloaded'} if offload else {}), stats


def estimated_kv_bytes(config, sequence_tokens, batch_size=1, element_bytes=2):
    """Conservative full-attention K+V storage estimate (not total process RAM)."""
    if hasattr(config, 'get_text_config'):
        config = config.get_text_config(decoder=True)
    else:
        config = getattr(config, 'text_config', config)
    head_dim = getattr(config, 'head_dim', None) or (
        config.hidden_size // config.num_attention_heads)
    return (2 * config.num_hidden_layers * config.num_key_value_heads * head_dim
            * sequence_tokens * batch_size * element_bytes)


def available_ram_bytes(path=Path('/proc/meminfo')):
    for line in path.read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('Cannot verify available host RAM for offloaded cache')


@contextmanager
def generation_cache(model, generator, input_tokens, max_new_tokens, batch_size=1,
                     lock_path=None):
    kwargs, stats = cache_plan(model, input_tokens, max_new_tokens, batch_size)
    if not kwargs:
        yield kwargs, stats
        return
    # Eight cached models already occupy considerable host RAM. Only one long
    # CPU-cache allocation may run at once; short GPU-cache calls stay parallel.
    lock_path = Path(lock_path or ('/tmp/sgmea_cpu_kv_offload_' + str(os.getuid()) + '.lock'))
    with lock_path.open('a+') as lock:
        started = time.perf_counter()
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        stats['cache_lock_wait_seconds'] = time.perf_counter() - started
        try:
            required = estimated_kv_bytes(generator.config, input_tokens + max_new_tokens,
                                           batch_size)
            available = available_ram_bytes()
            stats.update(estimated_kv_host_bytes=required, available_host_bytes=available)
            # Keep an explicit reserve rather than risking a host OOM killer
            # terminating unrelated workers. No information-reducing fallback.
            if available < required + 8_000_000_000:
                raise MemoryError('Insufficient host RAM for the complete offloaded KV cache: '
                                  + str(required) + ' bytes plus 8 GB reserve; available '
                                  + str(available))
            if stats['cache_transfer_mode'] == 'blocking_full_precision':
                from .synchronous_cache import SynchronousOffloadedCache
                kwargs = {'past_key_values': SynchronousOffloadedCache(generator.config)}
                stats['cache_implementation'] = 'synchronous_offloaded_dynamic'
            yield kwargs, stats
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
