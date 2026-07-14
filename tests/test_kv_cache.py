import torch

from bhaasm.model.kv_cache import KVCache


def test_empty_cache_has_none_slots():
    cache = KVCache.empty(n_layer=4)
    assert len(cache.keys) == 4
    assert len(cache.values) == 4
    assert all(k is None for k in cache.keys)
    assert all(v is None for v in cache.values)
    assert cache.length() == 0


def test_prealloc_creates_zero_tensors():
    cache = KVCache.prealloc(n_layer=2, batch=1, n_head=4, head_dim=64, max_len=128, device="cpu")
    assert len(cache.keys) == 2
    assert cache.keys[0].shape == (1, 4, 128, 64)
    assert cache.values[0].shape == (1, 4, 128, 64)
    assert cache.keys[0].sum().item() == 0.0
    assert cache.length() == 128


def test_update_first_fills_cache():
    cache = KVCache.empty(n_layer=2)
    k = torch.randn(1, 4, 16, 64)
    v = torch.randn(1, 4, 16, 64)
    out_k, out_v = cache.update(0, k, v)
    assert cache.keys[0] is not None
    assert cache.length() == 16
    assert out_k.shape[-2] == 16


def test_update_appends_to_existing():
    cache = KVCache.empty(n_layer=1)
    k1 = torch.randn(1, 2, 8, 32)
    v1 = torch.randn(1, 2, 8, 32)
    cache.update(0, k1, v1)
    assert cache.length() == 8
    k2 = torch.randn(1, 2, 4, 32)
    v2 = torch.randn(1, 2, 4, 32)
    out_k, out_v = cache.update(0, k2, v2)
    assert cache.length() == 12
    assert out_k.shape[-2] == 12


def test_prealloc_update_appends():
    cache = KVCache.prealloc(n_layer=1, batch=1, n_head=2, head_dim=32, max_len=64, device="cpu")
    k = torch.ones(1, 2, 8, 32)
    v = torch.ones(1, 2, 8, 32)
    out_k, out_v = cache.update(0, k, v)
    assert cache.length() == 72
    assert out_k.shape[-2] == 72


def test_update_cat_when_overflow():
    cache = KVCache.prealloc(n_layer=1, batch=1, n_head=2, head_dim=32, max_len=16, device="cpu")
    k1 = torch.randn(1, 2, 12, 32)
    v1 = torch.randn(1, 2, 12, 32)
    cache.update(0, k1, v1)
    k2 = torch.randn(1, 2, 12, 32)
    v2 = torch.randn(1, 2, 12, 32)
    out_k, out_v = cache.update(0, k2, v2)
    assert out_k.shape[-2] == 40


def test_empty_cache_length_zero():
    cache = KVCache.empty(n_layer=3)
    assert cache.length() == 0
