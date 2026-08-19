"""Metadata-only unit tests for the Prefetcher predictor (no GPU / no model).

Run:  /root/miniconda3/envs/mllm_moe/bin/python /root/nano-vllm/scripts/test_prefetcher.py
"""
import sys

sys.path.insert(0, "/root/nano-vllm")
from nanovllm.engine.expert_cache import EvictionPolicy, ExpertCacheManager
from nanovllm.engine.expert_offload import Prefetcher


def _cache(num_slots: int = 512) -> ExpertCacheManager:
    # metadata-only cache (device=None): admit installs mappings without loading weights.
    return ExpertCacheManager(num_slots=num_slots, num_layers=48, num_experts=128,
                              policy=EvictionPolicy.LAYER_STREAMING, device=None)


def test_record_and_predict_top_k() -> None:
    prefetcher = Prefetcher(_cache(), enabled=True, prefetch_k=3, num_layers=48)
    prefetcher.record(5, {10: 100, 11: 50, 12: 200, 13: 1})     # popularity: 12>10>11>13
    assert prefetcher.predict(5, 3) == [12, 10, 11]
    assert prefetcher.predict(5, 2) == [12, 10]
    assert prefetcher.predict(99, 3) == []                       # no history -> empty
    print("ok test_record_and_predict_top_k")


def test_popularity_accumulates() -> None:
    prefetcher = Prefetcher(_cache(), enabled=True, num_layers=48)
    prefetcher.record(0, {7: 10})
    prefetcher.record(0, {7: 5, 8: 20})
    assert prefetcher.layer_popularity[0] == {7: 15, 8: 20}
    print("ok test_popularity_accumulates")


def test_prefetch_installs_mappings() -> None:
    cache = _cache()
    prefetcher = Prefetcher(cache, enabled=True, prefetch_k=4, num_layers=48)
    prefetcher.record(3, {1: 100, 2: 90, 3: 80, 4: 70, 5: 10})
    prefetcher.prefetch(3)                               # admit top-4 of layer 3 into the cache
    for e in (1, 2, 3, 4):
        assert cache.contains(3, e)
    assert not cache.contains(3, 5)                      # 5th most popular not prefetched (k=4)
    assert prefetcher.prefetched == 4
    print("ok test_prefetch_installs_mappings")


def test_prefetch_disabled_and_last_layer() -> None:
    cache = _cache()
    prefetcher = Prefetcher(cache, enabled=False, num_layers=48)
    prefetcher.record(3, {1: 100}); prefetcher.prefetch(3)
    assert prefetcher.prefetched == 0 and not cache.contains(3, 1)    # disabled -> no-op
    prefetcher.enabled = True
    prefetcher.prefetch(48)                                          # >= num_layers -> no-op (no layer 48)
    assert prefetcher.prefetched == 0
    print("ok test_prefetch_disabled_and_last_layer")


def test_account_scores_prefetch_usefulness() -> None:
    cache = _cache()
    prefetcher = Prefetcher(cache, enabled=True, prefetch_k=4, num_layers=48)
    prefetcher.record(3, {1: 100, 2: 90, 3: 80, 4: 70})
    prefetcher.prefetch(3)                               # prefetched {1,2,3,4}
    prefetcher.account(3, needed=[1, 2, 9, 10])          # layer actually needed {1,2,9,10}
    assert prefetcher.prefetch_useful == 2 and prefetcher.prefetch_demand == 4   # 1,2 were prefetched; 9,10 were not
    assert abs(prefetcher.useful_rate() - 0.5) < 1e-9
    print("ok test_account_scores_prefetch_usefulness")


if __name__ == "__main__":
    test_functions = [func for name, func in sorted(globals().items()) if name.startswith("test_")]
    for test_fn in test_functions:
        test_fn()
    print(f"\nALL {len(test_functions)} TESTS PASSED")
