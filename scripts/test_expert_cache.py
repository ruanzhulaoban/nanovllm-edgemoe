"""Metadata-only unit tests for ExpertCacheManager (no GPU / no model needed).

Run:  /root/miniconda3/envs/mllm_moe/bin/python /root/nano-vllm/scripts/test_expert_cache.py
      (or via pytest)
"""
import sys

sys.path.insert(0, "/root/nano-vllm")
from nanovllm.engine.expert_cache import EvictionPolicy, ExpertCacheManager


def _mgr(num_slots: int, policy: EvictionPolicy, window: int | None = None,
         topk: int | None = None) -> ExpertCacheManager:
    # metadata-only: device=None => no GPU tensors, admit() skips weight loading.
    # topk defaults to num_slots so single-layer tests aren't constrained by the per-layer budget;
    # the budget itself is exercised by test_topk_per_layer_budget.
    return ExpertCacheManager(num_slots=num_slots, num_layers=48, num_experts=128,
                              policy=policy, window_layers=window,
                              topk_per_layer=topk if topk is not None else num_slots, device=None)


def test_hit_miss_and_mapping() -> None:
    manager = _mgr(4, EvictionPolicy.ALL_LAYER_TOPK)
    slot, evicted = manager.admit(0, 5)
    assert evicted is None and manager.contains(0, 5) and manager.slot_of(0, 5) == slot
    assert manager.misses == 1 and manager.hits == 0 and manager.num_free() == 3
    # re-admit same expert => hit, same slot, no eviction
    slot2, evicted2 = manager.admit(0, 5)
    assert slot2 == slot and evicted2 is None and manager.hits == 1 and manager.misses == 1
    # forward/reverse tables stay consistent
    assert manager._slot_key[slot] == (0, 5)
    print("ok test_hit_miss_and_mapping")


def test_fill_then_topk_evicts_lru() -> None:
    manager = _mgr(3, EvictionPolicy.ALL_LAYER_TOPK)
    for e in (10, 11, 12):
        manager.admit(1, e)                 # slots full, order oldest->newest: 10,11,12
    assert manager.num_free() == 0
    manager.admit(2, 10)                    # touch (2,10)? no -- distinct key; make (1,10) LRU by NOT touching
    # (1,10) is the oldest untouched -> it should be the victim
    assert not manager.contains(1, 10), "LRU (1,10) should have been evicted"
    assert manager.contains(1, 11) and manager.contains(1, 12) and manager.contains(2, 10)
    assert manager.evictions == 1
    print("ok test_fill_then_topk_evicts_lru")


def test_touch_changes_lru_victim() -> None:
    manager = _mgr(3, EvictionPolicy.ALL_LAYER_TOPK)
    for e in (10, 11, 12):
        manager.admit(0, e)
    manager.touch(0, 10)                    # 10 now most-recent; oldest is now 11
    manager.admit(0, 99)                    # should evict 11, not 10
    assert manager.contains(0, 10) and not manager.contains(0, 11) and manager.contains(0, 12) and manager.contains(0, 99)
    print("ok test_touch_changes_lru_victim")


def test_pin_blocks_eviction() -> None:
    manager = _mgr(2, EvictionPolicy.ALL_LAYER_TOPK)
    slot0, _ = manager.admit(0, 1)
    slot1, _ = manager.admit(0, 2)
    manager.pin(slot0)                      # protect the otherwise-oldest victim
    manager.admit(0, 3)                     # must evict (0,2), since (0,1) is pinned
    assert manager.contains(0, 1) and not manager.contains(0, 2) and manager.contains(0, 3)
    manager.unpin_all()
    print("ok test_pin_blocks_eviction")


def test_all_pinned_raises() -> None:
    manager = _mgr(2, EvictionPolicy.ALL_LAYER_TOPK)
    slot0, _ = manager.admit(0, 1); manager.pin(slot0)
    slot1, _ = manager.admit(0, 2); manager.pin(slot1)
    try:
        manager.admit(0, 3)
        assert False, "expected RuntimeError when all slots pinned"
    except RuntimeError:
        pass
    print("ok test_all_pinned_raises")


def test_topk_per_layer_budget() -> None:
    # decode policy with K=2 per layer and a generous pool: each layer keeps only its 2 hottest,
    # evicting WITHIN the layer -- a later layer's admits must never steal an earlier layer's slots.
    manager = _mgr(16, EvictionPolicy.ALL_LAYER_TOPK, topk=2)
    for layer in (0, 1, 2):
        manager.admit(layer, 100); manager.admit(layer, 101)          # each layer fills its budget of 2
    assert manager.occupancy_by_layer() == {0: 2, 1: 2, 2: 2}
    manager.admit(0, 102)                                        # layer0 over budget -> evict layer0's LRU (100)
    assert not manager.contains(0, 100) and manager.contains(0, 101) and manager.contains(0, 102)
    # layers 1 and 2 untouched despite layer0 churning and free slots existing elsewhere
    assert manager.occupancy_by_layer() == {0: 2, 1: 2, 2: 2}
    print("ok test_topk_per_layer_budget")


def test_layer_streaming_evicts_oldest_layer() -> None:
    # window of ~2 layers, 4 slots: fill layer0 (2 experts) + layer1 (2 experts), then layer2 admits
    # must reclaim from the OLDEST layer (layer0), not LRU-within-layer1.
    manager = _mgr(4, EvictionPolicy.LAYER_STREAMING, window=2)
    manager.admit(0, 0); manager.admit(0, 1)            # layer0 resident
    manager.admit(1, 0); manager.admit(1, 1)            # layer1 resident, pool full
    # touch a layer0 expert to make it globally MRU -- streaming must still evict layer0 (oldest layer)
    manager.touch(0, 0)
    manager.admit(2, 0)                     # new layer -> victim from oldest layer (layer0)
    assert not (manager.contains(0, 0) and manager.contains(0, 1)), "a layer0 slot should be evicted"
    assert manager.contains(1, 0) and manager.contains(1, 1), "layer1 (newer) must be untouched"
    assert manager.contains(2, 0)
    occupancy = manager.occupancy_by_layer()
    assert occupancy.get(1) == 2 and occupancy.get(2) == 1
    print("ok test_layer_streaming_evicts_oldest_layer")


def test_streaming_rolls_whole_window() -> None:
    # stream layers 0..5 with 2 experts each, pool holds ~2 layers (4 slots); only recent layers survive
    manager = _mgr(4, EvictionPolicy.LAYER_STREAMING, window=2)
    for layer in range(6):
        for e in (0, 1):
            manager.admit(layer, e)
    resident_layers = set(manager.occupancy_by_layer())
    assert resident_layers <= {4, 5}, f"only the last layers should survive, got {resident_layers}"
    assert manager.num_free() == 0
    print("ok test_streaming_rolls_whole_window")


def test_policy_switch_and_flush() -> None:
    manager = _mgr(4, EvictionPolicy.LAYER_STREAMING, window=2)
    manager.admit(0, 0); manager.admit(1, 0)
    manager.set_policy(EvictionPolicy.ALL_LAYER_TOPK)
    assert manager.policy is EvictionPolicy.ALL_LAYER_TOPK
    manager.flush()
    assert manager.num_free() == 4 and not manager.contains(0, 0) and manager.stats()["resident"] == 0
    print("ok test_policy_switch_and_flush")


def test_stats_shape() -> None:
    manager = _mgr(8, EvictionPolicy.ALL_LAYER_TOPK)
    manager.admit(0, 1); manager.admit(0, 1); manager.admit(0, 2)     # 2 miss, 1 hit
    stats = manager.stats()
    assert stats["resident"] == 2 and stats["hits"] == 1 and stats["misses"] == 2
    assert abs(stats["hit_rate"] - 1 / 3) < 1e-9 and stats["num_slots"] == 8
    print("ok test_stats_shape")


if __name__ == "__main__":
    test_functions = [func for name, func in sorted(globals().items()) if name.startswith("test_")]
    for test_fn in test_functions:
        test_fn()
    print(f"\nALL {len(test_functions)} TESTS PASSED")
