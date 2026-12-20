import unittest

import numpy as np

from trtopt.vector_prefilter import (
    ContentHashResultCache,
    MultiTenantFlatIndex,
    SearchHit,
    TenantScope,
    run_crowding_benchmark,
)


class TestMultiTenantVectorPrefilter(unittest.TestCase):
    def test_crowding_collapses_legacy_and_prefilter_restores_recall(self) -> None:
        report = run_crowding_benchmark(
            num_background=1024,
            dim=32,
            crowding_levels=(5, 15, 50),
            tombstones_per_case=12,
            trials_per_level=30,
            nearest_k=10,
            overfetch_k=200,
            seed=42,
        )
        levels = report["levels"]
        for key in ("N=5", "N=15", "N=50"):
            entry = levels[key]
            self.assertEqual(entry["legacy_recall_hits"], 0)
            self.assertGreaterEqual(entry["prefiltered_recall_hits"], 29)
            self.assertEqual(entry["foreign_tenant_leakage"], 0)
            self.assertEqual(entry["tombstone_leakage"], 0)
            self.assertEqual(entry["lock_overlap_violations"], 0)

    def test_empty_index_shortcut_and_overfetch_clamping(self) -> None:
        index = MultiTenantFlatIndex(dim=16)
        scope = TenantScope(org="org_a")
        q = np.zeros((16,), dtype=np.float32)
        self.assertEqual(index.search_prefiltered(q, scope, nearest_k=10), [])
        self.assertEqual(index.clamp_overfetch_k(10, 5), 20)
        self.assertEqual(index.clamp_overfetch_k(10, 200), 200)
        self.assertEqual(index.clamp_overfetch_k(10, 5000), 1024)

    def test_content_hash_cache_poisoning_prevented_by_tenant_scoping(self) -> None:
        scope_a = TenantScope(org="org_a", app_id="app1")
        scope_b = TenantScope(org="org_b", app_id="app1")
        hit_a = SearchHit(vec_id=1, digest="img_digest_1", l2_distance=0.12, scope=scope_a)

        unsafe_cache = ContentHashResultCache(tenant_scoped=False)
        unsafe_cache.put("query_md5_xyz", scope_a, [hit_a])
        # Unsafe MD5-only cache leaks tenant A's hit into tenant B!
        poisoned = unsafe_cache.get("query_md5_xyz", scope_b)
        self.assertIsNotNone(poisoned)
        self.assertEqual(poisoned[0].scope, scope_a)

        safe_cache = ContentHashResultCache(tenant_scoped=True)
        safe_cache.put("query_md5_xyz", scope_a, [hit_a])
        self.assertIsNone(safe_cache.get("query_md5_xyz", scope_b))
        self.assertEqual(len(safe_cache.get("query_md5_xyz", scope_a)), 1)


if __name__ == "__main__":
    unittest.main()
