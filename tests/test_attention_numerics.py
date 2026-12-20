import unittest

import numpy as np

from trtopt.attention_numerics import (
    analyze_mla_low_rank_kv_and_absorption,
    audit_all_pad_mask_hazard,
    flash_tiled_online_attention,
    materialized_attention,
)


class AttentionNumericsAndMlaTest(unittest.TestCase):
    def test_online_softmax_tiling_matches_materialized_across_tile_sizes(self):
        rng = np.random.default_rng(99)
        q = rng.normal(0.0, 0.7, size=(73, 32))
        k = rng.normal(0.0, 0.7, size=(151, 32))
        v = rng.normal(0.0, 0.7, size=(151, 48))

        ref = materialized_attention(q, k, v)
        for block_n in (7, 16, 32, 64, 200):
            tiled, stats = flash_tiled_online_attention(q, k, v, block_n=block_n)
            self.assertTrue(stats["all_finite"])
            self.assertLessEqual(np.max(np.abs(tiled - ref)), 1e-13)
            if block_n < 151:
                self.assertLess(stats["sram_tile_memory_ratio"], 0.5)

    def test_all_pad_neg_inf_triggers_nan_while_neg_10000_additive_is_exact_and_finite(self):
        audit = audit_all_pad_mask_hazard(
            seq_len=96, valid_len=29, head_dim=64, additive_pad_value=-10000.0
        )
        self.assertGreater(audit["neg_inf_unprotected_non_finite"], 0)
        self.assertTrue(audit["clean_additive_all_finite"])
        self.assertTrue(audit["exp_neg_10000_underflows_to_exact_zero"])
        self.assertLessEqual(audit["valid_rows_max_abs_vs_sdpa"], 1e-14)

    def test_mla_weight_absorption_identity_and_eckart_young_spectral_bound(self):
        res = analyze_mla_low_rank_kv_and_absorption(
            seq_len=80,
            d_model=128,
            num_heads=8,
            num_gqa_groups=2,
            mla_latent_rank=32,
        )
        self.assertLessEqual(res["mla_weight_absorption_max_abs_error"], 1e-14)
        self.assertTrue(res["eckart_young_bound_holds"])
        self.assertEqual(res["kv_bytes_per_token_per_layer"]["mla_vs_mha_compression_x"], 8.0)
        self.assertEqual(res["kv_bytes_per_token_per_layer"]["mla_vs_gqa_compression_x"], 2.0)


if __name__ == "__main__":
    unittest.main()
