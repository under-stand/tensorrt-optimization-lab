from __future__ import annotations

import unittest

import numpy as np

from trtopt.scale_and_e8m0_integrity import (
    allocate_mixed_precision_budget,
    audit_subbyte_tma_alignment,
    check_e8m0_nonfinite_propagation,
    default_demo_layers,
    encode_ue8m0_block_scales,
    is_tma_16b_aligned_exact_bits,
)


class ScaleAndE8M0IntegrityTests(unittest.TestCase):
    def test_e8m0_propagates_inf_and_nan_to_255_sentinel(self) -> None:
        rep = check_e8m0_nonfinite_propagation()
        self.assertEqual(rep["buggy_missed_nonfinite_rows"], 3)
        self.assertTrue(rep["fixed_propagated_all_nonfinite_rows"])
        self.assertEqual(rep["fixed_scales"][1:], [255, 255, 255])

    def test_e8m0_finite_block_scales_match_power_of_two_ceiling(self) -> None:
        # amax=448.0 -> ratio=1.0 -> 2^0 -> bias 127
        # amax=896.0 -> ratio=2.0 -> 2^1 -> bias 128
        x = np.array([[448.0, 0.0], [896.0, -1.0]], dtype=np.float32)
        u = encode_ue8m0_block_scales(x, dtype_max=448.0)
        self.assertEqual([int(v) for v in u], [127, 128])

    def test_subbyte_fp4_tma_alignment_catches_31_and_127_false_positives(self) -> None:
        rows = {r["fp4_elements"]: r for r in audit_subbyte_tma_alignment()}
        self.assertTrue(rows[31]["false_positive"])
        self.assertTrue(rows[127]["false_positive"])
        self.assertFalse(rows[32]["false_positive"])
        self.assertTrue(rows[32]["exact_bit_check"])
        self.assertTrue(rows[128]["exact_bit_check"])

    def test_subbyte_alignment_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            is_tma_16b_aligned_exact_bits(-1, 4)
        with self.assertRaises(ValueError):
            is_tma_16b_aligned_exact_bits(32, 0)

    def test_fisher_delta_mse_per_byte_beats_naive_unweighted_mse(self) -> None:
        layers = default_demo_layers()
        base_bytes = sum(int(round(l.num_params * 4.25 / 8.0)) for l in layers)
        budget = base_bytes + 4_200_000
        plans = allocate_mixed_precision_budget(layers, budget_bytes=budget)
        fp = plans["fisher_delta_mse_per_byte"]
        nm = plans["naive_unweighted_mse"]
        u4 = plans["uniform_mxfp4"]
        self.assertLess(fp.weighted_mse, nm.weighted_mse)
        self.assertLess(nm.weighted_mse, u4.weighted_mse)
        self.assertLessEqual(fp.used_bytes, budget)
        self.assertEqual(fp.assignments["mlp_wo_outlier_L14"], "mxfp8")
        self.assertEqual(nm.assignments["mlp_wo_mid_L10"], "mxfp8")

    def test_budget_below_uniform_mxfp4_raises(self) -> None:
        with self.assertRaises(ValueError):
            allocate_mixed_precision_budget(default_demo_layers(), budget_bytes=1024)


if __name__ == "__main__":
    unittest.main()
