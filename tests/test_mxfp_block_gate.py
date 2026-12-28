from __future__ import annotations

import unittest

import numpy as np

from trtopt.mxfp_block_gate import run_selective_mxfp4_multilabel_gate_study, simulate_mxfp4_block32


class MXFPBlockGateTests(unittest.TestCase):
    def test_ue8m0_deadband_starves_top_e2m1_rings_without_h32_mse2(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.uniform(-2.8, 2.8, size=(32, 128)).astype(np.float32)
        x[:, 0::32] = 6.08  # just above 6.0 * 2^0 -> forces naive UE8M0 scale = 2.0

        rec_naive, top_naive = simulate_mxfp4_block32(x, use_hadamard32=False, scale_mode="amax_ceil")
        rec_h32m, top_h32m = simulate_mxfp4_block32(x, use_hadamard32=True, scale_mode="mse2")

        self.assertEqual(top_naive, 0.0)
        self.assertGreater(top_h32m, 0.02)
        err_naive = float(np.mean((x - rec_naive) ** 2))
        err_h32m = float(np.mean((x - rec_h32m) ** 2))
        self.assertLess(err_h32m, err_naive * 0.65)

    def test_selective_h32_mse2_skip4_recovers_outliers_and_passes_zero_flip_gate(self) -> None:
        res = run_selective_mxfp4_multilabel_gate_study(skip_k=4)
        self.assertEqual(res["outlier_recall"], 1.0)

        c_naive = res["candidates"]["naive_full_mxfp4"]
        c_h32 = res["candidates"]["h32_mse2_full_mxfp4"]
        c_skip4 = res["candidates"]["h32_mse2_skip4_mxfp4"]

        self.assertFalse(c_naive["passes_zero_flip_gate"])
        self.assertGreater(c_naive["max_threshold_flips"], 0)
        self.assertLess(c_h32["rmse"], c_naive["rmse"])
        self.assertLess(c_skip4["rmse"], c_h32["rmse"])
        self.assertEqual(c_skip4["max_threshold_flips"], 0)
        self.assertTrue(c_skip4["passes_zero_flip_gate"])


if __name__ == "__main__":
    unittest.main()
