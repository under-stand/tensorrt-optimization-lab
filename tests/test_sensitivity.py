import unittest

import numpy as np

from trtopt.sensitivity import (
    FP8_E4M3FN_MAX,
    analyze_linear_layer_fp8,
    quantize_dequantize_fp8_e4m3,
    run_synthetic_encoder_skip4_study,
)


class SensitivityAndNlaPerturbationTest(unittest.TestCase):
    def test_e4m3fn_exact_grid_and_saturation_at_448(self):
        x = np.array([-600.0, -448.0, 0.0, 1.0, 1.125, 448.0, 600.0], dtype=np.float64)
        q, scale = quantize_dequantize_fp8_e4m3(x, amax=448.0)
        self.assertAlmostEqual(scale, 1.0, places=12)
        np.testing.assert_allclose(
            q, np.array([-448.0, -448.0, 0.0, 1.0, 1.125, 448.0, FP8_E4M3FN_MAX])
        )

    def test_sink_super_activation_drives_e4m3_subnormal_underflow_and_respects_trefethen_bound(self):
        rng = np.random.default_rng(42)
        w = rng.normal(0.0, 0.2, size=(32, 64))
        x_smooth = rng.normal(0.0, 0.04, size=(32, 64))
        x_outlier = x_smooth.copy()
        # One rare BOS/sink row carries a super-activation > 10^5x normal content scale,
        # forcing static tensor scale s_X = amax/448 to push content rows deep into E4M3 subnormals/zero!
        x_outlier[0, 0] = 6000.0

        rep_smooth = analyze_linear_layer_fp8("smooth", w, x_smooth)
        rep_outlier = analyze_linear_layer_fp8("outlier", w, x_outlier)

        self.assertTrue(rep_smooth["bound_holds"])
        self.assertTrue(rep_outlier["bound_holds"])
        self.assertGreater(rep_outlier["e4m3_subnormal_underflow_fraction"], 0.70)
        self.assertLess(rep_smooth["e4m3_subnormal_underflow_fraction"], 0.05)
        self.assertGreater(
            rep_outlier["per_token_rel_error_p95"],
            4.0 * rep_smooth["per_token_rel_error_p95"],
        )

    def test_132_layer_selective_skip4_identifies_mlp_wo_outliers_and_cuts_flips(self):
        study = run_synthetic_encoder_skip4_study(
            num_blocks=22,
            hidden_dim=48,
            num_labels=27,
            num_samples=40,
            outlier_blocks=(3, 9, 15, 20),
            skip_k=4,
            seed=202612,
        )
        self.assertEqual(study["total_linear_layers"], 132)
        self.assertEqual(study["fp8_quantized_layers"], 128)
        self.assertTrue(study["all_perturbation_bounds_hold"])

        expected_outliers = {
            "layer.3.mlp.Wo",
            "layer.9.mlp.Wo",
            "layer.15.mlp.Wo",
            "layer.20.mlp.Wo",
        }
        self.assertEqual(set(study["selected_exempt_layers"]), expected_outliers)

        self.assertLess(
            study["selective_fp8_skip4"]["rmse_prob_error"],
            0.35 * study["naive_full_fp8"]["rmse_prob_error"],
        )
        self.assertGreater(
            study["naive_full_fp8"]["flips_at_0.40"] + study["naive_full_fp8"]["flips_at_0.50"],
            study["selective_fp8_skip4"]["flips_at_0.40"]
            + study["selective_fp8_skip4"]["flips_at_0.50"],
        )


if __name__ == "__main__":
    unittest.main()
