import json
import os
import tempfile
import unittest

import numpy as np

from trtopt.gate import evaluate_gate
from trtopt.gate import main as gate_main
from trtopt.metrics import compare_arrays, compare_classification_outputs
from trtopt.report import main as report_main

try:
    import onnx
    from onnx import TensorProto, helper

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


class MetricsAndGateTest(unittest.TestCase):
    def test_identical_arrays(self):
        report = compare_arrays(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        self.assertTrue(report["all_finite"])
        self.assertEqual(report["non_finite_candidate"], 0)
        self.assertEqual(report["max_abs_error"], 0.0)
        self.assertEqual(report["changed_elements"], 0)
        self.assertAlmostEqual(report["cosine_similarity"], 1.0)

    def test_detects_error(self):
        report = compare_arrays(np.array([1.0, 0.0]), np.array([1.1, 0.2]))
        self.assertAlmostEqual(report["max_abs_error"], 0.2)
        self.assertEqual(report["changed_elements"], 2)

    def test_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            compare_arrays(np.zeros((2,)), np.zeros((1, 2)))

    def test_nan_candidate_never_bypasses_gate(self):
        ref = np.array([[0.1, 0.8], [0.2, 0.9]], dtype=np.float32)
        cand = np.array([[0.1, np.nan], [0.2, 0.9]], dtype=np.float32)
        metrics = compare_arrays(ref, cand)
        self.assertFalse(metrics["all_finite"])
        self.assertEqual(metrics["non_finite_candidate"], 1)
        failures = evaluate_gate({"metrics": metrics}, max_abs=0.05, max_rel=0.05)
        self.assertTrue(any("non-finite" in item for item in failures))

    def test_classification_parity_zero_flip_and_flip_detection(self):
        ref = np.array([[0.12, 0.88, 0.46], [0.35, 0.54, 0.02]], dtype=np.float32)
        cand_ok = np.array([[0.121, 0.879, 0.455], [0.352, 0.538, 0.021]], dtype=np.float32)
        app_ok = compare_classification_outputs(ref, cand_ok, thresholds=(0.4, 0.5))
        self.assertTrue(app_ok["thresholds"]["0.4000"]["zero_flip"])
        self.assertTrue(app_ok["thresholds"]["0.5000"]["zero_flip"])
        # 0.35 (0.34999999f -> 0.3) vs 0.352 (-> 0.4) is a 1-ulp rounding jump, but 0 multi-ulp mismatch
        self.assertAlmostEqual(app_ok["decimal_jump_rates"]["1dp"], 1.0 / 6.0)
        self.assertEqual(app_ok["decimal_mismatch_rates"]["1dp"], 0.0)
        self.assertEqual(app_ok["top1_agreement"], 1.0)

        cand_flip = cand_ok.copy()
        cand_flip[0, 2] = 0.38  # crosses 0.40 boundary (FN)
        app_flip = compare_classification_outputs(ref, cand_flip, thresholds=(0.4, 0.5))
        self.assertEqual(app_flip["thresholds"]["0.4000"]["false_negatives_vs_ref"], 1)
        self.assertFalse(app_flip["thresholds"]["0.4000"]["zero_flip"])

    def test_cli_end_to_end_report_and_zero_flip_gate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_path = os.path.join(tmpdir, "ref.npy")
            ok_path = os.path.join(tmpdir, "ok.npy")
            bad_path = os.path.join(tmpdir, "bad.npy")
            ok_report = os.path.join(tmpdir, "ok_report.json")
            bad_report = os.path.join(tmpdir, "bad_report.json")

            ref = np.array([[0.10, 0.85], [0.20, 0.60]], dtype=np.float32)
            ok = np.array([[0.102, 0.848], [0.201, 0.598]], dtype=np.float32)
            bad = np.array([[0.102, 0.848], [0.42, 0.598]], dtype=np.float32)
            np.save(ref_path, ref)
            np.save(ok_path, ok)
            np.save(bad_path, bad)

            self.assertEqual(
                report_main(["--reference", ref_path, "--candidate", ok_path, "--thresholds", "0.4,0.5", "--output", ok_report]),
                0,
            )
            self.assertEqual(
                gate_main([ok_report, "--max-abs", "0.01", "--max-rel", "0.05", "--max-label-flips", "0"]),
                0,
            )

            self.assertEqual(
                report_main(["--reference", ref_path, "--candidate", bad_path, "--thresholds", "0.4,0.5", "--output", bad_report]),
                0,
            )
            self.assertEqual(
                gate_main([bad_report, "--max-abs", "0.5", "--max-rel", "2.0", "--max-label-flips", "0"]),
                1,
            )
            with open(ok_report, "r", encoding="utf-8") as handle:
                saved = json.load(handle)
            self.assertIn("application_metrics", saved)


@unittest.skipUnless(HAS_ONNX, "onnx package not installed in current interpreter")
class OnnxPolicyAuditTest(unittest.TestCase):
    def test_detects_isnan_fmha_blocker_and_selective_qdq(self):
        from trtopt.onnx_policy import inspect_model

        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        w1_q = helper.make_tensor("w1_q", TensorProto.INT8, [4, 4], [1] * 16)
        scale = helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1])
        zp = helper.make_tensor("zp", TensorProto.INT8, [], [0])
        w2_fp = helper.make_tensor("w2_fp", TensorProto.FLOAT, [4, 4], [0.25] * 16)
        zeros = helper.make_tensor("zeros", TensorProto.FLOAT, [2, 4], [0.0] * 8)

        nodes = [
            helper.make_node("DequantizeLinear", ["w1_q", "scale", "zp"], ["w1_dq"], name="dq_w1"),
            helper.make_node("MatMul", ["x", "w1_dq"], ["h1"], name="quant_proj"),
            helper.make_node("Softmax", ["h1"], ["sm"], axis=-1, name="softmax"),
            helper.make_node("IsNaN", ["sm"], ["nan_mask"], name="sdpa_isnan"),
            helper.make_node("Where", ["nan_mask", "zeros", "sm"], ["sm_safe"], name="sdpa_where"),
            helper.make_node("MatMul", ["sm_safe", "w2_fp"], ["y"], name="outlier_mlp_wo"),
        ]
        graph = helper.make_graph(nodes, "audit_test", [x], [y], [w1_q, scale, zp, w2_fp, zeros])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "model.onnx")
            onnx.save(model, model_path)
            info = inspect_model(model_path, "auto")
            self.assertEqual(info["selected_precision"], "int8")
            audit = info["graph_audit"]
            self.assertEqual(audit["linear_ops_total"], 2)
            self.assertEqual(audit["linear_ops_quantized"], 1)
            self.assertEqual(audit["linear_ops_exempt_fp16_fp32"], ["outlier_mlp_wo"])
            self.assertTrue(audit["fmha_fusion_blockers"]["blocks_trt_fmha"])


if __name__ == "__main__":
    unittest.main()
