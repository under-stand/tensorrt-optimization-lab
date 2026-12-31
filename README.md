# TensorRT Optimization Lab

Reproducible **precision-versus-throughput quality gates** and **ONNX graph fusion diagnostics** for TensorRT deployments.

Instead of treating `"turn on --fp16 / --fp8"` as an optimization strategy, this repository enforces a strict two-stage promotion contract:
1. **Graph & Numerical Integrity Gate**: audit ONNX graphs for TensorRT FlashAttention (`FMHA`) fusion blockers (`IsNaN + Where` post-Softmax guards, fused `Wqkv` head-split hazards) and selective Q/DQ coverage (INT8 / FP8 `E4M3FN` with outlier layer exemption), then verify candidate outputs for **strict finiteness (`NaN/Inf` immunity)**, `max_abs`, `max_rel`, `RMSE`, and `cosine_similarity`.
2. **Application-Level Zero-Flip Gate**: verify that precision reduction produces **zero decision-boundary label flips** across operating thresholds (e.g., `0.40`, `0.50`) and bounded decimal-rounding jump rates (`1dp..4dp`) on frozen reference fixtures before promoting an engine.

## Repository Structure

```text
tensorrt-optimization-lab/
  trtopt/
    metrics.py       # Finite-aware tensor error metrics + multi-label threshold flip & decimal jump-rate parity
    report.py        # CLI JSON report generator (--thresholds for application-level parity)
    gate.py          # CI promotion gate (NaN trap prevention, max_abs/max_rel, --max-label-flips, --max-1dp-jump-rate)
    onnx_policy.py   # ONNX graph auditor: FP8/INT8/FP16 policy, FMHA IsNaN blocker detection, selective Q/DQ coverage
    sensitivity.py        # SVD / condition-number / exact OCP FLOAT8E4M3FN crest-factor sensitivity & skip-k selector
    attention_numerics.py # FlashAttention online-softmax tiling, -10000 vs -inf PAD hazard, and GQA/MLA low-rank absorption
    vector_prefilter.py   # Multi-tenant FP16 flat vector search crowding study: overfetch prefilter, lock splitting & cache isolation
    mxfp_block_gate.py    # Blackwell OCP Block-32 MXFP4 (E2M1 + UE8M0) octave deadband, H_32 + MSE2 rescue & skip-k zero-flip gate
    scale_and_e8m0_integrity.py # E8M0 Inf/NaN->255 propagation, bit-level sub-byte TMA alignment & Fisher Δδ²/ΔB budget allocator
  scripts/
    make_fixture.py             # Basic tensor perturbation fixture
    make_multilabel_fixture.py  # 26x27 multi-label Gold fixture (selective FP8 skip4 vs naive full FP8)
    run_trtexec.sh              # Explicit trtexec benchmark wrapper recording exact CLI, shapes, and logs
  results/
    epoch4-l20/                 # Real NVIDIA L20 TensorRT 8.5.1 vision precision study (FP16 vs FP32 vs TF32 vs Mixed)
    modernbert-trt10-fmha-fp8/  # Real RTX PRO 5000 TensorRT 10.14.1 ModernBERT-22L FMHA (154/154) & skip4 FP8 study
    multilabel-gate/            # Reproducible zero-flip vs boundary-flip gate reports
  tests/
    test_metrics.py             # Unit & CLI end-to-end tests
    test_sensitivity.py         # SVD / FLOAT8E4M3FN crest-factor & skip-k tests
    test_attention_numerics.py  # Online-softmax tiling, -10000 vs -inf PAD & GQA/MLA absorption tests
    test_vector_prefilter.py    # Multi-tenant crowding recall, lock-split & cache-isolation tests
    test_mxfp_block_gate.py     # Blackwell OCP Block-32 MXFP4 deadband & H_32+MSE2 zero-flip gate tests
    test_scale_and_e8m0_integrity.py # E8M0 Inf/NaN sentinel, sub-byte bit alignment & Fisher Δδ²/ΔB allocator tests
```

## Quick Start

Run the unit test suite and reproduce both passing (`selective FP8 skip4`) and rejected (`naive full FP8`) multi-label promotion gates locally:

```bash
python3 -m unittest discover -s tests -v

# Generate 26x27 multi-label Gold & candidate fixtures
python3 scripts/make_multilabel_fixture.py --output-dir results/multilabel-gate

# 1) Selective FP8 candidate (outlier MLP layers kept in FP16) -> PASSES strict zero-flip gate
python3 -m trtopt.report \
  --reference results/multilabel-gate/fp32_gold.npy \
  --candidate results/multilabel-gate/fp8_skip4_candidate.npy \
  --thresholds 0.4,0.5 \
  --output results/multilabel-gate/report_fp8_skip4.json

python3 -m trtopt.gate results/multilabel-gate/report_fp8_skip4.json \
  --max-abs 0.015 --max-rel 0.08 --min-cosine 0.9999 --max-label-flips 0

# 2) Naive full-graph FP8 candidate -> REJECTED due to decision-boundary label flips
python3 -m trtopt.report \
  --reference results/multilabel-gate/fp32_gold.npy \
  --candidate results/multilabel-gate/fp8_naive_all_candidate.npy \
  --thresholds 0.4,0.5 \
  --output results/multilabel-gate/report_fp8_naive.json

python3 -m trtopt.gate results/multilabel-gate/report_fp8_naive.json \
  --max-abs 0.50 --max-rel 2.0 --max-label-flips 0
```

Inspect an ONNX model for precision policy, selective Q/DQ exemptions, and TensorRT FMHA blockers, or run the 132-MatMul SVD / `FLOAT8E4M3FN` crest-factor sensitivity study (`skip4`):

```bash
python3 -m trtopt.onnx_policy model.onnx --precision auto
python3 -m trtopt.sensitivity --skip-k 4 --output results/multilabel-gate/sensitivity_skip4.json
python3 -m trtopt.attention_numerics --output results/multilabel-gate/attention_numerics.json
python3 -m trtopt.vector_prefilter --output results/multilabel-gate/vector_prefilter.json
python3 -m trtopt.mxfp_block_gate --skip-k 4 --output results/multilabel-gate/mxfp_block_gate.json
python3 -m trtopt.scale_and_e8m0_integrity --output results/multilabel-gate/scale_and_e8m0.json
```

## Included Production Case Studies

1. **[ModernBERT-22L + LWAN27 on TensorRT 10.14.1 (`results/modernbert-trt10-fmha-fp8/EXPERIMENT.md`)](results/modernbert-trt10-fmha-fp8/EXPERIMENT.md)**
   * Decomposing fused `Wqkv` (`Split3`, `max_abs = 3.63e-08`) and replacing `IsNaN + Where` guards with `-10000.0` additive masks unlocked **154/154 `_gemm_mha_v2` FlashAttention fusions** across 22 layers x 7 buckets, shrinking `4x1536` activation memory from **`566 MB` to `104 MB` (-81.6%)** and lifting C++ service throughput from **`752 QPS` to `1,904.1 QPS`**.
   * Exempting 4 outlier `mlp.Wo` projections (`128/132` FP8 `E4M3FN`) pushed service throughput to **`2,559.5 QPS` (P50 `10.13 ms`)** with **0 Gold label flips** and bit-exact (`0.0`) CUDA Graph parity for short buckets (`T <= 128`).
2. **[Vision Detection Precision Study on NVIDIA L20 (`results/epoch4-l20/EXPERIMENT.md`)](results/epoch4-l20/EXPERIMENT.md)**
   * Compares FP16 (`2.475 ms`, `403.7 QPS`), strict FP32 no-TF32 (`4.409 ms`, `226.7 QPS`), TF32 (`3.918 ms`), and targeted mixed precision (`3.113 ms`, `321.0 QPS`) with FP32 underflow protection.

## Running `trtexec` Benchmarks on a GPU Host

```bash
ENGINE_PRECISION=fp16 bash scripts/run_trtexec.sh model.onnx results/fp16
TRT_SHAPES=input:1x3x640x640 ENGINE_PRECISION=fp16 bash scripts/run_trtexec.sh model.onnx results/fp16-dynamic
```
