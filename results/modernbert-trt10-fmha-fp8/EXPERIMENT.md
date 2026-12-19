# ModernBERT-22L + LWAN27 TensorRT 10.14 FMHA & Selective FP8 Case Study

Date: 2026-12-15

This report documents a sanitized production optimization waterfall on a
22-layer ModernBERT encoder (`d=768`, 12 heads, alternating 128-token local
window and every-3rd-layer global attention, 256k BPE) paired with a 27-head
label-wise attention pooling classifier (`LWAN27`, `<=1400` codepoints / `<=1536`
tokens).

It illustrates why **graph surgery + fusion verification + application-level
zero-flip gates** matter more than blindly toggling `--fp16` or `--fp8`.

## Protocol

* Hardware: NVIDIA RTX PRO 5000 Blackwell (`sm_120`, 48 GiB)
* Software: CUDA 13, TensorRT 10.14.1, single unified base container for engine build and C++17 Thrift/IE service
* Dynamic Buckets: 7 length profiles tailored to 669M production requests (`max_seq` in `{32, 64, 128, 256, 512, 1024, 1536}`; ThreadLocal CUDA Graph enabled for `T <= 128` covering 76.1% of traffic)
* Promotion Gate:
  1. Engine inspector `fmha_hits == 154` (22 layers x 7 profiles = 100% FlashAttention `_gemm_mha_v2` fusion)
  2. 26 IEEE FP32 Gold cases (`T=1..1400`, truncation boundaries, extreme `1363 vs 8` padded batches): **0 non-finite values, 0 label flips** at operating thresholds `0.40` and `0.50`
  3. 4-benchmark multi-label regression suite (`le1400`, `cal150`, `hard200`, `nat3k`)

## Step-by-Step Optimization Waterfall

### 1. Graph Surgery A — Decomposing Fused `Wqkv` into `Split3` (`Wq / Wk / Wv`)
* **Failure mode**: Direct TensorRT 10 parsing of ModernBERT's fused `Wqkv [768, 2304] -> Reshape -> Unbind` path caused head-interleaving mismatches and accuracy collapse.
* **Fix**: Decomposed `Wqkv` at export time into three independent `[768, 768]` projections.
* **Parity**: CPU/GPU FP32 export versus PyTorch SDPA achieved `max_abs_error = 3.63e-08` (`5.59e-09` on extreme `1363 vs 8` padded batch).

### 2. Graph Surgery B — Removing `IsNaN + Where` Guards to Unlock 100% FMHA Fusion
* **Failure mode**: PyTorch SDPA ONNX export inserts `IsNaN + Where` post-Softmax nodes to guard all-`-inf` padding rows. Those nodes broke TensorRT 10 Myelin FlashAttention fusion, falling back to materialized `O(T^2)` attention (`566 MB` activation memory at `4x1536`).
* **Fix**: Replaced `-inf` + `IsNaN` guards with finite `-10000.0` additive attention masking across encoder and LWAN27 pooling layers.
* **Impact**: Unlocked **154/154 `_gemm_mha_v2` (FMHA) fusions**, cutting Profile-6 (`4x1536`) activation memory from **`566 MB` to `104 MB` (-81.6%)** and lifting end-to-end C++ service throughput on real length distribution (`w=2, c=32`) from **`752 QPS` to `1,904.1 QPS` (+153%)**.

### 3. Selective FP8 Quantization (`real512_skip4`)
* **Policy**: Calibrated symmetric `FLOAT8E4M3FN` Q/DQ across all 132 linear `MatMul` ops using 512 real samples, while **exempting 4 outlier `mlp.Wo` down-projection layers** (`128/132` quantized in FP8; Embeddings, FMHA, and LWAN27 heads kept in FP16/FP32).

## End-to-End Service & Quality Results

| Configuration | FMHA Hits | `4x1536` Engine Latency | Real-Distribution C++ Service QPS | Latency (P50 / P99) | Steady VRAM | `le1400` Micro-F1 (`@0.40`) | `nat3k` Theme F1 (`@0.40`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Export (no FMHA, FP16) | 0 / 154 | — | ~752.0 QPS | — | >3.7 GiB (566 MB act) | — | — |
| Split3 + FMHA-Clean (TRT FP16, `w=2`) | 154 / 154 | 14.39 ms | 1,904.1 QPS | 12.58 / 63.19 ms | 3,214 MiB (104 MB act) | 0.9097 | 0.8551 |
| Split3 + FMHA-Clean (TRT BF16, `w=2`) | 154 / 154 | 16.49 ms | 1,898.6 QPS | 12.68 / 62.72 ms | 2,715 MiB | — | — |
| **Selective FP8 (`skip4`, `w=2`)** | **154 / 154** | **14.64 ms** | **2,180.2 QPS** | **11.32 / 53.15 ms** | **2,727 MiB** | **0.9090** | **0.8581** |
| **Selective FP8 (`skip4`, `w=4`)** | **154 / 154** | **14.64 ms** | **2,559.5 QPS** | **10.13 / 42.03 ms** | **2,727 MiB** | **0.9090** | **0.8581** |

*PyTorch FP32 SDPA reference on the same frozen benchmarks*: `le1400` Micro-F1 `0.9104`, `nat3k` Theme F1 `0.8551`. CUDA Graph replay (`T <= 128`) matched Eager execution bit-for-bit (`max_abs_error = 0.0`).
