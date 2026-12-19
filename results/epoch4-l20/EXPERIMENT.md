# L20 TensorRT Precision Experiment

Date: 2026-08-11

This report summarizes an existing L20 diagnosis run. It is kept as a
portfolio artifact because the original ONNX model, TensorRT plans, layer
inspection JSON, and `trtexec` logs are still available under
`trt_epoch4_diagnosis_20260811/` in the workspace. The values below were
parsed from the original logs; they were not regenerated during this session.

## Protocol

* Hardware: NVIDIA L20
* TensorRT: 8.5.1 (`TensorRT v8501`)
* Model: `epoch4.onnx`
* Input: `images:Nx3x512x512`, batch 1 and 2
* Warmup: 1,000 iterations
* Measurement: 3 seconds, 100 iterations, CUDA Graph enabled
* Data transfers: disabled, so these are engine GPU/host execution numbers,
  not end-to-end service latency

Command shape from the source logs:

```text
trtexec --loadEngine=epoch4_l20_fp16.plan \
  --shapes=images:1x3x512x512 --warmUp=1000 --duration=3 \
  --iterations=100 --useCudaGraph --noDataTransfers
```

## Results

| Precision | Batch | Mean latency | Throughput |
| --- | ---: | ---: | ---: |
| FP16 | 1 | 2.47493 ms | 403.737 qps |
| FP16 | 2 | 3.06239 ms | 326.339 qps |
| FP32, no TF32 | 1 | 4.40852 ms | 226.737 qps |
| FP32, no TF32 | 2 | 6.46603 ms | 154.609 qps |
| TF32 | 1 | 3.91805 ms | 255.106 qps |
| TF32 | 2 | 5.96346 ms | 167.634 qps |
| Mixed with FP32 underflow protection | 1 | 3.11294 ms | 321.046 qps |
| Mixed with FP32 underflow protection | 2 | 4.24177 ms | 235.644 qps |

Relative to the FP32 no-TF32 baseline, FP16 reduced latency by 43.86% at
batch 1 and 52.64% at batch 2. The mixed strategy reduced latency by 29.39%
and 34.40%, respectively, while retaining selected FP32 paths for numerical
stability. TF32 provided a smaller 11.13% and 7.77% latency reduction.

## Engineering conclusion

The useful optimization was not simply "turn on FP16": the diagnosis compared
FP16, FP32, TF32, and a targeted mixed-precision plan, then inspected layer
formats and investigated numerical underflow. FP16 was the fastest candidate
in this isolated engine benchmark; the mixed plan was a practical fallback
when the accuracy gate or production outputs rejected full FP16.

This artifact must be paired with application-level output comparison before
promotion. The `trtexec` runs used random inputs and disabled data transfers,
and therefore do not by themselves prove detection quality or online QPS.

## Reproduction note

The workspace still contains the TensorRT 8.5.1 binary, but the current host
does not have its required cuDNN 8 runtime library. The available containers
have newer TensorRT Python bindings but no `trtexec` executable. Replaying the
historical command requires the original TensorRT 8.5/cuDNN 8 environment;
this report intentionally does not substitute a different runtime.
