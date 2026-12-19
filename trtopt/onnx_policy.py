from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Set


def _detect_qdq_dtypes(model: Any, onnx_mod: Any) -> Set[str]:
    """Identify whether Q/DQ nodes target FP8 (E4M3FN/E5M2) or INT8."""
    tensor_proto = onnx_mod.TensorProto
    fp8_codes = set()
    for attr_name in ("FLOAT8E4M3FN", "FLOAT8E5M2", "FLOAT8E4M3FNUZ", "FLOAT8E5M2FNUZ"):
        val = getattr(tensor_proto, attr_name, None)
        if val is not None:
            fp8_codes.add(val)
    int8_codes = {tensor_proto.INT8, tensor_proto.UINT8}

    init_dtypes = {init.name: init.data_type for init in model.graph.initializer}
    value_dtypes = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output)
        if vi.type.HasField("tensor_type")
    }

    kinds: Set[str] = set()
    for node in model.graph.node:
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        for attr in node.attribute:
            if attr.name == "to":
                if attr.i in fp8_codes:
                    kinds.add("fp8")
                elif attr.i in int8_codes:
                    kinds.add("int8")
        if len(node.input) >= 3 and node.input[2]:
            zp_dtype = init_dtypes.get(node.input[2]) or value_dtypes.get(node.input[2])
            if zp_dtype in fp8_codes:
                kinds.add("fp8")
            elif zp_dtype in int8_codes:
                kinds.add("int8")
        for out_name in node.output:
            out_dtype = value_dtypes.get(out_name)
            if out_dtype in fp8_codes:
                kinds.add("fp8")
            elif out_dtype in int8_codes:
                kinds.add("int8")
    if not kinds and any(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in model.graph.node):
        kinds.add("int8")
    return kinds


def _audit_graph_hazards(model: Any) -> Dict[str, Any]:
    """Audit common TensorRT 10 Transformer fusion blockers and selective Q/DQ coverage.

    Specifically checks:
    1. Post-Softmax ``IsNaN`` / ``Where`` guards emitted by PyTorch SDPA export, which break
       TensorRT Myelin FlashAttention (``_gemm_mha_v2``) fusion into O(T^2) materialized attention.
    2. Fused 3-way QKV projections (``MatMul -> Reshape -> Split/Slice/Gather``) that may trigger
       head-interleaving mismatches unless decomposed into independent ``Wq / Wk / Wv`` projections.
    3. Selective Q/DQ linear coverage (e.g., exempting outlier ``mlp.Wo`` layers in FP8).
    """
    nodes = list(model.graph.node)
    producer_by_tensor = {}
    consumers_by_tensor: Dict[str, List[Any]] = {}
    for node in nodes:
        for out in node.output:
            if out:
                producer_by_tensor[out] = node
        for inp in node.input:
            if inp:
                consumers_by_tensor.setdefault(inp, []).append(node)

    isnan_nodes = [n.name or "<unnamed_isnan>" for n in nodes if n.op_type == "IsNaN"]
    where_after_isnan = []
    for n in nodes:
        if n.op_type == "Where" and n.input:
            cond_prod = producer_by_tensor.get(n.input[0])
            if cond_prod is not None and cond_prod.op_type == "IsNaN":
                where_after_isnan.append(n.name or "<unnamed_where>")

    fused_qkv_candidates = []
    linear_nodes = [n for n in nodes if n.op_type in ("MatMul", "Gemm")]
    quantized_linear_names = []
    exempt_linear_names = []

    for lin in linear_nodes:
        lin_name = lin.name or (lin.output[0] if lin.output else "<unnamed_linear>")
        has_dq_input = any(
            (producer_by_tensor.get(inp) is not None and producer_by_tensor[inp].op_type == "DequantizeLinear")
            for inp in lin.input
        )
        if has_dq_input:
            quantized_linear_names.append(lin_name)
        else:
            exempt_linear_names.append(lin_name)

        # Heuristic for fused QKV: Linear -> Reshape -> Split (3 outputs)
        for out in lin.output:
            for c1 in consumers_by_tensor.get(out, []):
                if c1.op_type == "Reshape":
                    for r_out in c1.output:
                        for c2 in consumers_by_tensor.get(r_out, []):
                            if c2.op_type == "Split" and len(c2.output) == 3:
                                fused_qkv_candidates.append(lin_name)

    has_any_qdq = len(quantized_linear_names) > 0
    return {
        "linear_ops_total": len(linear_nodes),
        "linear_ops_quantized": len(quantized_linear_names),
        "linear_ops_exempt_fp16_fp32": exempt_linear_names if has_any_qdq else [],
        "fmha_fusion_blockers": {
            "isnan_nodes": len(isnan_nodes),
            "isnan_where_guards": len(where_after_isnan),
            "blocks_trt_fmha": len(isnan_nodes) > 0 or len(where_after_isnan) > 0,
        },
        "fused_qkv_split3_candidates": fused_qkv_candidates,
    }


def inspect_model(path: str, requested_precision: str = "auto") -> Dict[str, Any]:
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model)
    op_types = [node.op_type for node in model.graph.node]
    qdq_count = sum(1 for op in op_types if op in ("QuantizeLinear", "DequantizeLinear"))
    has_qdq = qdq_count > 0
    qdq_kinds = _detect_qdq_dtypes(model, onnx) if has_qdq else set()

    precision = requested_precision
    if requested_precision == "auto":
        if "fp8" in qdq_kinds:
            precision = "fp8"
            reason = "FP8 Q/DQ graph -> FP8"
        elif has_qdq:
            precision = "int8"
            reason = "Q/DQ graph -> INT8"
        else:
            precision = "fp16"
            reason = "non-Q/DQ graph -> FP16"
    else:
        reason = "explicit override"

    audit = _audit_graph_hazards(model)
    return {
        "path": path,
        "ir_version": model.ir_version,
        "opset_imports": [item.version for item in model.opset_import],
        "nodes": len(model.graph.node),
        "qdq_nodes": qdq_count,
        "qdq_kinds": sorted(qdq_kinds),
        "selected_precision": precision,
        "policy_reason": reason,
        "graph_audit": audit,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect ONNX graph, choose conversion policy, and audit TensorRT fusion hazards"
    )
    parser.add_argument("model")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "fp8", "int8"), default="auto")
    args = parser.parse_args(argv)
    print(json.dumps(inspect_model(args.model, args.precision), ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
