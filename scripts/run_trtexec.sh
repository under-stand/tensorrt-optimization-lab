#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: ENGINE_PRECISION=fp16|int8 $0 MODEL.onnx OUTPUT_DIR" >&2
  exit 2
fi

MODEL="$1"
OUTPUT_DIR="$2"
PRECISION="${ENGINE_PRECISION:-fp16}"
TRTEXEC="${TRTEXEC:-trtexec}"
if [[ "$TRTEXEC" == */* ]]; then
  [[ -x "$TRTEXEC" ]]
else
  command -v "$TRTEXEC" >/dev/null 2>&1
fi || {
  echo "trtexec is required; set TRTEXEC to an executable path" >&2
  exit 127
}
if [[ -n "${TRT_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${TRT_LIBRARY_PATH}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
mkdir -p "$OUTPUT_DIR"
case "$PRECISION" in
  fp32) FLAGS=() ;;
  fp16) FLAGS=(--fp16) ;;
  int8) FLAGS=(--int8) ;;
  *) echo "unsupported precision: $PRECISION" >&2; exit 2 ;;
esac
SHAPE_FLAGS=()
if [[ -n "${TRT_SHAPES:-}" ]]; then
  SHAPE_FLAGS+=("--shapes=${TRT_SHAPES}")
fi
printf '%q ' "$TRTEXEC" --onnx="$MODEL" --saveEngine="$OUTPUT_DIR/model.plan" "${FLAGS[@]}" "${SHAPE_FLAGS[@]}" > "$OUTPUT_DIR/command.txt"
printf '\n' >> "$OUTPUT_DIR/command.txt"
"$TRTEXEC" --onnx="$MODEL" --saveEngine="$OUTPUT_DIR/model.plan" \
  --dumpProfile --separateProfileRun --exportTimes="$OUTPUT_DIR/times.json" \
  "${FLAGS[@]}" "${SHAPE_FLAGS[@]}" 2>&1 | tee "$OUTPUT_DIR/trtexec.log"
printf '%s\n' "$PRECISION" > "$OUTPUT_DIR/precision.txt"
