#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

host="${C2M_SIDECAR_HOST:-127.0.0.1}"
case "$(uname -s)" in
  Darwin) backend="${C2M_SIDECAR_BACKEND:-mlx}" ;;
  *) backend="${C2M_SIDECAR_BACKEND:-vllm}" ;;
esac

paddle="${C2M_PADDLE_MODEL:-PaddlePaddle/PaddleOCR-VL-1.8}"
case "$backend" in
  mlx)
    glm="${C2M_GLM_MODEL:-mlx-community/GLM-OCR-bf16}"
    describer="${C2M_DESCRIBER_MODEL:-mlx-community/Qwen4-35B-A3B-4bit}"
    teacher="${C2M_TEACHER_MODEL:-mlx-community/gemma-4-26B-A4B-it-qat-4bit}"
    judge="${C2M_JUDGE_MODEL:-mlx-community/Qwen4-35B-A3B-4bit}"
    paddle_concurrency="${C2M_PADDLE_CONCURRENCY:-1}"
    reader_backend=mlx-vlm-server
    uv sync --frozen --quiet ;;
  vllm)
    glm="${C2M_GLM_MODEL:-zai-org/GLM-OCR}"
    describer="${C2M_DESCRIBER_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
    teacher="${C2M_TEACHER_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
    judge="${C2M_JUDGE_MODEL:-google/gemma-4-26B-A4B-it}"
    paddle_concurrency="${C2M_PADDLE_CONCURRENCY:-4}"
    reader_backend=vllm-server
    uv sync --frozen --quiet --project vllm ;;
  *)
    echo "unknown backend '$backend': C2M_SIDECAR_BACKEND must be mlx or vllm" >&2
    exit 2 ;;
esac

serve_vllm() {
  local port="$1" model="$2" share="$3" max_len="$4"
  shift 4
  exec uv run --frozen --project vllm vllm serve "$model" --host "$host" --port "$port" \
    --served-model-name "$model" --gpu-memory-utilization "$share" --max-model-len "$max_len" \
    --safetensors-load-strategy prefetch "$@"
}

serve_mlx_vlm() {
  [[ $backend == mlx ]] || return 0
  exec uv run --frozen python -m mlx_vlm.server --host "$host" --port "$1" --model "$2" --max-tokens "$3"
}

serve_paddle() {
  serve_mlx_vlm 8000 "$paddle" 4096
  serve_vllm 8000 "$paddle" "${C2M_PADDLE_GPU_MEMORY:-0.04}" 8192 --trust-remote-code --trust-request-mm-kwargs \
    --max-num-seqs 16 \
    --max-num-batched-tokens 16384 --no-enable-prefix-caching --mm-processor-cache-gb 0
}

is_qwen4() {
  case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
    *qwen4*) return 0 ;;
    *) return 1 ;;
  esac
}

QWEN4_VLLM_ARGS=(
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
  --kv-cache-dtype fp8
  --attention-config.indexer_kv_dtype fp8
)

serve_chat() {
  local model="$1" text_only="$2" share="$3"
  if [[ $backend == mlx ]]; then
    if [[ "$text_only" == "1" ]]; then
      exec uv run --frozen --project "$(cd .. && pwd)" python -m mlx_lm.server --host "$host" --port 8080 \
        --model "$model"
    fi
    serve_mlx_vlm 8080 "$model" 4096
  fi
  local extra=()
  if is_qwen4 "$model"; then
    extra+=("${QWEN4_VLLM_ARGS[@]}")
  fi
  if [[ "$text_only" == "1" ]]; then
    extra+=(--language-model-only)
  else
    extra+=(--limit-mm-per-prompt '{"image": 8, "video": 0}')
  fi
  serve_vllm 8080 "$model" "$share" 32768 --max-num-seqs 8 --trust-remote-code "${extra[@]}"
}

case "${1:-}" in
  paddleocr-vl)
    uv sync --frozen --quiet --project paddle
    serve_paddle &
    exec uv run --frozen --project paddle python paddle/page_reader.py \
      --host "$host" --port 8002 --vlm-url "http://$host:8000/" --model "$paddle" \
      --concurrency "$paddle_concurrency" --backend "$reader_backend" ;;
  paddleocr-vl-page)
    serve_paddle ;;
  glm-ocr)
    serve_mlx_vlm 8001 "$glm" 4096
    serve_vllm 8001 "$glm" "${C2M_GLM_GPU_MEMORY:-0.07}" 16384 --max-num-seqs 16 \
      --limit-mm-per-prompt '{"image": 1, "video": 0}' ;;
  describer)
    serve_mlx_vlm 8003 "$describer" 1024
    extra_describer=(--limit-mm-per-prompt '{"image": 8, "video": 0}')
    if is_qwen4 "$describer"; then
      extra_describer+=("${QWEN4_VLLM_ARGS[@]}")
    fi
    serve_vllm 8003 "$describer" "${C2M_DESCRIBER_GPU_MEMORY:-0.40}" 8192 --max-num-seqs 4 \
      --trust-remote-code "${extra_describer[@]}" ;;
  teacher)
    serve_chat "$teacher" "${C2M_TEACHER_TEXT_ONLY:-0}" "${C2M_TEACHER_GPU_MEMORY:-0.41}" ;;
  judge)
    serve_chat "$judge" "${C2M_JUDGE_TEXT_ONLY:-0}" "${C2M_JUDGE_GPU_MEMORY:-0.41}" ;;
  "") ;;
  *)
    echo "unknown model '$1': expected paddleocr-vl, paddleocr-vl-page, glm-ocr, describer, teacher, or judge" >&2
    exit 2 ;;
esac

answering() {
  until curl -sf "http://$host:$1/v1/models" >/dev/null; do
    kill -0 "$2" 2>/dev/null || { echo "the server for :$1 stopped before it answered" >&2; exit 1; }
    sleep 2
  done
}

start() {
  ./serve.sh "$1" &
  [[ $backend == mlx ]] || answering "$2" $!
}

trap 'trap - EXIT INT TERM; kill 0 2>/dev/null || true' EXIT INT TERM
start paddleocr-vl 8002
start glm-ocr 8001
start describer 8003
echo "models starting: $paddle's page reader on http://$host:8002/v1 (model on :8000)," \
  "$glm on http://$host:8001/v1, $describer on http://$host:8003/v1 (Ctrl-C stops them all)"
wait
