#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

role="${1:-}"
case "$role" in
  ""|paddleocr-vl|paddleocr-vl-page|glm-ocr|describer|teacher|judge) ;;
  *)
    echo "unknown model '$role': expected paddleocr-vl, paddleocr-vl-page, glm-ocr, describer, teacher, or judge" >&2
    exit 2 ;;
esac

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
    reader_backend=mlx-vlm-server ;;
  vllm)
    glm="${C2M_GLM_MODEL:-zai-org/GLM-OCR}"
    describer="${C2M_DESCRIBER_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
    teacher="${C2M_TEACHER_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
    judge="${C2M_JUDGE_MODEL:-google/gemma-4-26B-A4B-it}"
    paddle_concurrency="${C2M_PADDLE_CONCURRENCY:-4}"
    reader_backend=vllm-server ;;
  *)
    echo "unknown backend '$backend': C2M_SIDECAR_BACKEND must be mlx or vllm" >&2
    exit 2 ;;
esac

if [[ "${C2M_SIDECAR_SYNCED:-0}" != "1" ]]; then
  case "$backend" in
    mlx) uv sync --frozen --quiet ;;
    vllm) uv sync --frozen --quiet --project vllm ;;
  esac
  export C2M_SIDECAR_SYNCED=1
fi

stop_pids() {
  (( $# > 0 )) || return 0
  local pids=("$@")
  local pid
  for pid in "${pids[@]}"; do
    [[ -n "$pid" ]] || continue
    kill -TERM "$pid" 2>/dev/null || true
  done
  local tries=0
  while (( tries < 50 )); do
    local alive=0
    for pid in "${pids[@]}"; do
      [[ -n "$pid" ]] || continue
      if kill -0 "$pid" 2>/dev/null; then
        alive=1
        break
      fi
    done
    (( alive == 0 )) && break
    sleep 0.1
    tries=$((tries + 1))
  done
  for pid in "${pids[@]}"; do
    [[ -n "$pid" ]] || continue
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
  done
}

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
      exec uv run --frozen --project "$(cd .. && pwd)" mlx_lm.server --host "$host" --port 8080 \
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

vlm_pid=""
reader_pid=""
sleep_pid=""

cleanup_pair() {
  trap - EXIT INT TERM
  [[ -n "$sleep_pid" ]] && kill "$sleep_pid" 2>/dev/null || true
  stop_pids "$reader_pid" "$vlm_pid"
}

on_pair_signal() {
  local code="$1"
  cleanup_pair
  exit "$code"
}

serve_paddle_pair() {
  uv sync --frozen --quiet --project paddle
  serve_paddle &
  vlm_pid=$!
  uv run --frozen --project paddle python paddle/page_reader.py \
    --host "$host" --port 8002 --vlm-url "http://$host:8000/" --model "$paddle" \
    --vlm-pid "$vlm_pid" --concurrency "$paddle_concurrency" --backend "$reader_backend" &
  reader_pid=$!

  trap cleanup_pair EXIT
  trap 'on_pair_signal 130' INT
  trap 'on_pair_signal 143' TERM

  while kill -0 "$vlm_pid" 2>/dev/null && kill -0 "$reader_pid" 2>/dev/null; do
    sleep 0.2 &
    sleep_pid=$!
    wait "$sleep_pid" 2>/dev/null || true
    sleep_pid=""
  done

  local status=0
  if ! kill -0 "$reader_pid" 2>/dev/null; then
    wait "$reader_pid" || status=$?
    if ! kill -0 "$vlm_pid" 2>/dev/null; then
      local vlm_status=0
      wait "$vlm_pid" || vlm_status=$?
      if (( status == 0 && vlm_status != 0 )); then
        status=$vlm_status
      fi
    fi
  elif ! kill -0 "$vlm_pid" 2>/dev/null; then
    wait "$vlm_pid" || status=$?
    if (( status == 0 )); then
      sleep 0.1
      if ! kill -0 "$reader_pid" 2>/dev/null; then
        wait "$reader_pid" || status=$?
      else
        echo "paddleocr-vl: model server (pid $vlm_pid) exited unexpectedly" >&2
        status=1
      fi
    else
      echo "paddleocr-vl: model server (pid $vlm_pid) exited with status $status" >&2
    fi
  fi
  cleanup_pair
  exit "$status"
}

case "$role" in
  paddleocr-vl)
    serve_paddle_pair ;;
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
esac

answering() {
  until curl -sf "http://$host:$1/v1/models" >/dev/null; do
    kill -0 "$2" 2>/dev/null || { echo "the server for :$1 stopped before it answered" >&2; exit 1; }
    sleep 2
  done
}

child_pids=()

cleanup_children() {
  trap - EXIT INT TERM
  if (( ${#child_pids[@]} > 0 )); then
    stop_pids "${child_pids[@]}"
  fi
}

on_children_signal() {
  local code="$1"
  cleanup_children
  exit "$code"
}

start() {
  ./serve.sh "$1" &
  local pid=$!
  child_pids+=("$pid")
  [[ $backend == mlx ]] || answering "$2" "$pid"
}

trap cleanup_children EXIT
trap 'on_children_signal 130' INT
trap 'on_children_signal 143' TERM

start paddleocr-vl 8002
start glm-ocr 8001
if [[ "${C2M_SERVE_DESCRIBER:-0}" == "1" ]]; then
  start describer 8003
  echo "models starting: $paddle's page reader on http://$host:8002/v1 (model on :8000)," \
    "$glm on http://$host:8001/v1, $describer on http://$host:8003/v1 (Ctrl-C stops them all)"
else
  echo "models starting: $paddle's page reader on http://$host:8002/v1 (model on :8000)," \
    "$glm on http://$host:8001/v1 (set C2M_SERVE_DESCRIBER=1 or run sidecar/serve.sh describer for :8003; Ctrl-C stops them all)"
fi
wait
