#!/usr/bin/env bash
set -uo pipefail

HERE=${C2M_POD_DIR:-/root/c2m-pod}
OUT=$HERE/out
RESERVE=${RESERVE:-200}
PORT=8000
export HERE OUT

phase() { echo "$(date -u +%T) $*" >>"$OUT/phases.log"; }

job() {
  python3 -c '
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
value = data.get(sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else data[sys.argv[2]]
if isinstance(value, bool):
    print("true" if value else "false")
elif isinstance(value, list):
    print("\n".join(map(str, value)))
else:
    print(value)
' "$HERE/jobs/serve.json" "$@"
}

left() { echo $((DEADLINE - RESERVE - $(date +%s))); }

listed() { curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -qF "\"$1\""; }

endpoint() {
  local ip="" port=""
  while IFS='=' read -r key value; do
    case $key in
      RUNPOD_PUBLIC_IP) ip=$value ;;
      RUNPOD_TCP_PORT_22) port=$value ;;
    esac
  done < <(tr '\0' '\n' </proc/1/environ 2>/dev/null)
  echo "${C2M_ENDPOINT:-$ip $port}"
}

record() { printf '%s\n' "$2" >"$OUT/facts/$1"; }

watchdog() {
  while IFS='=' read -r key value; do
    case $key in RUNPOD_POD_ID | RUNPOD_API_KEY) export "$key=$value" ;; esac
  done < <(tr '\0' '\n' </proc/1/environ 2>/dev/null)
  (
    sleep $((DEADLINE - $(date +%s)))
    phase "deadline"
    [[ -f $OUT/server-group ]] && kill -TERM -- "-$(cat "$OUT/server-group")" 2>/dev/null
    runpodctl pod delete "${RUNPOD_POD_ID:-}" >>"$OUT/phases.log" 2>&1 ||
      runpodctl remove pod "${RUNPOD_POD_ID:-}" >>"$OUT/phases.log" 2>&1
  ) &
}

finish() {
  [[ -f $OUT/server-group ]] && kill -TERM -- "-$(cat "$OUT/server-group")" 2>/dev/null
  mkdir -p "$OUT/results"
  python3 -c '
import json, pathlib, sys
facts = {path.name: path.read_text(encoding="utf-8").strip() for path in sorted(pathlib.Path(sys.argv[1]).glob("*"))}
json.dump({"name": "serve", **facts}, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
' "$OUT/facts" "$OUT/results/serve.json"
  date -u +%FT%TZ >"$OUT/DONE"
  phase "done"
}

main() {
  mkdir -p "$OUT/facts" "$OUT/results"
  DEADLINE=${DEADLINE:-$(cat "$HERE/deadline")}
  watchdog
  local model revision max_len vllm_nightly started
  model=$(job model)
  revision=$(job revision)
  max_len=$(job max_model_len)
  vllm_nightly=$(job vllm_nightly false)
  mapfile -t extra < <(job args)
  record model "$model"
  record revision "$revision"
  record gpu "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null)"
  record host_ram "$(free -h 2>/dev/null | awk '/^Mem:/{print $2}')"
  phase "start: $model@$revision (nightly=$vllm_nightly), $(left) s before the reserve"
  started=$(date +%s)

  (
    python3 -m venv /opt/hf && /opt/hf/bin/pip install -q huggingface_hub hf_xet &&
      HF_XET_HIGH_PERFORMANCE=1 /opt/hf/bin/hf download "$model" --revision "$revision" >/dev/null
  ) >"$OUT/download.log" 2>&1 &
  local download=$!
  (python3 -m venv /opt/uv && /opt/uv/bin/pip install -q uv) >"$OUT/setup.log" 2>&1
  local setup=$?
  export PATH=/opt/uv/bin:$PATH
  if ((setup == 0)); then
    if [[ $vllm_nightly == "true" ]]; then
      (
        wheel=$(python3 -c '
import re, urllib.parse, urllib.request
base = "https://wheels.vllm.ai/nightly/vllm/"
html = urllib.request.urlopen(base, timeout=30).read().decode("utf-8")
href = re.findall(r"href=\"([^\"]+x86_64\.whl)\"", html)[-1]
print(urllib.parse.urljoin(base, href))
') &&
          echo "installing nightly wheel: $wheel" &&
          uv venv /opt/vllm &&
          uv pip install --python /opt/vllm/bin/python --torch-backend=auto \
            --extra-index-url https://wheels.vllm.ai/nightly "$wheel" tiktoken
      ) >>"$OUT/setup.log" 2>&1
      setup=$?
    else
      (cd "$HERE" && uv sync --frozen --project vllm) >>"$OUT/setup.log" 2>&1
      setup=$?
    fi
  fi
  record setup_seconds $(($(date +%s) - started))
  wait "$download"
  local fetched=$?
  record download_seconds $(($(date +%s) - started))
  if ((setup != 0 || fetched != 0)); then
    record error "setup exited $setup, download exited $fetched: see setup.log and download.log"
    phase "setup failed"
    finish
    return 0
  fi

  phase "serving"
  local -a serve_cmd
  if [[ $vllm_nightly == "true" ]]; then
    serve_cmd=(/opt/vllm/bin/vllm serve)
  else
    serve_cmd=(/opt/uv/bin/uv run --frozen --project "$HERE/vllm" vllm serve)
  fi
  setsid env --chdir="$HERE" "${serve_cmd[@]}" "$model" --revision "$revision" \
    --served-model-name "$model" --host 127.0.0.1 --port "$PORT" --max-model-len "$max_len" \
    --gpu-memory-utilization 0.90 "${extra[@]}" >"$OUT/server.log" 2>&1 </dev/null &
  echo "$!" >"$OUT/server-group"
  local server=$!
  until listed "$model"; do
    if ! kill -0 "$server" 2>/dev/null || (($(left) <= 0)); then
      record error "the server ended or time ran out before it listed $model: see server.log"
      phase "never ready"
      finish
      return 0
    fi
    sleep 5
  done
  record ready_seconds $(($(date +%s) - started))
  endpoint >"$OUT/READY"
  phase "ready at $(cat "$OUT/READY")"

  until [[ -f $OUT/FINISHED ]]; do
    if ! kill -0 "$server" 2>/dev/null; then
      record error "the server ended while serving: see server.log"
      break
    fi
    (($(left) > 0)) || { record error "the deadline came before the Mac finished"; break; }
    sleep 5
  done
  record served_seconds $(($(date +%s) - started))
  finish
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
