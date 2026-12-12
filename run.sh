#!/usr/bin/env bash
# Set up (first run only), start the LLM server, then hand the arguments to s2s.py:
#   bash run.sh                                   talk through the system mic; Ctrl-C quits
#   bash run.sh --headphones                      same, and talking over the reply interrupts it
#   bash run.sh samples/question.wav reply.wav    one turn from a recording
#   bash run.sh "What is two plus two?" reply.wav one turn from typed text
#   bash run.sh bench/bench_latency.py            run a script against the started server
# MODEL=/path/to.gguf serves another GGUF. Needs uv and llama-server (brew install llama.cpp, or a CUDA build on Linux).
# ASR_MODEL=asr.gguf ASR_MMPROJ=mmproj.gguf serves the ASR from llama.cpp as well, instead of torch (about half the
# ASR time on an M1 Pro). Both files come from llama.cpp's convert_hf_to_gguf.py, the second with --mmproj, run on a
# copy of models/kitten-asr-small-enhanced with "architectures": ["Qwen3ASRForConditionalGeneration"] in its
# config.json.
set -euo pipefail
cd "$(dirname "$0")"
PORT=8091
ASR_PORT=8092

if [ ! -x .venv/bin/python ]; then
  # uv's own Python, not the system's: torch compiles GPU helpers on Linux and needs the Python headers it ships with.
  uv venv -p 3.12 --managed-python .venv
  uv pip install -p .venv/bin/python -r requirements.txt
fi

PIDS=
trap '[ -z "$PIDS" ] || kill $PIDS 2>/dev/null' EXIT
up() { curl -sf "localhost:$1/health" >/dev/null; }
serve() {  # serve PORT LOG ARGS...: start a llama-server in the background and wait until it answers
  local port=$1 log=$2
  shift 2
  llama-server "$@" --port "$port" -ngl 99 --jinja >"$log" 2>&1 &
  local pid=$!
  PIDS="$PIDS $pid"
  until up "$port"; do
    kill -0 "$pid" 2>/dev/null || { tail -20 "$log"; exit 1; }
    sleep 0.5
  done
}

if ! up $PORT; then
  MODEL=${MODEL:-$(.venv/bin/python -c 'import json; print(json.load(open("config.json"))["llm"]["path"])')}
  [ -f "$MODEL" ] || { echo "GGUF not found: $MODEL"; exit 1; }
  serve $PORT llama.log -m "$MODEL" -c 8192
fi
if [ -n "${ASR_MODEL:-}" ]; then
  # One slot and no prompt cache: every turn is new audio, so nothing is reused (the cache would grow 20 MB a turn).
  up $ASR_PORT || serve $ASR_PORT llama-asr.log -m "$ASR_MODEL" -c 4096 -np 1 --cache-ram 0 \
    --mmproj "${ASR_MMPROJ:?is needed too: the audio projector GGUF}"
  export S2S_ASR_URL=http://127.0.0.1:$ASR_PORT/v1/chat/completions
fi

case "${1:-}" in
  *.py) .venv/bin/python "$@" ;;
  *) .venv/bin/python s2s.py "$@" ;;
esac
