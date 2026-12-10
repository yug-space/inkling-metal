#!/bin/sh
set -eu
cd "$(dirname "$0")"
port=${HUMANIFY_PORT:-8787}
url="http://127.0.0.1:$port"
if curl -fsS --max-time 2 "$url/lora-adapters" 2>/dev/null |
        grep -Eq 'humanify-50-50-(f16|compact)\.gguf'; then
    open "$url/"
    exit 0
fi
work=$(mktemp -d "$PWD/artifacts/chat.XXXXXX")
pid=
cleanup() {
    if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; fi
    for file in "$work"/*.gguf "$work"/*.partial; do
        if [ -f "$file" ]; then unlink "$file"; fi
    done
    rmdir "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
checkpoint="$PWD/artifacts/humanify-50-50"
runtime=artifacts/runtime/llama-humanify/llama-server
if [ "${HUMANIFY_RUNTIME:-metal}" != "stock" ] && [ -x "$runtime" ]; then
    adapter="$checkpoint/humanify-50-50-compact.gguf"
    if [ ! -f "$adapter" ] || [ "$checkpoint/adapter_model.safetensors" -nt "$adapter" ] ||
            [ "$checkpoint/adapter_config.json" -nt "$adapter" ]; then
        .venv/bin/python local_adapter.py --compact --output-dir "$work"
        mv -f "$work/humanify-50-50-compact.gguf" "$adapter"
    fi
else
    runtime=artifacts/runtime/llama-b12649/llama-server
    adapter="$work/humanify-50-50-f16.gguf"
    .venv/bin/python local_adapter.py --output-dir "$work"
fi
"$runtime" \
    --model artifacts/runtime/Inkling-2-Mini-UD-IQ1_S.gguf \
    --lora "$adapter" --host 127.0.0.1 --port "$port" \
    --alias Humanify-50-50 --ctx-size 4096 --parallel 1 --batch-size 128 --ubatch-size 64 \
    --jinja --chat-template-kwargs '{"reasoning_effort":"low"}' &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
    if curl -fsS --max-time 3 "$url/lora-adapters" 2>/dev/null | grep -Fq "$adapter"; then
        if [ "$adapter" = "$work/humanify-50-50-f16.gguf" ]; then unlink "$adapter"; fi
        open "$url/"
        break
    fi
    sleep 1
done
wait "$pid"
