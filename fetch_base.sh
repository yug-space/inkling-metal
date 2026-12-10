#!/bin/sh
set -eu
cd "$(dirname "$0")"
dir=artifacts/runtime
file="$dir/Inkling-2-Mini-UD-IQ1_S.gguf"
digest=17a7ff34acb0e1fe878309962458e0633172c7f93ffe3b1c4f5f6b317dc317db
revision=8078d149286eec7193795413b9e0643da6d11fa1
mkdir -p "$dir"
if [ -f "$file" ]; then
    echo "$digest  $file" | shasum -a 256 -c -
else
    curl -fL --retry 3 -C - -o "$file.part" \
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/$revision/${file##*/}"
    echo "$digest  $file.part" | shasum -a 256 -c -
    mv "$file.part" "$file"
fi
