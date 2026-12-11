#!/bin/sh
# Build against the exact Darwin arm64 release used by chat.sh.
set -eu
cd "$(dirname "$0")/.."
runtime="$PWD/artifacts/runtime"
source_dir="$runtime/llama.cpp-b12649"
build_dir="$runtime/build-humanify"
stock="$runtime/llama-b12649"
target="$runtime/llama-humanify"
experimental=${HUMANIFY_EXPERIMENTAL_DFLASH2:-0}
mkdir -p "$runtime"
fetch() {
    if [ ! -f "$1" ]; then
        curl -fL --retry 3 "$2" -o "$1.partial"
        echo "$3  $1.partial" | shasum -a 256 -c -
        mv "$1.partial" "$1"
    fi
    echo "$3  $1" | shasum -a 256 -c -
}
fetch "$runtime/src.tar.gz" https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b12649 9d701f5321fe7f3821dd9f91fdfb61e8043c5239cc0336c85f51133bed4d6ad8
if [ ! -d "$stock" ]; then
    fetch "$runtime/llama-mac.tar.gz" https://github.com/ggml-org/llama.cpp/releases/download/b12649/llama-b12649-bin-macos-arm64.tar.gz 04db8281b11189b91b159c7890688b7dc3bc62a95fe81ec5c8078067be5bb4ad
    tar -xzf "$runtime/llama-mac.tar.gz" -C "$runtime"
fi
patchfile="$PWD/kernels/llama-b12649.patch"
if [ "$experimental" = 1 ]; then
    draft_patch="$PWD/kernels/llama-b12649-dflash2.patch"
    verify_patch="$PWD/kernels/llama-b12649-nvfp4-verify.patch"
    source_version=$(cat "$patchfile" "$draft_patch" "$verify_patch" | shasum -a 256 | cut -c1-12)
    source_dir="$runtime/llama.cpp-b12649-dflash2-$source_version"
    build_dir="$runtime/build-dflash2-$source_version"
    target="$runtime/llama-humanify-dflash2"
    if [ ! -d "$source_dir" ]; then
        staging=$(mktemp -d "$runtime/dflash2.XXXXXX")
        trap 'rm -rf "$staging"' EXIT
        tar -xzf "$runtime/src.tar.gz" -C "$staging"
        (
            cd "$staging/llama.cpp-b12649"
            patch -p1 < "$patchfile"
            patch -p1 < "$draft_patch"
            patch -p1 < "$verify_patch"
        )
        mv "$staging/llama.cpp-b12649" "$source_dir"
        rmdir "$staging"
        trap - EXIT
    fi
else
    if [ ! -d "$source_dir" ]; then
        tar -xzf "$runtime/src.tar.gz" -C "$runtime"
    fi
    if (cd "$source_dir" && patch -p1 -N --dry-run < "$patchfile") >/dev/null 2>&1; then
        (cd "$source_dir" && patch -p1 < "$patchfile")
    else
        (cd "$source_dir" && patch -p1 -R --dry-run < "$patchfile") >/dev/null
    fi
fi
# b12649 embeds shader sources at build time. Append each complete Metal
# entry point to the pristine module so repeat builds pick up kernel edits.
module=ggml/src/ggml-metal/kernels/mul_mv.metal
tar -xzOf "$runtime/src.tar.gz" "llama.cpp-b12649/$module" > "$source_dir/$module.new"
cat kernels/routed_lora.metal kernels/nvfp4.metal kernels/depth_mix.metal >> "$source_dir/$module.new"
if [ "$experimental" = 1 ]; then
    cat kernels/nvfp4_routes.metal kernels/nvfp4_verify.metal >> "$source_dir/$module.new"
fi
if cmp -s "$source_dir/$module.new" "$source_dir/$module"; then
    unlink "$source_dir/$module.new"
else
    mv -f "$source_dir/$module.new" "$source_dir/$module"
fi
cmake -S "$source_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON
cmake --build "$build_dir" --target llama -j "${BUILD_JOBS:-6}"
if [ ! -d "$target" ]; then cp -R "$stock" "$target"; fi
for lib in libggml-metal.1.0.0.dylib libllama.1.0.0.dylib; do
    cp "$build_dir/bin/$lib" "$target/$lib.new"
    mv -f "$target/$lib.new" "$target/$lib"
done
"$target/llama-server" --version
