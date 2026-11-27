#!/bin/bash
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] ||
    fail "LLMpass requires an Apple Silicon Mac. Run the installer from a native arm64 terminal."
macos_version=$(sw_vers -productVersion)
(( ${macos_version%%.*} >= 14 )) || fail "LLMpass requires macOS 14 or later."

project_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$project_dir"
[[ -f pyproject.toml && -f uv.lock && -f llmpass.py ]] ||
    fail "Run install.sh from a complete LLMpass checkout."

if command -v uv >/dev/null; then
    uv=$(command -v uv)
else
    uv="$project_dir/.uv-bin/uv"
    if [[ ! -x "$uv" ]]; then
        command -v curl >/dev/null || fail "curl is required to download uv."
        bootstrap=$(mktemp)
        trap 'rm -f -- "$bootstrap"' EXIT
        curl --fail --silent --show-error --location https://astral.sh/uv/install.sh --output "$bootstrap"
        UV_UNMANAGED_INSTALL="$project_dir/.uv-bin" /bin/sh "$bootstrap"
    fi
fi

venv="$project_dir/.venv"
target="$venv/bin/llmpass"
bin_dir=$("$uv" tool dir --bin)
launcher="$bin_dir/llmpass"
existing=$(command -v llmpass || true)
if [[ -n "$existing" && "$existing" != "$launcher" && ! "$existing" -ef "$launcher" ]]; then
    fail "llmpass already resolves to $existing. Move that executable before installing this checkout."
fi
if [[ -e "$launcher" || -L "$launcher" ]]; then
    [[ -L "$launcher" && "$(readlink "$launcher")" == "$target" ]] ||
        fail "A different executable already exists at $launcher."
fi

printf 'Installing the locked Python dependencies.\n'
UV_PROJECT_ENVIRONMENT="$venv" "$uv" sync --locked --python 3.14
[[ -x "$target" && -x "$venv/bin/hf" ]] || fail "The Python environment is missing its command-line entry points."
"$venv/bin/python" -c 'import mlx.core as mx; mx.eval(mx.add(mx.array(1), 1, stream=mx.gpu))' ||
    fail "MLX could not use Metal. Run the installer in a session with GPU access."

model_dir="$project_dir/models/Qwen2.5-0.5B"
model_files=(config.json generation_config.json tokenizer.json tokenizer_config.json
             vocab.json merges.txt model.safetensors LICENSE)
for file in "${model_files[@]}"; do
    if [[ ! -s "$model_dir/$file" ]]; then
        printf 'Downloading Qwen2.5-0.5B.\n'
        HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$venv/bin/hf" download Qwen/Qwen2.5-0.5B \
            "${model_files[@]}" --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
            --local-dir "$model_dir"
        break
    fi
done
"$venv/bin/python" -c 'import sys; from mlx_lm import load; load(sys.argv[1])' "$model_dir"

mkdir -p "$bin_dir"
if [[ ! -L "$launcher" ]]; then
    ln -s "$target" "$launcher"
fi
"$launcher" --help >/dev/null
printf 'Installed %s\n' "$launcher"

existing=$(command -v llmpass || true)
if [[ -z "$existing" ]]; then
    if "$uv" tool update-shell; then
        printf 'Open a new terminal, then run llmpass save foo.example.\n'
    else
        printf 'Add this directory to your PATH to use llmpass by name.\n  %s\n' "$bin_dir" >&2
    fi
else
    printf 'Run llmpass save foo.example to get started.\n'
fi
