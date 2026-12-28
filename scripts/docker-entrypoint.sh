#!/usr/bin/env bash
set -euo pipefail

PORT_VAL="${PORT:-${ZKML_FLASK_PORT:-5000}}"

runtime_dir="${ZKML_RUNTIME_DIR:-/app/runtime_artifacts}"
if ! (mkdir -p "$runtime_dir" 2>/dev/null && [[ -w "$runtime_dir" ]]); then
    ZKML_RUNTIME_DIR="${TMPDIR:-/tmp}/zkml_runtime_artifacts"
    HF_HOME="${ZKML_RUNTIME_DIR}/.cache/huggingface"
    XDG_CACHE_HOME="${ZKML_RUNTIME_DIR}/.cache"
    mkdir -p "$ZKML_RUNTIME_DIR" "$HF_HOME" "$XDG_CACHE_HOME"
else
    ZKML_RUNTIME_DIR="$runtime_dir"
    hf_dir="${HF_HOME:-${ZKML_RUNTIME_DIR}/.cache/huggingface}"
    HF_HOME="$hf_dir"
    if ! (mkdir -p "$hf_dir" 2>/dev/null && [[ -w "$hf_dir" ]]); then
        HF_HOME="${ZKML_RUNTIME_DIR}/.cache/huggingface"
        mkdir -p "$HF_HOME"
    fi
    xdg_dir="${XDG_CACHE_HOME:-${ZKML_RUNTIME_DIR}/.cache}"
    XDG_CACHE_HOME="$xdg_dir"
    if ! (mkdir -p "$xdg_dir" 2>/dev/null && [[ -w "$xdg_dir" ]]); then
        XDG_CACHE_HOME="${ZKML_RUNTIME_DIR}/.cache"
        mkdir -p "$XDG_CACHE_HOME"
    fi
fi
export ZKML_RUNTIME_DIR HF_HOME XDG_CACHE_HOME

prebuilt_dir="${ZKML_PREBUILT_DIR:-/app/prebuilt_artifacts}"
if [[ -d "$prebuilt_dir" && "$prebuilt_dir" != "$ZKML_RUNTIME_DIR" ]]; then
    if [[ -d "${prebuilt_dir}/models" && ! -f "${ZKML_RUNTIME_DIR}/models/emotion_head.onnx" ]]; then
        mkdir -p "${ZKML_RUNTIME_DIR}/models"
        cp -a "${prebuilt_dir}/models/." "${ZKML_RUNTIME_DIR}/models/"
    fi
    if [[ -d "${prebuilt_dir}/ezkl" && ! -f "${ZKML_RUNTIME_DIR}/ezkl/ezkl.prepared.json" ]]; then
        mkdir -p "${ZKML_RUNTIME_DIR}/ezkl"
        cp -a "${prebuilt_dir}/ezkl/." "${ZKML_RUNTIME_DIR}/ezkl/"
    fi
    if [[ -d "${prebuilt_dir}/.cache/huggingface" && -z "$(find "$HF_HOME" -mindepth 1 -print -quit 2>/dev/null)" ]]; then
        cp -a "${prebuilt_dir}/.cache/huggingface/." "${HF_HOME}/"
    fi
fi

if ! zkml-emotion prepare-backend --check >/dev/null 2>&1; then
    if [[ ! -f "${ZKML_RUNTIME_DIR}/models/emotion_head.onnx" ]]; then
        zkml-emotion export-model
    fi
    zkml-emotion prepare-backend
    zkml-emotion prepare-backend --check
fi

primary_backend="${ZKML_PRIVACY_BACKEND:-fhe}"
prewarm_raw="${ZKML_PREWARM_BACKENDS:-}"
if [[ -n "$prewarm_raw" ]]; then
    IFS=',' read -r -a prewarm_backends <<< "$prewarm_raw"
    for raw_extra in "${prewarm_backends[@]}"; do
        extra="${raw_extra#"${raw_extra%%[![:space:]]*}"}"
        extra="${extra%"${extra##*[![:space:]]}"}"
        if [[ -z "$extra" || "$extra" == "$primary_backend" ]]; then
            continue
        fi
        if ! zkml-emotion prepare-backend --backend "$extra" --check >/dev/null 2>&1; then
            if [[ ! -f "${ZKML_RUNTIME_DIR}/models/emotion_head.onnx" ]]; then
                if ! zkml-emotion export-model; then
                    echo "Warning: export-model failed while prewarming '${extra}'; continuing startup." >&2
                    continue
                fi
            fi
            if ! zkml-emotion prepare-backend --backend "$extra"; then
                echo "Warning: failed to prewarm backend '${extra}'; continuing startup." >&2
            fi
        fi
    done
fi

exec gunicorn --workers 1 --threads 4 --bind "0.0.0.0:${PORT_VAL}" --timeout 120 "zkml_emotion.web:create_app()"
