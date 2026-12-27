#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODE="runtime"
PREFIX=""
PREFIX_SET=0
EXTRAS="fhe,zkp"
WHEEL_PATH=""
INIT_ENV=0
UPDATE=0
UNINSTALL=0
PURGE_ARTIFACTS=0
DRY_RUN=0
OWNED_PREFIX=""
PREFIX_EXISTED_BEFORE=0
PREFIX_WAS_EMPTY_DIR=0
INSTALL_SUCCEEDED=0
CLEANUP_DIRS=()
EXTRA_ARGS=()

cleanup_staging_dirs() {
  local dir
  if [[ "${#CLEANUP_DIRS[@]}" -eq 0 ]]; then
    return 0
  fi
  for dir in "${CLEANUP_DIRS[@]}"; do
    if [[ -n "$dir" && -d "$dir" ]]; then
      rm -rf "$dir"
    fi
  done
}

cleanup_on_exit() {
  local exit_code=$?
  set +e
  if [[ "$DRY_RUN" -eq 0 && "$INSTALL_SUCCEEDED" -eq 0 && -n "$OWNED_PREFIX" ]]; then
    if [[ "$PREFIX_EXISTED_BEFORE" -eq 0 ]]; then
      if [[ -f "${OWNED_PREFIX}/pyvenv.cfg" ]]; then
        if [[ ! -f "${OWNED_PREFIX}/.zkml-emotion-managed" ]]; then
          log "Preserving ownership marker on incomplete virtualenv at ${OWNED_PREFIX}"
          write_managed_marker "$OWNED_PREFIX" || true
        fi
      elif [[ -e "$OWNED_PREFIX" || -L "$OWNED_PREFIX" ]]; then
        log "Removing incomplete installation directory ${OWNED_PREFIX}"
        rm -rf -- "$OWNED_PREFIX" || true
      fi
    elif [[ "$PREFIX_WAS_EMPTY_DIR" -eq 1 ]]; then
      if [[ -f "${OWNED_PREFIX}/pyvenv.cfg" ]]; then
        if [[ ! -f "${OWNED_PREFIX}/.zkml-emotion-managed" ]]; then
          log "Preserving ownership marker on incomplete virtualenv at ${OWNED_PREFIX}"
          write_managed_marker "$OWNED_PREFIX" || true
        fi
      elif [[ -d "$OWNED_PREFIX" && ! -L "$OWNED_PREFIX" ]]; then
        log "Cleaning incomplete installation contents in ${OWNED_PREFIX}"
        find "$OWNED_PREFIX" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} + 2>/dev/null || true
      fi
    fi
  fi
  cleanup_staging_dirs
  exit "$exit_code"
}

trap cleanup_on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

usage() {
  cat <<'EOF'
Usage: scripts/install.sh [OPTIONS]

Single-command installer, updater, and uninstaller for zkml-emotion.

Options:
  --mode <runtime|dev|wheel>   Install layer mode (default: runtime)
  --prefix <dir>               Target virtualenv directory
                               (default: .venv for runtime/dev;
                                ~/.local/share/zkml-emotion/venv for wheel)
  --extras <csv>               Comma-separated extras: fhe,zkp,transformers,all,none
                               (default: fhe,zkp)
  --wheel <path>               Explicit .whl path for --mode wheel
  --init-env                   Copy .env.example to .env if .env does not exist
  --update                     Update existing installation in --prefix
  --uninstall                  Safely remove managed virtualenv at --prefix
  --purge-artifacts            With --uninstall, also remove managed runtime_artifacts
  --dry-run                    Print planned commands without modifying disk
  -h, --help                   Show this help message and exit
EOF
}

log() {
  printf '[install] %s\n' "$*"
}

die() {
  printf '[install] ERROR: %s\n' "$*" >&2
  exit 1
}

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

canonical_path() {
  local raw="$1"
  if command -v python3 >/dev/null 2>&1; then
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$raw"
  else
    realpath -m "$raw"
  fi
}

assert_safe_target() {
  local raw="$1"
  local label="$2"
  [[ -n "${raw//[[:space:]]/}" ]] || die "Refusing empty ${label} path."
  case "$raw" in
    .|..|/)
      die "Refusing protected ${label} path: ${raw}"
      ;;
  esac
  local resolved home_resolved repo_resolved
  resolved="$(canonical_path "$raw")"
  home_resolved="$(canonical_path "${HOME:-/nonexistent-home}")"
  repo_resolved="$(canonical_path "$REPO_ROOT")"
  if [[ "$resolved" == "/" || "$resolved" == "$home_resolved" || "$resolved" == "$repo_resolved" ]]; then
    die "Refusing protected ${label} path: ${resolved}"
  fi
  if [[ "$repo_resolved" == "$resolved/"* ]]; then
    die "Refusing ancestor of repository root for ${label}: ${resolved}"
  fi
}

validate_extras() {
  local raw="$1"
  [[ -n "$raw" ]] || die "--extras cannot be empty (use 'none' for core only)."
  case "$raw" in
    ,*|*,|*,,*)
      die "Invalid empty extra in --extras: ${raw}"
      ;;
  esac
  IFS=',' read -r -a parts <<< "$raw"
  local item
  for item in "${parts[@]}"; do
    case "$item" in
      fhe|zkp|transformers|all|none)
        ;;
      *)
        die "Unsupported extra '${item}'. Allowed: fhe, zkp, transformers, all, none."
        ;;
    esac
  done
  if [[ "${#parts[@]}" -gt 1 ]]; then
    for item in "${parts[@]}"; do
      if [[ "$item" == "none" || "$item" == "all" ]]; then
        die "'${item}' cannot be combined with other extras."
      fi
    done
  fi
}

require_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    die "'uv' is required but was not found on PATH. Install uv from https://docs.astral.sh/uv/."
  fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --mode)
        [[ $# -ge 2 ]] || die "--mode requires a value."
        MODE="$2"
        shift 2
        ;;
      --prefix)
        [[ $# -ge 2 ]] || die "--prefix requires a value."
        PREFIX="$2"
        PREFIX_SET=1
        shift 2
        ;;
      --extras)
        [[ $# -ge 2 ]] || die "--extras requires a value."
        EXTRAS="$2"
        shift 2
        ;;
      --wheel)
        [[ $# -ge 2 ]] || die "--wheel requires a value."
        WHEEL_PATH="$2"
        shift 2
        ;;
      --init-env)
        INIT_ENV=1
        shift
        ;;
      --update)
        UPDATE=1
        shift
        ;;
      --uninstall)
        UNINSTALL=1
        shift
        ;;
      --purge-artifacts)
        PURGE_ARTIFACTS=1
        shift
        ;;
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "Unknown option: $1 (run with --help for usage)"
        ;;
    esac
  done

  case "$MODE" in
    runtime|dev|wheel)
      ;;
    *)
      die "Invalid --mode '${MODE}'. Must be runtime, dev, or wheel."
      ;;
  esac
  validate_extras "$EXTRAS"

  if [[ "$PREFIX_SET" -eq 1 ]]; then
    [[ -n "${PREFIX//[[:space:]]/}" ]] || die "Refusing empty --prefix path."
  else
    if [[ "$MODE" == "wheel" ]]; then
      PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/zkml-emotion/venv"
    else
      PREFIX="$REPO_ROOT/.venv"
    fi
  fi
}

init_env_file() {
  local src_env="$REPO_ROOT/.env.example"
  local dst_env="$REPO_ROOT/.env"
  [[ -f "$src_env" ]] || die "Missing template file: ${src_env}"
  if [[ -f "$dst_env" ]]; then
    log ".env already exists; leaving it untouched."
    return 0
  fi
  log "Initializing ${dst_env} from .env.example"
  run_cmd cp "$src_env" "$dst_env"
}

write_managed_marker() {
  local target_prefix="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "[dry-run] Write managed marker ${target_prefix}/.zkml-emotion-managed"
    return 0
  fi
  printf 'zkml-emotion-managed\nmode=%s\n' "$MODE" > "${target_prefix}/.zkml-emotion-managed"
}

build_uv_extra_args() {
  EXTRA_ARGS=()
  if [[ "$EXTRAS" == "none" ]]; then
    return 0
  fi
  if [[ "$EXTRAS" == "all" ]]; then
    EXTRA_ARGS=(--all-extras)
    return 0
  fi
  IFS=',' read -r -a items <<< "$EXTRAS"
  local item
  for item in "${items[@]}"; do
    EXTRA_ARGS+=(--extra "$item")
  done
}

assert_not_unmanaged_venv() {
  local target_prefix="$1"
  if [[ ( -e "${target_prefix}" || -L "${target_prefix}" ) && ! -f "${target_prefix}/.zkml-emotion-managed" ]]; then
    if [[ -L "${target_prefix}" || -f "${target_prefix}/pyvenv.cfg" || ! -d "${target_prefix}" || ! -r "${target_prefix}" || -n "$(ls -A "${target_prefix}" 2>/dev/null)" ]]; then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        log "[dry-run] ${target_prefix} exists without .zkml-emotion-managed; real install would refuse."
        return 0
      fi
      die "Refusing to overwrite unmanaged existing target at ${target_prefix} (missing .zkml-emotion-managed)."
    fi
  fi
}

begin_prefix_ownership() {
  local target_prefix="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi
  OWNED_PREFIX="$target_prefix"
  INSTALL_SUCCEEDED=0
  if [[ -e "$target_prefix" || -L "$target_prefix" ]]; then
    PREFIX_EXISTED_BEFORE=1
    if [[ -d "$target_prefix" && ! -L "$target_prefix" && ! -f "$target_prefix/.zkml-emotion-managed" && -z "$(ls -A "$target_prefix" 2>/dev/null)" ]]; then
      PREFIX_WAS_EMPTY_DIR=1
    else
      PREFIX_WAS_EMPTY_DIR=0
    fi
  else
    PREFIX_EXISTED_BEFORE=0
    PREFIX_WAS_EMPTY_DIR=0
  fi
}

install_project_mode() {
  require_uv
  local raw_prefix="$PREFIX"
  assert_safe_target "$raw_prefix" "--prefix"
  assert_not_unmanaged_venv "$raw_prefix"
  PREFIX="$(canonical_path "$raw_prefix")"
  assert_not_unmanaged_venv "$PREFIX"
  build_uv_extra_args

  local sync_args=(sync --frozen)
  if [[ "$UPDATE" -eq 1 ]]; then
    sync_args+=(--reinstall)
  fi
  if [[ "$MODE" == "runtime" ]]; then
    sync_args+=(--no-dev)
  else
    sync_args+=(--group dev)
  fi
  if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
    sync_args+=("${EXTRA_ARGS[@]}")
  fi

  log "Installing mode=${MODE} extras=${EXTRAS} into ${PREFIX}"
  begin_prefix_ownership "$PREFIX"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] UV_PROJECT_ENVIRONMENT=%q uv' "$PREFIX"
    printf ' %q' "${sync_args[@]}"
    printf '\n'
  else
    (
      cd "$REPO_ROOT"
      UV_PROJECT_ENVIRONMENT="$PREFIX" uv "${sync_args[@]}"
    )
  fi
  write_managed_marker "$PREFIX"
  INSTALL_SUCCEEDED=1
}

resolve_wheel_target() {
  local staging_dir="$1"
  if [[ -n "$WHEEL_PATH" ]]; then
    [[ -f "$WHEEL_PATH" ]] || die "Specified wheel does not exist: ${WHEEL_PATH}"
    printf '%s\n' "$WHEEL_PATH"
    return 0
  fi

  local dist_wheels=()
  if [[ -d "$REPO_ROOT/dist" ]]; then
    while IFS= read -r -d '' whl; do
      dist_wheels+=("$whl")
    done < <(find "$REPO_ROOT/dist" -maxdepth 1 -type f -name 'zkml_emotion-*.whl' -print0)
  fi

  if [[ "${#dist_wheels[@]}" -eq 1 ]]; then
    printf '%s\n' "${dist_wheels[0]}"
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '%s/zkml_emotion-1.0.0-py3-none-any.whl\n' "$staging_dir"
    return 0
  fi

  if command -v uv >/dev/null 2>&1; then
    (
      cd "$REPO_ROOT"
      uv build --no-sources --wheel --out-dir "$staging_dir" >/dev/null
    )
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m pip wheel --no-deps --wheel-dir "$staging_dir" "$REPO_ROOT" >/dev/null
  else
    die "Neither uv nor python3 is available to build wheel."
  fi

  local built_wheel
  built_wheel="$(find "$staging_dir" -maxdepth 1 -type f -name '*.whl' | head -n 1)"
  [[ -n "$built_wheel" ]] || die "Failed to locate built wheel in staging directory."
  printf '%s\n' "$built_wheel"
}

install_wheel_mode() {
  local raw_prefix="$PREFIX"
  assert_safe_target "$raw_prefix" "--prefix"
  assert_not_unmanaged_venv "$raw_prefix"
  PREFIX="$(canonical_path "$raw_prefix")"
  assert_not_unmanaged_venv "$PREFIX"
  local staging_dir
  staging_dir="$(mktemp -d)"
  CLEANUP_DIRS+=("$staging_dir")

  local wheel_file
  wheel_file="$(resolve_wheel_target "$staging_dir")"

  local pkg_spec="$wheel_file"
  if [[ "$EXTRAS" != "none" ]]; then
    pkg_spec="${wheel_file}[${EXTRAS}]"
  fi

  log "Installing wheel (${pkg_spec}) into ${PREFIX}"
  begin_prefix_ownership "$PREFIX"
  if command -v uv >/dev/null 2>&1; then
    local py_ver="3.14"
    if [[ -f "$REPO_ROOT/.python-version" ]]; then
      py_ver="$(tr -d '[:space:]' < "$REPO_ROOT/.python-version")"
    fi
    if [[ ! -f "$PREFIX/pyvenv.cfg" ]]; then
      run_cmd uv venv --python "$py_ver" "$PREFIX"
    fi
    if [[ "$DRY_RUN" -eq 0 && ! -f "$PREFIX/.zkml-emotion-managed" ]]; then
      write_managed_marker "$PREFIX"
    fi
    local pip_args=(pip install --python "$PREFIX/bin/python")
    if [[ "$UPDATE" -eq 1 ]]; then
      pip_args+=(--reinstall)
    fi
    pip_args+=("$pkg_spec")
    run_cmd uv "${pip_args[@]}"
  else
    command -v python3 >/dev/null 2>&1 || die "Neither uv nor python3 found on PATH."
    if [[ ! -f "$PREFIX/pyvenv.cfg" ]]; then
      run_cmd python3 -m venv "$PREFIX"
    fi
    if [[ "$DRY_RUN" -eq 0 && ! -f "$PREFIX/.zkml-emotion-managed" ]]; then
      write_managed_marker "$PREFIX"
    fi
    local py_pip_args=("$PREFIX/bin/python" -m pip install)
    if [[ "$UPDATE" -eq 1 ]]; then
      py_pip_args+=(--force-reinstall)
    fi
    py_pip_args+=("$pkg_spec")
    run_cmd "${py_pip_args[@]}"
  fi
  write_managed_marker "$PREFIX"
  INSTALL_SUCCEEDED=1
}

uninstall_managed() {
  assert_safe_target "$PREFIX" "--prefix"
  if [[ -d "$PREFIX" ]]; then
    [[ -f "$PREFIX/pyvenv.cfg" && -f "$PREFIX/.zkml-emotion-managed" ]] || die \
      "Refusing to remove ${PREFIX}: missing pyvenv.cfg or .zkml-emotion-managed marker."
    log "Removing managed virtualenv: ${PREFIX}"
    run_cmd rm -rf "$PREFIX"
  else
    log "Managed virtualenv does not exist at ${PREFIX}; nothing to remove."
  fi

  if [[ "$PURGE_ARTIFACTS" -eq 1 ]]; then
    local artifacts_dir="${ZKML_RUNTIME_DIR:-$REPO_ROOT/runtime_artifacts}"
    assert_safe_target "$artifacts_dir" "runtime_artifacts"
    local resolved_art
    resolved_art="$(canonical_path "$artifacts_dir")"
    if [[ "$(basename "$resolved_art")" != "runtime_artifacts" ]]; then
      die "Refusing to purge non-runtime_artifacts directory: ${resolved_art}"
    fi
    if [[ -d "$resolved_art" ]]; then
      log "Purging managed artifact subdirectories in ${resolved_art} (preserving .env)"
      local subdir
      for subdir in models fhe ezkl results plaintext mock_zk zkp cache .cache hf_cache; do
        if [[ -d "${resolved_art}/${subdir}" ]]; then
          run_cmd rm -rf "${resolved_art}/${subdir}"
        fi
      done
      if [[ "$DRY_RUN" -eq 0 ]]; then
        rmdir "$resolved_art" 2>/dev/null || true
      fi
    fi
  fi
}

main() {
  parse_args "$@"

  if [[ "$UNINSTALL" -eq 1 ]]; then
    uninstall_managed
    return 0
  fi

  if [[ "$INIT_ENV" -eq 1 ]]; then
    init_env_file
  fi

  if [[ "$MODE" == "wheel" ]]; then
    install_wheel_mode
  else
    install_project_mode
  fi

  log "Done. Activate or invoke ${PREFIX}/bin/zkml-emotion --help"
}

main "$@"
