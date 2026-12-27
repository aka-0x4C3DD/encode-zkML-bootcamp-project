#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

MODE="${1:---offline}"

if [[ "$MODE" != "--offline" && "$MODE" != "--online" ]]; then
  echo "Usage: $0 [--offline|--online]" >&2
  exit 2
fi

PY_VERSION="$(tr -d '[:space:]' < .python-version)"
if [[ -z "$PY_VERSION" ]]; then
  echo "ERROR: .python-version is empty." >&2
  exit 1
fi

echo "[drift] SSOT Python version: ${PY_VERSION}"

if ! grep -Fq "FROM python:${PY_VERSION}-slim" Dockerfile; then
  echo "ERROR: Dockerfile base image does not match .python-version (${PY_VERSION})." >&2
  exit 1
fi

if ! grep -Fq "FROM python:${PY_VERSION}-slim@sha256:" Dockerfile; then
  echo "ERROR: Dockerfile must pin python:${PY_VERSION}-slim by immutable sha256 digest." >&2
  exit 1
fi

if [[ ! -f ".devcontainer/Dockerfile.dev" ]] || ! grep -Fq "FROM python:${PY_VERSION}-slim@sha256:" .devcontainer/Dockerfile.dev; then
  echo "ERROR: .devcontainer/Dockerfile.dev base image must pin python:${PY_VERSION}-slim by sha256 digest." >&2
  exit 1
fi

PY_NODOT="${PY_VERSION//./}"
if ! grep -Fq "target-version = \"py${PY_NODOT}\"" pyproject.toml; then
  echo "ERROR: pyproject.toml ruff target-version does not match py${PY_NODOT}." >&2
  exit 1
fi

if ! grep -Fq 'requires-python = ">=3.12,<3.15"' pyproject.toml; then
  echo "ERROR: pyproject.toml requires-python must be >=3.12,<3.15." >&2
  exit 1
fi

if ! grep -Fq 'numpy>=2.5.5' pyproject.toml; then
  echo "ERROR: pyproject.toml must constrain numpy>=2.5.5." >&2
  exit 1
fi

if grep -Eq '^numpy==2\.4\.' requirements.txt; then
  echo "ERROR: requirements.txt pins vulnerable numpy 2.4.x." >&2
  exit 1
fi

if python3 -c 'import sys, tomllib; pkgs = tomllib.load(open("uv.lock", "rb")).get("package", []); sys.exit(0 if any(p.get("name") == "numpy" and str(p.get("version", "")).startswith("2.4.") for p in pkgs) else 1)'; then
  echo "ERROR: uv.lock contains vulnerable numpy 2.4.x." >&2
  exit 1
fi

if ! grep -Fq 'package-ecosystem: "uv"' .github/dependabot.yml || ! grep -Fq 'package-ecosystem: "github-actions"' .github/dependabot.yml; then
  echo "ERROR: .github/dependabot.yml missing required uv or github-actions ecosystems." >&2
  exit 1
fi

if command -v uv >/dev/null 2>&1; then
  if ! uv lock --check; then
    echo "ERROR: uv.lock is out of sync with pyproject.toml. Run: uv lock" >&2
    exit 1
  fi
  if ! uv_exported="$(uv export --frozen --no-dev --extra fhe --extra zkp --no-emit-project)"; then
    echo "ERROR: Failed to export locked dependencies from uv.lock." >&2
    exit 1
  fi
  if ! diff -u <(grep -v '^#' requirements.txt) <(printf '%s\n' "$uv_exported" | grep -v '^#') >&2; then
    echo "ERROR: requirements.txt has drifted from uv.lock. Run: uv export --frozen --no-dev --extra fhe --extra zkp --no-emit-project -o requirements.txt" >&2
    exit 1
  fi
else
  echo "WARNING: uv not found; skipping uv.lock/requirements.txt parity checks." >&2
fi

while IFS= read -r line; do
  if [[ "$line" =~ uses:[[:space:]]*([^[:space:]]+) ]]; then
    ref="${BASH_REMATCH[1]}"
    if [[ ! "$ref" =~ @[0-9a-f]{40}$ ]]; then
      echo "ERROR: Unpinned action reference in workflow: ${ref}" >&2
      exit 1
    fi
  fi
done < <(cat .github/workflows/*.yml)

echo "[drift] Offline parity and SHA-pin checks passed."

if [[ "$MODE" == "--online" ]]; then
  python3 - "$PY_VERSION" <<'PY'
import datetime, json, sys, urllib.request

target = sys.argv[1]
with urllib.request.urlopen("https://endoflife.date/api/python.json", timeout=15) as resp:
    cycles = json.load(resp)

today = datetime.date.today().isoformat()
match = next((c for c in cycles if str(c.get("cycle")) == target), None)
if match is None:
    print(f"ERROR: Python cycle {target} not found on endoflife.date", file=sys.stderr)
    sys.exit(1)

eol = match.get("eol")
if isinstance(eol, str) and eol <= today:
    print(f"ERROR: Python {target} reached EOL on {eol}", file=sys.stderr)
    sys.exit(1)
if eol is True:
    print(f"ERROR: Python {target} is marked EOL", file=sys.stderr)
    sys.exit(1)

latest_active = cycles[0].get("cycle")
print(f"[drift] Online check OK: Python {target} supported (eol={eol}, latest_cycle={latest_active}).")
PY
fi
