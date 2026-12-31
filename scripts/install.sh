#!/usr/bin/env bash
# Install this package and the pinned SpecForge commit into the given Python.
#
# SpecForge goes in with --no-deps: it pins a different torch from SGLang, and
# its benchmark package needs neither torch nor the training dependencies.
set -euo pipefail

PYTHON="${PYTHON:-python3}"
SPECFORGE_SHA="d11d64becb30b821a40370a997ae00f0f980a477"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if command -v uv >/dev/null; then
  pip_install() { uv pip install --python "$PYTHON" "$@"; }
else
  pip_install() { "$PYTHON" -m pip install "$@"; }
fi

if [ "${ON_SGLANG_IMAGE:-0}" = 1 ]; then
  # The image already has a consistent set; only add what is missing so that
  # nothing SGLang depends on gets upgraded.
  pip_install --no-deps -e "$ROOT"
  "$PYTHON" - <<'PY' || { echo "Install the missing modules above, then rerun." >&2; exit 1; }
import importlib.util, sys
missing = [m for m in ("aiohttp", "fsspec", "huggingface_hub", "jinja2", "psutil", "pyarrow",
                       "pydantic", "requests", "tqdm", "transformers", "yaml")
           if importlib.util.find_spec(m) is None]
if missing:
    print("missing modules:", *missing, file=sys.stderr)
sys.exit(bool(missing))
PY
else
  pip_install -e "$ROOT[dev]"
fi
pip_install --no-deps "specforge @ git+https://github.com/sgl-project/SpecForge@${SPECFORGE_SHA}"
"$PYTHON" -c "import adaptive_serving.runner" && echo "installed"
