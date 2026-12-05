#!/usr/bin/env bash
# Regenerate requirements.lock from a clean runtime-only install.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
python3 -m venv "$tmp/v"
"$tmp/v/bin/pip" install -q -e .
{ echo "# Pinned runtime versions (pip freeze of a clean 'pip install -e .'). Regenerate with scripts/lock.sh"
  "$tmp/v/bin/pip" freeze --exclude-editable; } > requirements.lock
rm -rf "$tmp"
echo "wrote requirements.lock"
