#!/usr/bin/env bash
set -euo pipefail

demo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec conda run --no-capture-output -n x_gaussian python "$demo_dir/app.py" "$@"
