#!/usr/bin/env bash
source "$(dirname -- "$0")/runtime.sh"
select_device "${FOUNDATION_NPU:-${ASCEND_RT_VISIBLE_DEVICES:-}}"
"$python_bin" -B "$services_dir/preflight.py" foundation
exec "$python_bin" -B -u "$services_dir/launch_7450.py"
