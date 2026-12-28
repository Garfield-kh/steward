#!/usr/bin/env bash
# Run after sourcing CANN's set_env.sh. Do not replace a loaded shared object in place.
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
out="${1:?usage: bash build_dynamics.sh BUILD_DIR}"
mkdir -p "$out"
tmp="$(mktemp -d "$out/x5.XXXXXX")"
trap 'rm -f "$tmp/dynamics.so" "$tmp/cloth.so" "$tmp/constraints.so" "$tmp/table_dynamics.so"; rmdir "$tmp"' EXIT
compile() {
    local source=$1 target=$2
    shift 2
    bisheng -x asc "$@" --npu-arch=dav-2201 -O2 -shared -fPIC "$src/$source.asc" -o "$tmp/$target.so" -lascendcl -lruntime
}
# Compile the experimental path separately so it cannot change the default
# solver's floating-point instruction order or the recorded X5 trajectories.
compile x5_dynamics dynamics
compile x5_dynamics table_dynamics -DSTEWARD_TABLE_LAYER
compile cloth_dynamics cloth
compile constraints constraints
mv "$tmp/constraints.so" "$out/constraints.so"
mv "$tmp/table_dynamics.so" "$out/table_dynamics.so"
mv "$tmp/cloth.so" "$out/cloth.so"
mv "$tmp/dynamics.so" "$out/dynamics.so"
