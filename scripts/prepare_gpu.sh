#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/prepare_gpu.sh [--test] [-- <tinyllm arguments>]

Build the CUDA extension for the active Python environment.

  --test    Run the CUDA kernel test suite. Requires a visible CUDA GPU.
  --        Pass the remaining arguments to python -m tinyllm after the build.
  --help    Show this help.

The script runs from the repository root. Relative model paths are resolved there.
Set PYTHON_BIN to use a different Python executable. CUDA_HOME, MAX_JOBS, and
TORCH_CUDA_ARCH_LIST are passed through to the existing CUDA builder.
EOF
}

run_tests=false
while (($#)); do
    case "$1" in
        --test)
            run_tests=true
            shift
            ;;
        --)
            shift
            if (($# == 0)); then
                printf 'Pass tinyllm arguments after --.\n' >&2
                exit 2
            fi
            break
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            printf 'Unknown option: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin=${PYTHON_BIN:-python}

if [[ "$run_tests" == true ]]; then
    "$python_bin" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else "--test requires a visible CUDA GPU")'
fi

"$python_bin" -m tinyllm.ops.build_cuda_kernels

if [[ "$run_tests" == true ]]; then
    "$python_bin" -m unittest discover -s tests/kernels -t . -v
fi

if (($#)); then
    exec "$python_bin" -m tinyllm "$@"
fi
