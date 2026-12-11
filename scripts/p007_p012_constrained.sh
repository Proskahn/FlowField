#!/usr/bin/env bash
# Run a constrained-optimizer campaign. Put THIS script under nohup.
set -o pipefail

flowfield_usage() {
    cat <<'HELP'
Usage: bash scripts/p007_p012_constrained.sh --output NEW_DIRECTORY [options]

Runs alcmaes, furbo, qnei, scbo, sres sequentially for P007 and P012.
With --parallel, each optimizer uses a distinct allowed physical CPU core;
its selected problems and seeds still run sequentially (Linux/native only).
Defaults: 100 attempts per problem/optimizer/seed, seed 42, native OpenFOAM,
          IOH logging, population 4, sigma 0.1, CBO initialization 10/batch 4.
A baseline counts toward each run's budget. Default campaign: 10 runs/1000 attempts.

Options:
  --output DIR             Required fresh campaign directory
  --budget N               Attempts per run (default 100)
  --seeds N [N ...]        Independent seeds (default 42)
  --backend native|docker  Execution backend (default native)
  --parallel               Five optimizer workers on five distinct physical cores
  --problems P007 [P012]   Select either or both (default both)
  --config FILE            Config JSON, only with one selected problem
  --timeout SECONDS        Timeout per CFD command (default 1800)
  --population N           AL-CMA-ES population/SRES offspring (default 4)
  --sigma VALUE            AL-CMA-ES/SRES normalized step size (default 0.1)
  --cbo-initial-points N   SCBO/FuRBO/qnei initialization including baseline
  --cbo-candidates N       Constrained BO candidate pool
  --cbo-batch-size N       Constrained BO batch size
  --cbo-mc-samples N       qnei Monte Carlo sample count
  --failure-penalty VALUE  Explicit continuation policy for failed CFD attempts
  --no-ioh                 Keep JSON traces without IOH export
  --check-only             Check setup and print plan; no CFD/campaign directory

Native setup overrides: FLOWFIELD_VENV, FLOWFIELD_OPENFOAM_BASHRC,
FLOWFIELD_MPI_MODULE. Docker needs the existing opencfd/openfoam-default:2312
image; this launcher never installs packages or pulls images.
HELP
}

flowfield_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)" || exit 1
flowfield_venv="${FLOWFIELD_VENV:-$flowfield_root/.venv}"
flowfield_bashrc="${FLOWFIELD_OPENFOAM_BASHRC:-$HOME/OpenFOAM/OpenFOAM-v2312/etc/bashrc}"
flowfield_output=
flowfield_budget=100
flowfield_timeout=1800
flowfield_backend=native
flowfield_seeds=(42)
flowfield_problems=(P007 P012)
flowfield_extra=()
flowfield_check_only=false
flowfield_ioh=true
flowfield_parallel=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h) flowfield_usage; exit 0 ;;
        --check-only) flowfield_check_only=true; shift ;;
        --parallel) flowfield_parallel=true; shift ;;
        --no-ioh) flowfield_ioh=false; flowfield_extra+=(--no-ioh); shift ;;
        --output|--budget|--timeout|--backend)
            if [[ $# -lt 2 || $2 == --* ]]; then echo "Missing value for $1" >&2; exit 2; fi
            case "$1" in
                --output) flowfield_output=$2 ;;
                --budget) flowfield_budget=$2 ;;
                --timeout) flowfield_timeout=$2 ;;
                --backend) flowfield_backend=$2 ;;
            esac
            shift 2 ;;
        --seeds|--problems)
            flowfield_option=$1; shift
            flowfield_values=()
            while [[ $# -gt 0 && $1 != --* ]]; do flowfield_values+=("$1"); shift; done
            if [[ ${#flowfield_values[@]} == 0 ]]; then echo "Missing values for $flowfield_option" >&2; exit 2; fi
            if [[ $flowfield_option == --seeds ]]; then flowfield_seeds=("${flowfield_values[@]}")
            else flowfield_problems=("${flowfield_values[@]}"); fi ;;
        --config|--population|--sigma|--cbo-initial-points|--cbo-candidates|--cbo-batch-size|--cbo-mc-samples|--failure-penalty)
            if [[ $# -lt 2 || $2 == --* ]]; then echo "Missing value for $1" >&2; exit 2; fi
            flowfield_extra+=("$1" "$2"); shift 2 ;;
        *) echo "Unknown option: $1" >&2; flowfield_usage >&2; exit 2 ;;
    esac
done
if [[ -z "$flowfield_output" ]]; then echo '--output NEW_DIRECTORY is required.' >&2; exit 2; fi
if [[ $flowfield_backend != native && $flowfield_backend != docker ]]; then
    echo '--backend must be native or docker.' >&2; exit 2
fi
if [[ $flowfield_parallel == true && $flowfield_backend != native ]]; then
    echo '--parallel requires Linux/native execution; Docker containers do not inherit taskset affinity.' >&2
    exit 2
fi
for flowfield_problem in "${flowfield_problems[@]}"; do
    if [[ $flowfield_problem != P007 && $flowfield_problem != P012 ]]; then
        echo 'Only P007 and P012 are supported by this launcher.' >&2; exit 2
    fi
done
cd "$flowfield_root" || exit 1
if [[ -e "$flowfield_output" || -L "$flowfield_output" ]]; then
    echo "Output already exists: $flowfield_output. Choose a fresh campaign directory." >&2; exit 1
fi
if [[ ! -r "$flowfield_venv/bin/activate" || ! -x "$flowfield_venv/bin/python" ]]; then
    echo "Missing Python environment: $flowfield_venv" >&2; exit 1
fi
# Python must be activated BEFORE MPI/OpenFOAM, since activate can reset PATH.
source "$flowfield_venv/bin/activate" || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ $flowfield_backend == native ]]; then
    flowfield_native_ready=false
    if [[ -z ${FLOWFIELD_OPENFOAM_BASHRC+x} && (${WM_PROJECT_VERSION:-} == v2312 || ${WM_PROJECT_VERSION:-} == 2312) ]] \
        && command -v checkMesh >/dev/null && command -v wmake >/dev/null; then
        flowfield_native_ready=true
    fi
    if [[ $flowfield_native_ready != true ]]; then
        if [[ ! -r "$flowfield_bashrc" ]]; then
            echo "Missing OpenFOAM bashrc: $flowfield_bashrc. Set FLOWFIELD_OPENFOAM_BASHRC." >&2; exit 1
        fi
        if ! type module >/dev/null 2>&1; then
            for flowfield_init in /etc/profile.d/modules.sh /usr/share/Modules/init/bash; do
                if [[ -r "$flowfield_init" ]]; then source "$flowfield_init" || exit 1; break; fi
            done
        fi
        if type module >/dev/null 2>&1; then
            flowfield_mpi="${FLOWFIELD_MPI_MODULE:-mpi/openmpi-x86_64}"
            module unload "$flowfield_mpi" || exit 1
            module load "$flowfield_mpi" || exit 1
        fi
        # No positional arguments reach OpenFOAM's bashrc.
        source "$flowfield_bashrc" || exit 1
    fi
    hash -r
    if [[ ${WM_PROJECT_VERSION:-} != v2312 && ${WM_PROJECT_VERSION:-} != 2312 ]]; then
        echo 'Expected OpenCFD OpenFOAM v2312. No cases started.' >&2; exit 1
    fi
    for flowfield_command in checkMesh wmake; do
        command -v "$flowfield_command" >/dev/null || { echo "Missing $flowfield_command. No cases started." >&2; exit 1; }
    done
    checkMesh -help >/dev/null || exit 1
fi

flowfield_args=(benchmark --problems "${flowfield_problems[@]}"
    --optimizers alcmaes furbo qnei scbo sres --regime single
    --budget "$flowfield_budget" --seeds "${flowfield_seeds[@]}"
    --backend "$flowfield_backend" --timeout "$flowfield_timeout"
    --output "$flowfield_output" "${flowfield_extra[@]}")

# Validate the complete plan before importing optional numerical backends or
# creating experiment files. Preserve the plan in the caller's nohup log.
"$flowfield_venv/bin/python" -m flowfield "${flowfield_args[@]}" --dry-run || exit $?
"$flowfield_venv/bin/python" - "$flowfield_backend" "$flowfield_timeout" "$flowfield_ioh" "${flowfield_problems[@]}" <<'PY'
import sys
try:
    import cma
    import numpy
    from flowfield.optimization.constrained import dependencies
    from flowfield.optimization import create_sampler
    from flowfield.benchmarking.ioh import _ioh
    from flowfield import create_problem
    from flowfield.runtime import Runtime
    dependencies()
    if sys.argv[3] == 'true':
        _ioh()
    for name in sys.argv[4:]:
        problem = create_problem(name)
        problem.preflight()
        if tuple(getattr(problem, 'constraint_names', ())) != ('fluid_volume',):
            raise RuntimeError(f'{name} lacks declared fluid_volume metadata; update this checkout before constrained optimization')
        if getattr(problem, 'constrained_objective_field', None) != 'unpenalized_objective':
            raise RuntimeError(f'{name} lacks the native constrained objective adapter; update this checkout before constrained optimization')
        # Constructors check the installed optimizer APIs without requesting
        # designs, evaluating CFD, or writing experiment/logger directories.
        for method in ('alcmaes', 'furbo', 'qnei', 'scbo', 'sres'):
            create_sampler(method, problem, seed=42, initial=problem.initial_design())
    runtime = Runtime(backend=sys.argv[1], timeout_s=float(sys.argv[2]))
    info = runtime.resolve(commands=('checkMesh',))
    print('Optimizer, constraint-interface and runtime preflight passed:', info['backend'], flush=True)
except (ImportError, ValueError, RuntimeError) as exc:
    print(f'Preflight failed: {exc}', file=sys.stderr)
    raise SystemExit(1)
PY
flowfield_status=$?
if [[ $flowfield_status != 0 ]]; then exit "$flowfield_status"; fi
if [[ $flowfield_parallel == true ]]; then
    for flowfield_command in flock taskset; do
        command -v "$flowfield_command" >/dev/null || { echo "Missing $flowfield_command for --parallel." >&2; exit 1; }
    done
    flowfield_core_text=$("$flowfield_venv/bin/python" - --physical-cores <<'PY'
import os
from pathlib import Path
import sys
try:
    if sys.platform != 'linux' or not hasattr(os, 'sched_getaffinity'):
        raise RuntimeError('--parallel requires Linux CPU affinity and topology information')
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = ((topology / 'physical_package_id').read_text().strip(),
               (topology / 'core_id').read_text().strip())
        cores.setdefault(key, cpu)
    if len(cores) < 5:
        raise RuntimeError(f'--parallel needs 5 allowed physical cores; found {len(cores)}')
    print(' '.join(str(cpu) for cpu in list(cores.values())[:5]))
except (OSError, RuntimeError) as exc:
    print(f'CPU preflight failed: {exc}', file=sys.stderr)
    raise SystemExit(1)
PY
    ) || exit $?
    read -r -a flowfield_cores <<< "$flowfield_core_text"
    if [[ ${#flowfield_cores[@]} != 5 ]]; then echo 'CPU preflight did not return five cores.' >&2; exit 1; fi
    for flowfield_core in "${flowfield_cores[@]}"; do
        taskset -c "$flowfield_core" true || exit 1
    done
    printf 'Parallel worker cores (alcmaes furbo qnei scbo sres): %s\n' "$flowfield_core_text"
fi
if [[ $flowfield_check_only == true ]]; then
    echo 'Check complete. No CFD or campaign directory was created.'
    exit 0
fi
if [[ $flowfield_parallel == true ]]; then
    # Keep the lock inode, even after completion. A second launcher targeting
    # the same path must not replace a lock another process already holds.
    mkdir -p "$(dirname "$flowfield_output")" || exit 1
    exec 9>"${flowfield_output}.lock" || exit 1
    flock -n 9 || { echo "Campaign is already locked: $flowfield_output" >&2; exit 1; }
    mkdir "$flowfield_output" || exit 1

    flowfield_worker() {
        local flowfield_python=$1 flowfield_method=$2 flowfield_folder=$3
        local flowfield_worker_budget=$4 flowfield_worker_backend=$5 flowfield_worker_timeout=$6
        shift 6
        local flowfield_count=$1; shift
        local flowfield_worker_seeds=("${@:1:flowfield_count}"); shift "$flowfield_count"
        flowfield_count=$1; shift
        local flowfield_worker_problems=("${@:1:flowfield_count}"); shift "$flowfield_count"
        local flowfield_worker_extra=("$@")
        local flowfield_problem flowfield_seed flowfield_lower flowfield_run flowfield_code
        local flowfield_worker_status=0
        printf '%s\n' "$$" > "$flowfield_folder/campaign.pid"
        printf 'Optimizer %s started, PID %s\n' "$flowfield_method" "$$"
        for flowfield_problem in "${flowfield_worker_problems[@]}"; do
            flowfield_lower=$(printf '%s' "$flowfield_problem" | tr '[:upper:]' '[:lower:]')
            for flowfield_seed in "${flowfield_worker_seeds[@]}"; do
                flowfield_run="$flowfield_folder/$flowfield_lower-$flowfield_method-$flowfield_seed"
                printf 'Starting %s seed %s: %s.log\n' "$flowfield_problem" "$flowfield_seed" "$flowfield_run"
                "$flowfield_python" -m flowfield optimize --problem "$flowfield_problem" \
                    --optimizer "$flowfield_method" --regime single --seed "$flowfield_seed" \
                    --budget "$flowfield_worker_budget" --backend "$flowfield_worker_backend" \
                    --timeout "$flowfield_worker_timeout" --output "$flowfield_run" \
                    "${flowfield_worker_extra[@]}" > "$flowfield_run.log" 2>&1
                flowfield_code=$?
                printf 'Finished %s seed %s, exit %s\n' "$flowfield_problem" "$flowfield_seed" "$flowfield_code"
                if [[ $flowfield_code != 0 ]]; then flowfield_worker_status=1; fi
            done
        done
        printf 'Optimizer %s finished, exit %s\n' "$flowfield_method" "$flowfield_worker_status"
        return "$flowfield_worker_status"
    }
    export -f flowfield_worker
    flowfield_worker_options=()
    for flowfield_option in "${flowfield_extra[@]}"; do
        if [[ $flowfield_option != --no-ioh ]]; then flowfield_worker_options+=("$flowfield_option"); fi
    done
    if [[ $flowfield_ioh == true ]]; then flowfield_worker_options+=(--ioh); fi
    flowfield_methods=(alcmaes furbo qnei scbo sres)
    flowfield_pids=()
    for flowfield_index in 0 1 2 3 4; do
        flowfield_method=${flowfield_methods[$flowfield_index]}
        flowfield_folder="$flowfield_output/$flowfield_method"
        mkdir "$flowfield_folder" || exit 1
        taskset -c "${flowfield_cores[$flowfield_index]}" bash -c 'flowfield_worker "$@"' bash \
            "$flowfield_venv/bin/python" "$flowfield_method" "$flowfield_folder" \
            "$flowfield_budget" "$flowfield_backend" "$flowfield_timeout" \
            "${#flowfield_seeds[@]}" "${flowfield_seeds[@]}" \
            "${#flowfield_problems[@]}" "${flowfield_problems[@]}" "${flowfield_worker_options[@]}" \
            > "$flowfield_folder/campaign.log" 2>&1 &
        flowfield_pids+=("$!")
        printf 'Started %s on CPU %s, PID %s\n' "$flowfield_method" "${flowfield_cores[$flowfield_index]}" "$!"
    done
    flowfield_status=0
    for flowfield_pid in "${flowfield_pids[@]}"; do
        wait "$flowfield_pid" || flowfield_status=1
    done
    printf 'Parallel campaign finished, exit %s: %s\n' "$flowfield_status" "$flowfield_output"
    exit "$flowfield_status"
fi
printf 'Starting sequential campaign: %s\n' "$flowfield_output"
exec "$flowfield_venv/bin/python" -m flowfield "${flowfield_args[@]}"
