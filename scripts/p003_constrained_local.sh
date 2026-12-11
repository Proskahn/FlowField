#!/usr/bin/env bash
# Run as a child shell so setup failures cannot exit the calling terminal.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    printf 'Run with bash scripts/p003_constrained_local.sh; do not source this file.\n' >&2
    return 0
fi

# OpenFOAM setup is not compatible with nounset/errexit. Enable them later.
set +e +u
set -o pipefail
flowfield_check_only=false
flowfield_tuned=false
flowfield_alcmaes_only=false
flowfield_sigma=''
while (( $# )); do
case "$1" in
    --help|-h)
        cat <<'HELP'
Usage: bash scripts/p003_constrained_local.sh [--check-only]
       bash scripts/p003_constrained_local.sh --tuned-sres-scbo [--check-only]
       bash scripts/p003_constrained_local.sh --alcmaes-only [--sigma VALUE] [--check-only]

Load the project Python environment, optional MPI module, and OpenFOAM v2312.
Validate the native runtime and launch plan. With --check-only,
stop without CFD, files, or background jobs. Otherwise verify one baseline
CFD case, then launch AL-CMA-ES, SRES, FuRBO, SCBO and qnei with nohup.

Fixed protocol: default P003 (2145 variables), seeds 42–46, budget 100,
shared p003-local initialization (10 points, radius .003, offset .001),
ES population 4/sigma .1, BO batch 4, failure penalty 1000000, IOH enabled.
Each optimizer gets a different physical core and runs its seeds sequentially.

With --tuned-sres-scbo, launch only SRES and SCBO on two physical cores:
  SRES sigma .003; SCBO length initial .02, minimum .0001, maximum .08,
  failure tolerance 3 complete batches. All other campaign controls are retained.

With --alcmaes-only, launch only AL-CMA-ES on one physical core:
  Initial sigma .003, adjustable with --sigma VALUE (finite, 0 < VALUE <= .5).
  Population 4 and all other campaign controls are retained.
  The two subset profiles cannot be combined. --sigma requires --alcmaes-only.

Optional environment overrides:
  FLOWFIELD_VENV             Python environment (default: project/.venv)
  FLOWFIELD_OPENFOAM_BASHRC   OpenFOAM etc/bashrc
                            (default: ~/OpenFOAM/OpenFOAM-v2312/etc/bashrc)
  FLOWFIELD_MPI_MODULE       MPI module (default: mpi/openmpi-x86_64)
  FLOWFIELD_RUNS_DIR         Parent for fresh result folders
                            (default: project/runs/p003/2145d)
  FLOWFIELD_CPUS             Space-separated allowed CPU IDs, one per optimizer
                            (default: one CPU per physical core, in CPU order)
HELP
        exit 0 ;;
    --check-only) flowfield_check_only=true ;;
    --tuned-sres-scbo) flowfield_tuned=true ;;
    --alcmaes-only) flowfield_alcmaes_only=true ;;
    --sigma)
        if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
            printf 'Missing value for --sigma. Use --help.\n' >&2
            exit 2
        fi
        flowfield_sigma="$2"
        shift ;;
    *) printf 'Unknown argument: %s. Use --help.\n' "$1" >&2; exit 2 ;;
esac
shift
done
set --  # OpenFOAM treats positional arguments as configuration overrides.
if [[ "$flowfield_tuned" == true && "$flowfield_alcmaes_only" == true ]]; then
    printf 'Choose either --tuned-sres-scbo or --alcmaes-only.\n' >&2
    exit 2
fi
if [[ -n "$flowfield_sigma" && "$flowfield_alcmaes_only" != true ]]; then
    printf '%s\n' '--sigma requires --alcmaes-only.' >&2
    exit 2
fi
flowfield_methods=(alcmaes sres furbo scbo qnei)
flowfield_prefix=constrained-local
if [[ "$flowfield_alcmaes_only" == true ]]; then
    flowfield_methods=(alcmaes)
    flowfield_prefix=constrained-local-alcmaes
    flowfield_sigma="${flowfield_sigma:-0.003}"
elif [[ "$flowfield_tuned" == true ]]; then
    flowfield_methods=(sres scbo)
    flowfield_prefix=constrained-local-tuned
fi
flowfield_core_count=${#flowfield_methods[@]}

flowfield_stage='locating the project'
trap 'flowfield_code=$?; if (( flowfield_code != 0 )); then printf "Launcher stopped while %s (exit %s).\n" "$flowfield_stage" "$flowfield_code" >&2; fi' EXIT
flowfield_fail() { printf '%s\n' "$*" >&2; exit 1; }
flowfield_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)" || exit 1
cd "$flowfield_root" || exit 1
flowfield_venv="${FLOWFIELD_VENV:-$flowfield_root/.venv}"
flowfield_bashrc="${FLOWFIELD_OPENFOAM_BASHRC:-$HOME/OpenFOAM/OpenFOAM-v2312/etc/bashrc}"
flowfield_runs="${FLOWFIELD_RUNS_DIR:-$flowfield_root/runs/p003/2145d}"

flowfield_stage='loading Python'
[[ -r "$flowfield_venv/bin/activate" && -x "$flowfield_venv/bin/python" ]] ||
    flowfield_fail "Missing Python environment: $flowfield_venv. Set FLOWFIELD_VENV to the installed environment."
source "$flowfield_venv/bin/activate" || exit 1
for flowfield_program in flowfield-benchmark flowfield-p003; do
    [[ -x "$flowfield_venv/bin/$flowfield_program" ]] ||
        flowfield_fail "Missing $flowfield_venv/bin/$flowfield_program; install the project in this environment."
done

flowfield_stage='locating OpenFOAM'
[[ -r "$flowfield_bashrc" ]] ||
    flowfield_fail "Missing OpenFOAM bashrc: $flowfield_bashrc. Set FLOWFIELD_OPENFOAM_BASHRC to the installed v2312 etc/bashrc."

flowfield_stage='loading MPI'
if ! type module >/dev/null 2>&1; then
    for flowfield_module_init in /etc/profile.d/modules.sh /usr/share/Modules/init/bash; do
        if [[ -r "$flowfield_module_init" ]]; then
            source "$flowfield_module_init" || exit 1
            break
        fi
    done
fi
if type module >/dev/null 2>&1; then
    flowfield_mpi="${FLOWFIELD_MPI_MODULE:-mpi/openmpi-x86_64}"
    module unload "$flowfield_mpi" || exit 1
    module load "$flowfield_mpi" || exit 1
fi

flowfield_stage='loading OpenFOAM'
printf 'Loading OpenFOAM: %s\n' "$flowfield_bashrc"
source "$flowfield_bashrc" || exit 1
hash -r
[[ ${WM_PROJECT_VERSION:-} == 2312 || ${WM_PROJECT_VERSION:-} == v2312 ]] ||
    flowfield_fail "Expected OpenCFD OpenFOAM v2312; loaded: ${WM_PROJECT_VERSION:-none}."
for flowfield_program in checkMesh wmake taskset nohup; do
    command -v "$flowfield_program" >/dev/null ||
        flowfield_fail "Missing $flowfield_program after loading $flowfield_bashrc."
done
flowfield_stage='checking OpenFOAM executable libraries'
checkMesh -help >/dev/null ||
    flowfield_fail 'checkMesh cannot execute; inspect the loader/library error above.'

set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

flowfield_stage="selecting $flowfield_core_count allowed physical cores"
flowfield_cpu_list="$("$flowfield_venv/bin/python" - "$flowfield_core_count" <<'PY'
import os
from pathlib import Path
import sys

if not hasattr(os, 'sched_getaffinity'):
    raise SystemExit('This native CPU-pinned launcher requires Linux.')
count = int(sys.argv[1])
allowed = sorted(os.sched_getaffinity(0))
cores = {}
identities = {}
for cpu in allowed:
    topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    key = tuple((topology / name).read_text().strip()
                for name in ('physical_package_id', 'core_id'))
    cores.setdefault(key, cpu)
    identities[cpu] = key
override = os.environ.get('FLOWFIELD_CPUS')
if override is not None:
    try:
        selected = [int(value) for value in override.split()]
    except ValueError:
        raise SystemExit('FLOWFIELD_CPUS must contain space-separated integer CPU IDs.')
    if len(selected) != count or len(set(selected)) != count:
        raise SystemExit(f'FLOWFIELD_CPUS must contain exactly {count} distinct CPU IDs.')
    if any(cpu not in identities for cpu in selected):
        raise SystemExit(f'FLOWFIELD_CPUS must use allowed CPUs: {allowed}.')
    if len({identities[cpu] for cpu in selected}) != count:
        raise SystemExit('FLOWFIELD_CPUS must select distinct physical cores, not sibling threads.')
else:
    if len(cores) < count:
        raise SystemExit(f'Need {count} allowed physical cores; found {len(cores)}.')
    selected = list(cores.values())[:count]
print(*selected)
PY
)"
read -r -a flowfield_cpus <<< "$flowfield_cpu_list"
[[ ${#flowfield_cpus[@]} == "$flowfield_core_count" ]] ||
    flowfield_fail "CPU selection did not return $flowfield_core_count CPUs."
printf 'OpenFOAM %s; selected CPUs: %s\n' "$WM_PROJECT_VERSION" "$flowfield_cpu_list"

flowfield_common=(
    --problem P003 --regime single --seeds 42 43 44 45 46 --budget 100
    --initialization p003-local --initialization-points 10
    --initialization-radius 0.003 --initialization-offset 0.001
    --cbo-initial-points 10 --cbo-candidates 2048 --cbo-batch-size 4 --cbo-mc-samples 128
    --failure-penalty 1000000 --backend native --timeout 1800
)
flowfield_stage='validating optimizer arguments'
flowfield_plan_options=(--population 4 --sigma 0.1)
flowfield_scbo_options=()
if [[ "$flowfield_alcmaes_only" == true ]]; then
    flowfield_plan_options=(--population 4 --sigma "$flowfield_sigma")
elif [[ "$flowfield_tuned" == true ]]; then
    flowfield_scbo_options=(--scbo-length-initial 0.02 --scbo-length-min 0.0001
        --scbo-length-max 0.08 --scbo-failure-tolerance 3)
    flowfield_plan_options=(--population 4 --sigma 0.003 "${flowfield_scbo_options[@]}")
fi
"$flowfield_venv/bin/flowfield-benchmark" "${flowfield_common[@]}" \
    --optimizers "${flowfield_methods[@]}" "${flowfield_plan_options[@]}" \
    --output "$flowfield_runs/plan-only" --dry-run >/dev/null
if [[ "$flowfield_check_only" == true ]]; then
    printf 'Setup and launch plan passed. No CFD, result files, or jobs were started.\n'
    exit 0
fi

flowfield_stage='creating the result directory'
mkdir -p "$flowfield_runs"
flowfield_results="$(mktemp -d "$flowfield_runs/$flowfield_prefix-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
printf 'Results: %s\n' "$flowfield_results"
flowfield_stage='verifying the baseline CFD case'
printf 'Running one baseline CFD check outside optimizer budgets. Log: %s/preflight.log\n' "$flowfield_results"
if ! taskset -c "${flowfield_cpus[0]}" "$flowfield_venv/bin/flowfield-p003" smoke \
    --backend native --timeout 1800 --output "$flowfield_results/preflight" \
    > "$flowfield_results/preflight.log" 2>&1; then
    tail -n 60 "$flowfield_results/preflight.log" >&2
    flowfield_fail "Baseline check failed. No optimizer jobs started. Inspect $flowfield_results/preflight.log"
fi

flowfield_launch() {
    local optimizer="$1" cpu="$2"
    shift 2
    nohup taskset -c "$cpu" "$flowfield_venv/bin/flowfield-benchmark" \
        "${flowfield_common[@]}" --optimizers "$optimizer" \
        --output "$flowfield_results/$optimizer" "$@" \
        > "$flowfield_results/$optimizer.log" 2>&1 < /dev/null &
    local pid=$!
    printf '%s\n' "$pid" > "$flowfield_results/$optimizer.pid"
    printf '%s\t%s\t%s\n' "$optimizer" "$cpu" "$pid" >> "$flowfield_results/cpu-map.tsv"
    printf '%-8s CPU=%s PID=%s\n' "$optimizer" "$cpu" "$pid"
}
flowfield_stage='launching optimizer jobs'
printf 'optimizer\tcpu\tpid\n' > "$flowfield_results/cpu-map.tsv"
if [[ "$flowfield_alcmaes_only" == true ]]; then
    flowfield_launch alcmaes "${flowfield_cpus[0]}" --population 4 --sigma "$flowfield_sigma"
elif [[ "$flowfield_tuned" == true ]]; then
    flowfield_launch sres "${flowfield_cpus[0]}" --population 4 --sigma 0.003
    flowfield_launch scbo "${flowfield_cpus[1]}" "${flowfield_scbo_options[@]}"
else
    flowfield_launch alcmaes "${flowfield_cpus[0]}" --population 4 --sigma 0.1
    flowfield_launch sres    "${flowfield_cpus[1]}" --population 4 --sigma 0.1
    flowfield_launch furbo   "${flowfield_cpus[2]}"
    flowfield_launch scbo    "${flowfield_cpus[3]}"
    flowfield_launch qnei    "${flowfield_cpus[4]}"
fi
printf '\n%s jobs launched. Monitor logs:\n  tail -f "%s"/*.log\n' "$flowfield_core_count" "$flowfield_results"
