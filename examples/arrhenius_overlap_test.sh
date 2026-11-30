#!/bin/bash
#
# Test and timing of the overlapped transposes (tr_overlap) and of single-precision transposes (transpose_prec) on
# Arrhenius, with a production case: six short runs from its restart file,
#   A: as in the input
#   S: tr_overlap with tr_overlap_serial (the same code, every transpose waited for at once: no overlap) and
#      tr_debug = 2 (a trace of the pipeline calls of the first steps, waiting for the GPU after each)
#   B: tr_overlap (the overlapped transposes with their own cuDecomp handle), with the trace (tr_debug = 1)
#   H: tr_overlap with tr_overlap_handle = .false. (one cuDecomp handle for everything; this hung in job 5871841)
#   C: transpose_prec = 'single'        D: tr_overlap and transpose_prec = 'single'
#   L: as B, with NCCL_LAUNCH_ORDER_IMPLICIT=1 (NCCL runs its operations on the GPU in the order the host issued
#      them, also across streams and communicators)
#   F: fft_2d = .true. (no grid-A transposes: one 2D FFT in x and z)   G: fft_2d with tr_overlap (as B)
#   R: as B, with NCCL_RUNTIME_CONNECT=0 (NCCL connects all ranks at start-up, not at the first transfer)
#   N: as B, with the cuDecomp backend NCCL (cudecomp_t_backend = 4)
#   M: as B, with the cuDecomp backend NCCL pipelined (cudecomp_t_backend = 5)
# Job 5899456: S = A; B, H and D hung in the first compute_dt (after the three velocity transforms). Job 5929111:
# B, L and G hung in the cuDecomp call of the second transpose (bwd_start id 2, host blocked there). The overlap
# runs use tr_debug = 3: every rank prints its pipeline calls, so the summary shows where each rank stopped, and
# compute_dt has a watchdog: after 30 s every rank prints which GPU queues still have work.
# Checks: S, B, H, L, R, N and M must give a log.dat identical to A (the backend only moves data), D identical to C and G identical to F (the overlap changes only when the
# work is done, not what is computed; a difference is a bug, e.g. a race between the queues). C differs from A by
# the single-precision rounding of the transposed data (expect ~1e-7 relative). The summary gives the time per step.
# Every run has its own time limit (TLIM minutes): a run that hangs is stopped and the next one starts; the summary
# then shows the last pipeline call of its trace (where it hung).
#
# Everything runs in the run directory RUN, with its input file and restart file, and writes there:
#   RUN/input_test_<jobid>_<X>.nml   the input of run X (= RUN's input file with the test settings at the end of
#                                    their groups; HiCHAN reads it from the command line)
#   RUN/test_<jobid>_<X>/            its data_dir: out.txt, log.dat, stats.dat, timing_report.txt and, at the end,
#                                    its field as a restart file (restart.bin, .hdr, .stats)
# RUN's own input file and data directory are only read.
#
# Usage (from any directory):
#   sbatch -A <your-account> --export=ALL,RUN=/scratch/geert/hichan_run $HOME/hichan/examples/arrhenius_overlap_test.sh
# Settings: RUN; INPUT (default input.nml in RUN); RESTART (default data/restart, relative to RUN); NSTEP (default
# 100 steps per run); TLIM (default 15 minutes per run); RUNS (default "A B R N M", any of A S B H C D L F G R N M).
# Use the node count of the production run (here 3 nodes, 12 GPUs; adjust -N).
#
#SBATCH -J overlap_test
#SBATCH -N 3
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH -t 02:00:00
#SBATCH -p gpu

module load GPU/buildenv-nvhpc/25.9-cu13.0
HICHAN=${HICHAN:-$HOME/hichan}
RUN=${RUN:-/scratch/geert/hichan_run}
INPUT=${INPUT:-input.nml}
RESTART=${RESTART:-data/restart}
NSTEP=${NSTEP:-100}
TLIM=${TLIM:-12}
RUNS=${RUNS:-A B R N M}
export LD_LIBRARY_PATH=$HICHAN/dependencies/cuDecomp/build/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN
NNODES=${SLURM_JOB_NUM_NODES:-1}
if [ "$NNODES" -eq 1 ]; then  # as examples/arrhenius_job.sh
  export OMPI_MCA_btl=^ofi OMPI_MCA_mtl=^ofi
  NCCL_TASK_ENV="NCCL_NET_PLUGIN=none NCCL_NET=Socket"
else
  unset OMPI_MCA_btl OMPI_MCA_mtl
  NCCL_TASK_ENV=""
fi
[ -x $HICHAN/build/hichan ] || { echo "$HICHAN/build/hichan not found"; exit 1; }
cd $RUN || exit 1
[ -f $INPUT ] && [ -f $RESTART.hdr ] && [ -f $RESTART.bin ] || { echo "need $RUN/$INPUT and $RUN/$RESTART.{bin,hdr}"; exit 1; }
J=${SLURM_JOB_ID:-local}
echo "HiCHAN $(cd $HICHAN && git log -1 --format='%h %s' 2>/dev/null); runs in $RUN"

# input of a test run: RUN's input with these items at the end of their groups (where they override earlier
# values; groups that are missing are appended)
setnml() {  # setnml <in> <out> "group:item = value" ...
  local in=$1 out=$2; shift 2
  awk -v sets="$(printf '%s\n' "$@")" '
    BEGIN { n = split(sets, a, "\n"); for (i = 1; i <= n; i++) if (a[i] != "") { g = substr(a[i], 1, index(a[i], ":") - 1);
            add[tolower(g)] = add[tolower(g)] "  " substr(a[i], index(a[i], ":") + 1) "\n" } }
    /^[ \t]*&[A-Za-z]+/ { grp = tolower($1); sub(/^&/, "", grp); sub(/[ \t].*/, "", grp) }
    /^[ \t]*\/[ \t]*$/ { if (grp in add) { printf "%s", add[grp]; done[grp] = 1 } grp = "" }
    { print }
    END { for (g in add) if (!(g in done)) printf "&%s\n%s/\n", g, add[g] }' $in > $out
}
declare -A PAR=( [A]=""
  [S]="parallel:tr_overlap = .true.|parallel:tr_overlap_serial = .true.|parallel:tr_debug = 2"
  [B]="parallel:tr_overlap = .true.|parallel:tr_debug = 3"
  [H]="parallel:tr_overlap = .true.|parallel:tr_overlap_handle = .false.|parallel:tr_debug = 1"
  [C]="parallel:transpose_prec = 'single'"
  [D]="parallel:tr_overlap = .true.|parallel:transpose_prec = 'single'"
  [L]="parallel:tr_overlap = .true.|parallel:tr_debug = 3"
  [F]="parallel:fft_2d = .true."
  [G]="parallel:fft_2d = .true.|parallel:tr_overlap = .true.|parallel:tr_debug = 3"
  [R]="parallel:tr_overlap = .true.|parallel:tr_debug = 3"
  [N]="parallel:tr_overlap = .true.|parallel:tr_debug = 3|parallel:cudecomp_t_backend = 4"
  [M]="parallel:tr_overlap = .true.|parallel:tr_debug = 3|parallel:cudecomp_t_backend = 5" )
declare -A ENVR=( [L]="NCCL_LAUNCH_ORDER_IMPLICIT=1" [R]="NCCL_RUNTIME_CONNECT=0" )
declare -A RC
for r in $RUNS; do
  d=test_${J}_$r; mkdir -p $d
  IFS='|' read -ra extra <<< "${PAR[$r]}"
  setnml $INPUT input_test_${J}_$r.nml "time:nstep = $NSTEP" "init:init_type = 'restart'" "init:restart_file = '$RESTART'" \
         "output:data_dir = '$d'" "output:iout_restart = $NSTEP" "output:iout_log = 50" "output:timing = .true." \
         "output:stats_restart = .false." "output:iout_field = 0" "output:tout_samples = 0." "output:iout_samples = 0" \
         "${extra[@]}"
  echo "== run $r: ${PAR[$r]:-(as in the input)}${ENVR[$r]:+ with ${ENVR[$r]}}: $RUN/input_test_${J}_$r.nml -> $RUN/$d"
  t0=$(date +%s)
  srun --mpi=pmix --time=$TLIM env $NCCL_TASK_ENV ${ENVR[$r]} $HICHAN/build/hichan input_test_${J}_$r.nml > $d/out.txt 2>&1
  RC[$r]=$?
  echo "   exit code ${RC[$r]} after $(( $(date +%s) - t0 )) s"
done

echo
echo "== summary ($NSTEP steps from t = $(awk 'NR==4{print $1}' $RESTART.hdr))"
for r in $RUNS; do
  d=test_${J}_$r
  tps=$(grep -h "wall-clock time per time step" $d/out.txt | awk '{print $(NF-1)}')
  med=$(grep -h "min / median / mean / max" $d/out.txt | awk '{print $(NF-2)}')
  printf "  %s  %-55s time per step %s s (median %s s)\n" $r "${PAR[$r]:-(as in the input)}" "${tps:-?}" "${med:-?}"
  grep -h "transposes overlapped\|TEST: \|NOTE: tr_overlap\|error\|Error" $d/out.txt | head -3 | sed 's/^/      /'
  grep -h "cuDecomp transpose backend" $d/out.txt | sed 's/^ */      /'
  if [ "${RC[$r]}" != 0 ]; then
    echo "      FAILED or STOPPED (exit code ${RC[$r]}; time limit $TLIM min); last lines of $RUN/$d/out.txt:"
    grep -v "^srun\|slurmstepd" $d/out.txt | tail -4 | sed 's/^/        /'
    if grep -q "tr_debug" $d/out.txt; then  # the last pipeline call of every rank
      echo "      last pipeline call of each rank (rank, time, call, id, queue, called/done):"
      grep "tr_debug rank" $d/out.txt | awk '{last[$3] = $0} END {for (r in last) print last[r]}' | sort -k3n | sed 's/^ *tr_debug/        /'
    fi
    grep -h "watchdog" $d/out.txt | sort -k5n | sed 's/^/      /'
  fi
done
same() { [ -f test_${J}_$1/log.dat ] && [ -f test_${J}_$2/log.dat ] && \
         cmp -s <(grep -v '^#' test_${J}_$1/log.dat) <(grep -v '^#' test_${J}_$2/log.dat); }
check() {  # check <run> <reference>
  [[ " $RUNS " == *" $1 "* && " $RUNS " == *" $2 "* ]] || return
  if [ "${RC[$1]}" != 0 ] || [ "${RC[$2]}" != 0 ]; then echo "  $1 vs $2: not compared (a run did not finish)"
  elif same $1 $2; then echo "  $1 = $2: log.dat identical (overlap correct)"
  else echo "  $1 and $2: log.dat DIFFERENT -- please send me $RUN/test_${J}_$1/log.dat and _$2/log.dat"; fi
}
check S A; check B A; check H A; check L A; check R A; check N A; check M A; check D C; check G F
if [[ " $RUNS " == *" A "* && " $RUNS " == *" C "* ]]; then
  echo "  A vs C (single-precision transposes), last log lines:"
  tail -1 test_${J}_A/log.dat | cut -c1-110 | sed 's/^/     A /'
  tail -1 test_${J}_C/log.dat | cut -c1-110 | sed 's/^/     C /'
fi
echo "  final fields: $RUN/test_${J}_<X>/restart.{bin,hdr} (X = ${RUNS// /, })"
