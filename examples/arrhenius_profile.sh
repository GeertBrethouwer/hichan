#!/bin/bash
#
# Profile of HiCHAN on Arrhenius (GH200), after stag4dns's and FDCHAN's examples/arrhenius_profile.sh:
#   1. the HiCHAN timers of a short run without profiler, with the parts of the velocity solve (pressure /
#      influence-matrix step: matrices, solves per iteration, convergence check, final velocities, cfr);
#   2. Nsight Systems on rank 0: GPU kernel time per HiCHAN routine and per kernel, idle gaps of the GPU and what
#      the host does in them, which kernels the NCCL kernels (cuDecomp transposes) follow;
#   3. Nsight Compute on rank 0: DRAM traffic, bandwidth, registers, occupancy and warp stall reasons of the kernels.
# Only rank 0 is profiled; the other ranks run normally. The settings of input.nml are used (give the number of
# nodes of the production job with -N), with few steps and no output files.
#
# Build HiCHAN first, as for the production runs (make CONFIG=configs/arrhenius.mk), then submit from the run
# directory (input.nml, restart file; nothing in it is changed: everything goes to profile_<jobid>/):
#   sbatch -A <your-project> -N 2 $HOME/hichan/examples/arrhenius_profile.sh
# and send profile_<jobid>/profile_summary.txt. The full reports (.nsys-rep, .ncu-rep) can be opened in the
# Nsight GUIs.
#
# Settings (environment, e.g. sbatch --export=ALL,NSTEP_NSYS=30 ...):
#   HICHAN      the checkout (default $HOME/hichan); EXE the executable (default $HICHAN/build/hichan)
#   INPUT       input file in the run directory (default input.nml)
#   NSTEP_TR    time steps of the run without profiler (default 20; 0 = skip section 1)
#   NSTEP_NSYS  time steps of the Nsight Systems run (default 10; 0 = skip section 2)
#   NCU_STEPS   time steps of the Nsight Compute run (default 3; 0 = skip section 3)
#   TIMERS_ONLY 1 = only section 1 (sets NSTEP_NSYS = NCU_STEPS = 0), to compare settings quickly, e.g.
#                 export EXTRA="parallel:fft_2d=.true."; sbatch -A <project> -N 3 -t 00:15:00 --export=ALL,TIMERS_ONLY=1 ...
#   NCU_SKIP    matching kernel launches skipped before Nsight Compute measures (default 400; section 2 prints
#               the number of matching launches per time step, to choose it)
#   NCU_COUNT   kernel launches measured by Nsight Compute (default 150)
#   NCU_SET     Nsight Compute sections (default: speed of light, memory, occupancy, launch, warp states and
#               instructions; 'full' takes much longer: every kernel is replayed for each pass)
#   EXTRA       namelist items for all profile runs, separated by blanks: group:item=value, e.g.
#               EXTRA='physics:impl_maxit=5 parallel:fft_2d=.true.'
#   KERNELS     regular expression of the kernel names for Nsight Compute (default: the OpenACC kernels, cuFFT
#               and the cuDecomp packing; NCCL kernels cannot be measured, their replay needs the other ranks)
#
#SBATCH -J hcprof
##SBATCH -A naiss20XX-X-XX       # your project (or sbatch -A ...)
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH -t 01:30:00

module load GPU/buildenv-nvhpc/25.9-cu13.0

HICHAN=${HICHAN:-$HOME/hichan}
EXE=${EXE:-$HICHAN/build/hichan}
INPUT=${INPUT:-input.nml}
NSTEP_TR=${NSTEP_TR:-20}
NSTEP_NSYS=${NSTEP_NSYS:-10}
NCU_STEPS=${NCU_STEPS:-3}
NCU_SKIP=${NCU_SKIP:-400}
NCU_COUNT=${NCU_COUNT:-150}
NCU_SET=${NCU_SET:-}
if [ "${TIMERS_ONLY:-0}" = 1 ]; then NSTEP_NSYS=0; NCU_STEPS=0; fi
KERNELS=${KERNELS:-'_gpu|fft|process_kernel|kernel_wrapper|transpose|pack'}
T=$HICHAN/tools

# ---- environment as in examples/arrhenius_job.sh
export LD_LIBRARY_PATH=$HICHAN/dependencies/cuDecomp/build/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1 MPICH_GPU_SUPPORT_ENABLED=1 UCX_MEMTYPE_CACHE=n NCCL_DEBUG=WARN
NNODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}
if [ "$NNODES" -eq 1 ]; then
  export OMPI_MCA_btl=^ofi OMPI_MCA_mtl=^ofi
  NCCL_TASK_ENV="NCCL_NET_PLUGIN=none NCCL_NET=Socket"
else
  unset OMPI_MCA_btl OMPI_MCA_mtl
  NCCL_TASK_ENV=""
fi

RUN=$(cd ${RUN_DIR:-$SLURM_SUBMIT_DIR} && pwd) || { echo "run directory ${RUN_DIR:-} not found"; exit 1; }
[ -f $RUN/$INPUT ] || { echo "no $INPUT in $RUN"; exit 1; }
[ -x $EXE ] || { echo "$EXE not found: build HiCHAN first (make CONFIG=configs/arrhenius.mk)"; exit 1; }
OUT=$RUN/profile_${SLURM_JOB_ID:-$$}
mkdir -p $OUT/bin
SUM=$OUT/profile_summary.txt
exec > >(tee -a $OUT/job.log) 2>&1
cp $EXE $OUT/bin/; X=$OUT/bin/$(basename $EXE)
NR=${SLURM_NTASKS:-4}

# ---- profilers (from the NVIDIA HPC SDK module, or on the PATH)
find_tool() {
  local t=$1 p d
  p=$(command -v $t 2>/dev/null) && { echo $p; return; }
  for d in ${NVHPC_ROOT:-} ${NVHPC:-} $(dirname $(dirname $(command -v nvfortran 2>/dev/null) 2>/dev/null) 2>/dev/null)/..; do
    p=$(ls -d $d/profilers/Nsight_*/{bin,target-linux-sbsa-armv8,}/$t 2>/dev/null | head -1)
    [ -n "$p" ] && [ -x "$p" ] && { echo $p; return; }
  done
}
NSYS=$(find_tool nsys); NCU=$(find_tool ncu)
echo "nsys: ${NSYS:-NOT FOUND}"; echo "ncu:  ${NCU:-NOT FOUND}"

# ---- input of the profile runs (tools/nml_set.py): few steps, no restart/stats/sample/field files, timers on,
#      the restart file read from the run directory
get() { python3 $T/nml_set.py $RUN/$INPUT --get $1; }
RF=$(get init:restart_file); IT=$(get init:init_type)
[ "$IT" = restart ] || echo "NOTE: init_type = '$IT' (not restart): the profile is of the first steps from that initial condition"
case $RF in ''|/*) ;; *) RF=$RUN/$RF ;; esac
mknml() {   # mknml <dir> <nstep>
  mkdir -p $1/data
  python3 $T/nml_set.py $RUN/$INPUT $1/input.nml time:nstep=$2 "output:data_dir='data'" output:iout_restart=0 \
    output:iout_save_stats=0 output:iout_stats=0 output:iout_samples=0 output:tout_samples=0.0 output:iout_field=0 \
    output:timing=.true. output:timing_sync=.true. ${RF:+"init:restart_file='$RF'"} ${EXTRA:-}
}
NPTS=$(( $(get grid:nx) * $(get grid:ny) * $(get grid:nz) / NR )) 2>/dev/null

# profiler (command in PROF) on rank 0 only
cat > $OUT/rank0.sh << 'EOF'
#!/bin/bash
if [ "${SLURM_PROCID:-0}" = 0 ]; then exec $PROF "$@"; else exec "$@"; fi
EOF
chmod +x $OUT/rank0.sh
runhc() {   # run, and note the exit code and the end of run.log in the summary if it failed
  srun --mpi=pmix env $NCCL_TASK_ENV "$@" input.nml > run.log 2>&1; local rc=$?
  echo "  exit code $rc; $PWD/run.log"
  [ $rc -eq 0 ] || { echo; echo "!!!! $PWD: exit code $rc, end of run.log:"; tail -15 run.log; } >> $SUM
}

{
echo "HiCHAN profile, job ${SLURM_JOB_ID:-}, $(date), $NNODES node(s), $NR ranks, nodes ${SLURM_JOB_NODELIST:-$(hostname)}"
echo "hichan $(cd $HICHAN && git log -1 --format='%h %s' 2>/dev/null) ($(cd $HICHAN && git rev-parse --abbrev-ref HEAD 2>/dev/null))"
echo "executable $EXE; run directory $RUN${EXTRA:+; extra input: $EXTRA}"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem --format=csv,noheader | head -1
} > $SUM

# ---- 1. timers without profiler
if [ "$NSTEP_TR" -gt 0 ] 2>/dev/null; then
  echo "== run without profiler, $NSTEP_TR steps"
  mknml $OUT/timers $NSTEP_TR; cd $OUT/timers; runhc $X
  {
  echo; echo "==================== 1. HiCHAN timers ($NSTEP_TR steps, no profiler) ===================="
  sed -n '/HiCHAN run set-up/,/^ =====/p' run.log
  grep -E '^ (number of MPI|transposes:|process grid)' run.log
  grep -E '^ step ' run.log | tail -2
  cat data/timing_report.txt 2>/dev/null || tail -20 run.log
  } >> $SUM
fi

# ---- 2. Nsight Systems on rank 0
if [ -n "$NSYS" ] && [ "$NSTEP_NSYS" -gt 0 ] 2>/dev/null; then
  echo "== Nsight Systems, $NSTEP_NSYS steps"
  mknml $OUT/nsys $NSTEP_NSYS; cd $OUT/nsys
  export PROF="$NSYS profile -o $OUT/nsys/rank0 --force-overwrite true -t cuda,openacc,nvtx --sample=none --cpuctxsw=none"
  runhc $OUT/rank0.sh $X
  {
  echo; echo "==================== 2. GPU of rank 0 (Nsight Systems, $NSTEP_NSYS steps) ===================="
  grep -E '^ +time per step|min / median' data/timing_report.txt 2>/dev/null
  if [ -f rank0.nsys-rep ]; then
    : > stats.err
    $NSYS export --type sqlite -o rank0.sqlite rank0.nsys-rep > /dev/null 2>>stats.err
    if [ -f rank0.sqlite ]; then
      python3 $T/kernel_groups.py rank0.sqlite $NSTEP_NSYS 2>&1 || echo "(kernel table failed)"
    else
      $NSYS stats -q --force-export=true -r cuda_gpu_kern_sum -f csv rank0.nsys-rep > kern.csv 2>>stats.err
      python3 $T/kernel_groups.py kern.csv $NSTEP_NSYS 2>&1 || { echo "(kernel table failed)"; tail -5 stats.err; }
    fi
    K=$($NSYS stats -q --force-export=true -r cuda_gpu_mem_time_sum rank0.nsys-rep 2>>stats.err)
    echo; echo "$K" | head -20
    echo; echo "---- GPU timeline of rank 0: idle time, overlap of streams, what the NCCL kernels follow"
    echo "     (from the first kernel of mod_rk, the RK steps)"
    $NSYS stats -q --force-export=true -r cuda_gpu_trace -f csv rank0.nsys-rep > gputrace.csv 2>>stats.err
    python3 $T/nsys_gaps.py gputrace.csv 'mod_rk_' 2>&1 || python3 $T/nsys_gaps.py gputrace.csv '.' 2>&1 \
      || { echo "(timeline analysis failed)"; tail -5 stats.err; }
    # matching launches per step for Nsight Compute (NCU_SKIP): those after the first RK kernel / steps
    python3 - gputrace.csv "$KERNELS" $NSTEP_NSYS << 'EOF' 2>/dev/null
import csv, re, sys
rows = list(csv.reader(open(sys.argv[1], errors='replace')))
h = next(i for i, r in enumerate(rows) if 'Name' in [c.strip() for c in r])
ni = [c.strip() for c in rows[h]].index('Name')
names = [r[ni] for r in rows[h + 1:] if len(r) > ni]
k0 = next((i for i, n in enumerate(names) if n.startswith('mod_rk_')), 0)
rx = re.compile(sys.argv[2])
before = sum(1 for n in names[:k0] if rx.search(n) and 'nccl' not in n)
per = sum(1 for n in names[k0:] if rx.search(n) and 'nccl' not in n) / float(sys.argv[3])
print(f'\nkernel launches matching KERNELS: {before} before the first RK step (start-up), {per:.0f} per time step'
      f' (for NCU_SKIP / NCU_COUNT)')
EOF
    echo; echo "---- what rank 0 does on the host while its GPU is idle"
    python3 $T/nsys_idle.py rank0.sqlite 'mod_rk_' 20 2>&1 || python3 $T/nsys_idle.py rank0.sqlite '.' 20 2>&1 \
      || echo "(idle analysis failed)"
    echo; echo "---- CUDA API calls of rank 0 (host time, e.g. waiting in cudaStreamSynchronize)"
    K=$($NSYS stats -q --force-export=true -r cuda_api_sum rank0.nsys-rep 2>>stats.err)
    echo "$K" | head -22
  else
    echo "no report: see $OUT/nsys/run.log"; tail -20 run.log
  fi
  } >> $SUM
fi

# metrics of the Nsight Compute table (tools/ncu_summary.py)
M=gpu__time_duration.sum,dram__bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum
M=$M,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
M=$M,sm__throughput.avg.pct_of_peak_sustained_elapsed
M=$M,launch__registers_per_thread,launch__block_size,launch__grid_size
M=$M,sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct
M=$M,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct
M=$M,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct
M=$M,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum

# ---- 3. Nsight Compute on rank 0
if [ -n "$NCU" ] && [ "$NCU_STEPS" -gt 0 ] 2>/dev/null; then
  echo "== Nsight Compute, sections ${NCU_SET:-default}, launches $NCU_SKIP + 1 .. $NCU_SKIP + $NCU_COUNT matching '$KERNELS'"
  mknml $OUT/ncu $NCU_STEPS; cd $OUT/ncu
  if [ -n "$NCU_SET" ]; then NCU_SEC="--set $NCU_SET"
  else NCU_SEC=""; for x in SpeedOfLight MemoryWorkloadAnalysis Occupancy LaunchStats WarpStateStats InstructionStats; do NCU_SEC="$NCU_SEC --section $x"; done; fi
  echo; echo "(Nsight Compute started $(date +%H:%M); if this section stays empty the job ran out of time: lower NCU_COUNT)" >> $SUM
  export PROF="$NCU $NCU_SEC --metrics $M -k regex:$KERNELS -s $NCU_SKIP -c $NCU_COUNT --import-source no -f -o $OUT/ncu/rank0"
  runhc $OUT/rank0.sh $X
  {
  echo; echo "==================== 3. kernels of rank 0 (Nsight Compute, ${NPTS:-?} grid points per rank) ===================="
  if [ -f rank0.ncu-rep ]; then
    $NCU -i rank0.ncu-rep --page raw --csv --metrics $M > metrics.csv 2> metrics.err
    python3 $T/ncu_summary.py metrics.csv $NPTS 2>&1 || { echo "(summary failed)"; head -5 metrics.err; }
    $NCU -i rank0.ncu-rep --page raw --csv > raw_all.csv 2> raw_all.err
    echo; echo "---- warp stall reasons, instructions and loads per point (tools/ncu_stalls.py; first launch per kernel)"
    python3 $T/ncu_stalls.py raw_all.csv "${STALL_KERNELS:-.}" $NPTS 2>&1 | head -400 || { echo "(failed)"; head -3 raw_all.err; }
    $NCU -i rank0.ncu-rep --page details > $OUT/ncu_details.txt 2>&1
  else
    echo "no report: see $OUT/ncu/run.log"
    grep -iE 'ERR_NVGPUCTRPERM|permission|==ERROR==|==WARNING==' run.log | sort -u | head -10
  fi
  echo "Nsight Compute messages:"; grep -E '^==(PROF|ERROR|WARNING)==' run.log | grep -v 'Profiling "' | sort | uniq -c | head -10
  echo "kernels profiled: $(grep -c '==PROF== Profiling' run.log)"
  } >> $SUM
fi

echo "done: send $SUM"
