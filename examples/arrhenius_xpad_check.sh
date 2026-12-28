#!/bin/bash
#
# Check of the padded x-transposes (cudecomp_xpad, PERF.md) on one Arrhenius GPU node: builds a reference
# HiCHAN (REF, default: main before this change) next to the checked-out one, runs both on the same short
# cases with cuDecomp in double precision and compares the restart files and the time per step.
#
#   cd $HOME/hichan && git fetch origin veta-ideas && git checkout veta-ideas
#   mkdir -p $HOME/hichan_check && cd $HOME/hichan_check
#   sbatch -A <project> $HOME/hichan/examples/arrhenius_xpad_check.sh
#
# Output: build logs, one directory per case and run, and a summary table at the end of the Slurm output:
#   result  'bitwise'   the restart files of the reference and the new build are identical (expected with
#                       cudecomp_xpad = .false.)
#           'max rel diff = ...'   max |new - ref| / max |ref| over the file. With cudecomp_xpad = .true. the
#                       scaling 1/(mx mz) is applied after the z-FFT instead of before it: round-off level
#                       (1e-16 .. 1e-14) is expected; anything larger is an error
#   median  median time per step (s) of the reference and of the new build (one slow step, such as the final
#           restart write through a busy file system, does not count)
#   FFT     time of the FFTs incl. transposes per step (ms, all calls; line 'FFTs incl. transposes')
#
#SBATCH -J hichan_xpad
#SBATCH -A naiss2025-3-39-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH -t 01:00:00

module load GPU/buildenv-nvhpc/25.9-cu13.0

HICHAN=${HICHAN:-$HOME/hichan}                  # checkout with the change
REF=${REF:-f5662a0}                            # reference commit
REFDIR=${REFDIR:-$HICHAN/../hichan_ref}         # where the reference is checked out and built
NX=${NX:-256}; NY=${NY:-129}; NZ=${NZ:-256}; NSTEP=${NSTEP:-100}
CUD=$HICHAN/dependencies/cuDecomp/build
export LD_LIBRARY_PATH=$CUD/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1
export UCX_MEMTYPE_CACHE=n
export NCCL_DEBUG=WARN
# one node: as examples/arrhenius_job.sh (Open MPI OFI components and the NCCL network plugin off)
export OMPI_MCA_btl=^ofi
export OMPI_MCA_mtl=^ofi
NCCL_TASK_ENV="NCCL_NET_PLUGIN=none NCCL_NET=Socket"
RUNDIR=${SLURM_SUBMIT_DIR:-$PWD}
cd $RUNDIR

# the padding arguments of the cuDecomp transposes
if ! grep -q "input_padding" $HICHAN/dependencies/cuDecomp/include/cudecomp.h 2>/dev/null; then
  echo "cuDecomp in $HICHAN/dependencies/cuDecomp has no padding arguments: update it (tools/build_cudecomp.sh)"; exit 1
fi

# ---- builds ------------------------------------------------------------------
echo "new build: $HICHAN ($(git -C $HICHAN rev-parse --short HEAD), branch $(git -C $HICHAN rev-parse --abbrev-ref HEAD))"
if ! (cd $HICHAN && make -j 16 CONFIG=configs/arrhenius.mk) > build_new.log 2>&1; then
  echo "building the new HiCHAN FAILED (build_new.log):"; tail -30 build_new.log; exit 1
fi
if [ ! -d $REFDIR ]; then git -C $HICHAN worktree add -f $REFDIR $REF > /dev/null 2>&1 || { echo "cannot check out $REF in $REFDIR"; exit 1; }; fi
git -C $REFDIR checkout -q $REF
echo "reference build: $REFDIR ($(git -C $REFDIR rev-parse --short HEAD))"
if ! (cd $REFDIR && make -j 16 CONFIG=configs/arrhenius.mk CUDECOMP_DIR=$CUD) > build_ref.log 2>&1; then
  echo "building the reference HiCHAN FAILED (build_ref.log):"; tail -30 build_ref.log; exit 1
fi

# ---- one case ----------------------------------------------------------------
#   run_case NAME NTASKS "PDIMS" NS THETA XPAD      (XPAD: .true. or .false., new build only)
SUMMARY=$RUNDIR/summary.txt
printf "%-16s %-5s %-24s %10s %10s %s\n" case GPUs result "ref median" "new median" "FFT ms/step ref/new" > $SUMMARY
write_input() {  # dir pdims ns theta xpad
  local xp=""
  [ -n "$5" ] && xp=", cudecomp_xpad = $5"
  cat > $1/input.nml <<NML
&grid nx = $NX, nz = $NZ, ny = $NY, lx = 6.283185307179586, lz = 3.141592653589793,
  grid_type = 'tanh', grid_alpha = 3.0, fd_order = 6 /
&physics re = 2000., forcing = 'cfr', ubulk = 0.6666666666666667, ns_method = '$3', visc_theta = $4,
  impl_tol = 1.e-12 /
&time nstep = $NSTEP, fixed_dt = .true., dt = 0.001 /
&init init_type = 'noise', init_amp = 0.3 /
&output data_dir = 'data', iout_log = 10, iout_stats = 0, iout_save_stats = 0, iout_restart = $NSTEP, timing = .true. /
&scalars nscal = 0 /
&parallel pdims = $2, transpose_lib = 'cudecomp', transpose_prec = 'double', cudecomp_enable_nccl = .true. $xp /
NML
}
run_one() {  # dir exe ntasks
  mkdir -p $1/data
  (cd $1 && srun --mpi=pmix -n $3 env $NCCL_TASK_ENV $2 > out.txt 2>&1) || echo "  run in $1 FAILED (see $1/out.txt)"
}
cmp_restart() {  # file_ref file_new
  if [ ! -s $1 ] || [ ! -s $2 ]; then echo "no restart file"; return; fi
  if cmp -s $1 $2; then echo "bitwise"; return; fi
  # max |new - ref| / max |ref| over the file read as 8-byte reals (od + awk: no python/numpy needed)
  paste -d' ' <(od -An -v -tf8 -w8 $1) <(od -An -v -tf8 -w8 $2) | \
    awk '{d = $1 - $2; if (d < 0) d = -d; if (d > m) m = d; a = ($1 < 0) ? -$1 : $1; if (a > M) M = a}
         END {if (M > 0) printf "max rel diff = %.2e\n", m / M; else print "differ"}'
}
# median time per step of the slowest rank (timing report): not affected by one slow step, e.g. the restart write
tstep() { grep "min / median / mean / max" $1/out.txt 2>/dev/null | head -1 | awk '{print $(NF-2)}'; }
tfft()  { grep "FFTs incl. transposes" $1/out.txt 2>/dev/null | head -1 | awk '{print $NF}'; }
run_case() {
  local name=$1 np=$2 pd=$3 ns=$4 th=$5 xp=$6
  local d=$RUNDIR/cases/$name
  rm -rf $d; mkdir -p $d/ref $d/new
  write_input $d/ref "$pd" $ns $th ""
  write_input $d/new "$pd" $ns $th $xp
  run_one $d/ref $REFDIR/build/hichan $np
  run_one $d/new $HICHAN/build/hichan $np
  printf "%-16s %-5s %-24s %10s %10s %s\n" $name $np "$(cmp_restart $d/ref/data/restart.bin $d/new/data/restart.bin)" \
    "$(tstep $d/ref)" "$(tstep $d/new)" "$(tfft $d/ref) / $(tfft $d/new)" | tee -a $SUMMARY
}

# ---- cases -------------------------------------------------------------------
run_case dp_1gpu     1 "1, 1" im 0.0 .true.
run_case dp_1x4      4 "1, 4" im 0.0 .true.
run_case dp_2x2      4 "2, 2" im 0.0 .true.
run_case dp_4x1      4 "4, 1" im 0.0 .true.
run_case dp_3x1      3 "3, 1" im 0.0 .true.      # nx/2 not divisible by 3: uneven x-split
run_case dp_2x2_off  4 "2, 2" im 0.0 .false.     # old path in the new build: must be bitwise
run_case vv_2x2      4 "2, 2" vv 0.0 .true.
run_case impl_1gpu   1 "1, 1" im 0.5 .true.

echo
echo "padded path used (new build, dp_2x2):"
grep -h "cudecomp_xpad" $RUNDIR/cases/dp_2x2/new/out.txt
echo "memory of the FFT buffers and GPU memory after the initialisation (ref / new), 2x2:"
grep -h "FFT buffers\|GPU memory after" $RUNDIR/cases/dp_2x2/ref/out.txt $RUNDIR/cases/dp_2x2/new/out.txt
echo
echo "================================ summary ($NX x $NY x $NZ, $NSTEP steps) ================================"
cat $SUMMARY
