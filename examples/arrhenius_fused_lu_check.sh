#!/bin/bash
#
# Check of the fused FFTs/transposes and of helm_lu_stored on one Arrhenius GPU node (PERF.md):
# builds a reference HiCHAN (REF, default: the commit before these changes) next to the checked-out one,
# runs both on the same short cases and compares the restart files and the time per step.
#
#   cd $HOME/hichan                        # the checkout with the changes; cuDecomp built (tools/build_cudecomp.sh)
#   mkdir -p $HOME/hichan_check && cd $HOME/hichan_check
#   sbatch -A <project> $HOME/hichan/examples/arrhenius_fused_lu_check.sh
#
# Output: build logs, one directory per case and run, and a summary table at the end of the Slurm output:
#   result  'bitwise'   the restart files of the reference and the new build are identical
#           'max rel diff = ...'   they differ (max |new - ref| / max |ref| over the file): round-off level
#                       (1e-16 .. 1e-13) is expected only if the GPU compiler contracted the new loops
#                       differently; anything larger is an error
#   s/step  median time per step of the reference and of the new build (one slow step, such as the final
#           restart write through a busy file system, does not count); for the helm_lu_stored cases also the
#           time of the velocity solve (line 'velocity solve' of the timing report)
#
#SBATCH -J hichan_check
#SBATCH -A naiss2025-3-39-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH -t 01:00:00

module load GPU/buildenv-nvhpc/25.9-cu13.0

HICHAN=${HICHAN:-$HOME/hichan}                  # checkout with the changes
REF=${REF:-f5662a0}                            # reference commit
REFDIR=${REFDIR:-$HICHAN/../hichan_ref}         # where the reference is checked out and built
NX=${NX:-256}; NY=${NY:-129}; NZ=${NZ:-256}; NSTEP=${NSTEP:-40}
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
#   run_case NAME NTASKS "PDIMS" LIB PREC NS THETA HELM
#   HELM: '' (not set: the reference does not know helm_lu_stored), .false. or .true. (new build only)
SUMMARY=$RUNDIR/summary.txt
printf "%-22s %-5s %-38s %10s %10s %s\n" case GPUs result "ref median" "new median" "velocity solve ref/new (s)" > $SUMMARY
write_input() {  # dir pdims lib prec ns theta helm
  local helm=""
  [ -n "$7" ] && helm=", helm_lu_stored = $7"
  cat > $1/input.nml <<NML
&grid nx = $NX, nz = $NZ, ny = $NY, lx = 6.283185307179586, lz = 3.141592653589793,
  grid_type = 'tanh', grid_alpha = 3.0, fd_order = 6 /
&physics re = 2000., forcing = 'cfr', ubulk = 0.6666666666666667, ns_method = '$5', visc_theta = $6,
  impl_tol = 1.e-12 $helm /
&time nstep = $NSTEP, fixed_dt = .true., dt = 0.001 /
&init init_type = 'noise', init_amp = 0.3 /
&output data_dir = 'data', iout_log = 10, iout_stats = 0, iout_save_stats = 0, iout_restart = $NSTEP, timing = .true. /
&scalars nscal = 0 /
&parallel pdims = $2, transpose_lib = '$3', transpose_prec = '$4', cudecomp_enable_nccl = .true. /
NML
}
run_one() {  # dir exe ntasks
  mkdir -p $1/data
  (cd $1 && srun --mpi=pmix -n $3 env $NCCL_TASK_ENV $2 > out.txt 2>&1) || echo "  run in $1 FAILED (see $1/out.txt)"
}
compare() {  # file_ref file_new
  if [ ! -s $1 ] || [ ! -s $2 ]; then echo "no restart file"; return; fi
  if cmp -s $1 $2; then echo "bitwise"; return; fi
  # max |new - ref| / max |ref| over the file read as 8-byte reals (od + awk: no python/numpy needed)
  paste -d' ' <(od -An -v -tf8 -w8 $1) <(od -An -v -tf8 -w8 $2) | \
    awk '{d = $1 - $2; if (d < 0) d = -d; if (d > m) m = d; a = ($1 < 0) ? -$1 : $1; if (a > M) M = a}
         END {if (M > 0) printf "max rel diff = %.2e\n", m / M; else print "differ"}'
}
# median time per step of the slowest rank (timing report): not affected by one slow step, e.g. the restart write
tstep() { grep "min / median / mean / max" $1/out.txt 2>/dev/null | head -1 | awk '{print $(NF-2)}'; }
tvel()  { grep "velocity solve" $1/out.txt 2>/dev/null | head -1 | awk '{print $9}'; }   # mean over the ranks
run_case() {
  local name=$1 np=$2 pd=$3 lib=$4 prec=$5 ns=$6 th=$7 helm=$8
  local d=$RUNDIR/cases/$name
  rm -rf $d; mkdir -p $d/ref $d/new
  write_input $d/ref "$pd" $lib $prec $ns $th ""
  write_input $d/new "$pd" $lib $prec $ns $th "$helm"
  run_one $d/ref $REFDIR/build/hichan $np
  run_one $d/new $HICHAN/build/hichan $np
  printf "%-22s %-5s %-38s %10s %10s %s\n" $name $np "$(compare $d/ref/data/restart.bin $d/new/data/restart.bin)" \
    "$(tstep $d/ref)" "$(tstep $d/new)" "$(tvel $d/ref) / $(tvel $d/new)" | tee -a $SUMMARY
}

# ---- cases -------------------------------------------------------------------
# fused FFTs/transposes: cuDecomp single precision and MPI transposes use the new path, cuDecomp double the old one
run_case cud_dp_1gpu   1 "1, 1" cudecomp double im 0.0 ""
run_case cud_dp_4gpu   4 "1, 4" cudecomp double im 0.0 ""
run_case cud_sp_1gpu   1 "1, 1" cudecomp single im 0.0 ""
run_case cud_sp_4gpu   4 "1, 4" cudecomp single im 0.0 ""
run_case cud_sp_2x2    4 "2, 2" cudecomp single im 0.0 ""
run_case mpi_dp_4gpu   4 "1, 4" mpi      double im 0.0 ""
run_case mpi_dp_2x2    4 "2, 2" mpi      double im 0.0 ""
# helm_lu_stored: reference against the new build with .false. (same code path) and .true. (stored factors)
run_case vv_lu_false   1 "1, 1" cudecomp double vv 0.0 .false.
run_case vv_lu_true    1 "1, 1" cudecomp double vv 0.0 .true.
run_case impl_lu_false 1 "1, 1" cudecomp double im 0.5 .false.
run_case impl_lu_true  1 "1, 1" cudecomp double im 0.5 .true.

echo
echo "memory of the FFT buffers and GPU memory after the initialisation (ref / new), 1 GPU, cuDecomp single:"
grep -h "FFT buffers\|GPU memory after" $RUNDIR/cases/cud_sp_1gpu/ref/out.txt $RUNDIR/cases/cud_sp_1gpu/new/out.txt
echo
echo "================================ summary ($NX x $NY x $NZ, $NSTEP steps) ================================"
cat $SUMMARY
