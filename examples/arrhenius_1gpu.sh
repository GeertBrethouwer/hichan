#!/bin/bash
#
# HiCHAN on ONE GPU of NSC Arrhenius (one NVIDIA GH200, one MPI rank), in a run directory with its input file.
#
# Usage (from any directory):
#   sbatch -A <your-account> --export=ALL,RUN=/scratch/geert/chan_small $HOME/hichan/examples/arrhenius_1gpu.sh
#   sbatch -A <your-account> --export=ALL,RUN=/scratch/geert/chan_small,INPUT=case2.nml $HOME/hichan/examples/arrhenius_1gpu.sh
# Settings (environment, with --export):
#   RUN     run directory with the input file (and data/restart for a restart); default: the submit directory
#   INPUT   input file in RUN (default input.nml); HiCHAN reads it from its command line
#   HICHAN  where HiCHAN was built (default $HOME/hichan; the executable is $HICHAN/build/hichan)
# Output: the job output (slurm-<jobid>.out) and data_dir of the input (log.dat, stats.dat, restart files).
#
# Check before submitting:
#   - &parallel: pdims = 0, 0 or 1, 1 (one rank). The pdims of a multi-GPU run (e.g. 1, 12) stop HiCHAN, so this
#     script checks it. transpose_prec has no effect on one GPU (the transposes are local copies).
#   - memory: one GH200 has about 96 GB; HiCHAN needs about 330 bytes per grid point (nx*ny*nz, more with
#     scalars), i.e. at most roughly 2.5e8 points (e.g. 1024 x 257 x 768 = 2.0e8). The memory report at the start
#     of the run gives the exact value.
#   - wall_time_max in &time (seconds) below the time limit (-t), with a few minutes for the final restart file.
#
#SBATCH -J hichan_1gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks=1                 # one MPI rank
#SBATCH --gpus-per-node=1          # one GH200
#SBATCH --cpus-per-task=72         # its Grace CPU (72 cores)
#SBATCH -t 24:00:00

module load GPU/buildenv-nvhpc/25.9-cu13.0          # the module HiCHAN was built with

HICHAN=${HICHAN:-$HOME/hichan}
RUN=${RUN:-${SLURM_SUBMIT_DIR:-$PWD}}
INPUT=${INPUT:-input.nml}
EXE=$HICHAN/build/hichan
export LD_LIBRARY_PATH=$HICHAN/dependencies/cuDecomp/build/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN
# one node: Open MPI's libfabric (OFI) components crash in MPI_Init on Arrhenius, so MPI uses shared memory;
# NCCL needs no network, and the site's OFI plugin fails on one node. The site sets NCCL_NET_PLUGIN and NCCL_NET
# again in every task after srun has copied this environment, so they are given on the srun command line.
export OMPI_MCA_btl=^ofi OMPI_MCA_mtl=^ofi
NCCL_TASK_ENV="NCCL_NET_PLUGIN=none NCCL_NET=Socket"

# ---- checks
[ -x $EXE ] || { echo "$EXE not found: build HiCHAN first (README)"; exit 1; }
cd $RUN || { echo "run directory $RUN not found"; exit 1; }
[ -f $INPUT ] || { echo "no input file $RUN/$INPUT"; exit 1; }
# pdims must allow one rank: 0, 0 (automatic) or 1, 1 (comments after ! are ignored)
pd=$(sed 's/!.*//' $INPUT | tr -d ' \t' | grep -io 'pdims=[0-9]*,[0-9]*' | tail -1 | cut -d= -f2)
if [ -n "$pd" ]; then
  p1=${pd%,*}; p2=${pd#*,}
  if [ $((p1 * p2)) -ne 0 ] && [ $((p1 * p2)) -ne 1 ]; then
    echo "pdims = $p1, $p2 in $INPUT needs $((p1 * p2)) ranks: set pdims = 0, 0 (or 1, 1) in &parallel for one GPU"
    exit 1
  fi
fi
echo "HiCHAN $(cd $HICHAN && git log -1 --format='%h %s' 2>/dev/null)"
echo "executable $EXE ($(date -r $EXE '+%F %T'))"
echo "run in $RUN with $INPUT on $(hostname), 1 rank, GPU(s): ${CUDA_VISIBLE_DEVICES:-?}"

# ---- run
srun --mpi=pmix env $NCCL_TASK_ENV $EXE $INPUT
echo "exit code $?"
