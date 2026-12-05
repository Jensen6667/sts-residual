#!/bin/bash
#SBATCH --account=CHANGE_ME          # your allocation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --job-name=sts_var
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Revision batch 3 (2026-11-11): run a list of chain variants, PAR at a time on one GPU.
# usage: STS_DIR=<directory of the scripts> STS_CONTAINER_DIR=<containers> sbatch submit_variants.slurm <LISTFILE> [PAR] [RUNNER]
# <STS_DIR>/pylibs holds the packages the container lacks (pip install --target pylibs epiweeks pyarrow).
# LISTFILE: one variant per line = the arguments of _variant_chain.sh:  NAME SEED MODE [KEY=VAL ...]
# Every variant writes only to correction/v_<NAME>_<MODE>_s<SEED>/ (STS_CORR_DIR), so concurrent runs do not collide.
LIST=$1
PAR=${2:-4}
RUNNER=${3:-_variant_chain.sh}   # _ili_chain.sh for the ILI dataset
MAIN=${STS_DIR:?set STS_DIR to the directory that holds the scripts}
cd $MAIN
module load apptainer/1.5.0
# take the first container that imports everything and sees the GPU (the variant runs of the paper used pytorch 2.9.0)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "LIST=$LIST PAR=$PAR host=$(hostname) $(date)"; nvidia-smi -L
SIF=
for v in 2.9.0 2.11.0 2.13.0; do
  c=${STS_CONTAINER_DIR:?set STS_CONTAINER_DIR to the directory that holds the pytorch-<version>.sif containers}/pytorch-$v.sif
  if apptainer exec --nv --env PYTHONPATH=$MAIN/pylibs $c python -c "import torch, pandas, pyarrow, epiweeks; assert torch.cuda.is_available(); print('container', '$v', 'torch', torch.__version__, 'pandas', pandas.__version__)"; then SIF=$c; break; fi
done
if [ -z "$SIF" ]; then echo 'no usable pytorch container'; exit 3; fi
echo "SIF=$SIF"
grep -v '^#' "$LIST" | grep -v '^[[:space:]]*$' | xargs -P $PAR -L 1 apptainer exec --nv --env PYTHONPATH=$MAIN/pylibs $SIF bash $RUNNER
echo "=== LIST FINISHED $LIST $(date) ==="
n=0; ok=0
while read -r name seed mode rest; do
  case "$name" in ''|\#*) continue;; esac
  n=$((n+1)); d=correction/v_${name}_${mode}_s${seed}
  if [ -f $d/DONE ]; then ok=$((ok+1)); else echo "NOT DONE: $d $(cat $d/FAILED 2>/dev/null)"; fi
done < "$LIST"
echo "=== $ok / $n variants done ==="
