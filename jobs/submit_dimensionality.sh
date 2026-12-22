#!/bin/bash
#SBATCH --job-name=dimensionality
#SBATCH --account=machine_learningii
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/dimensionality_%j.out
#SBATCH --error=logs/dimensionality_%j.err

module reset
module load Spark/4.0.1-foss-2024a-Java-21

export SPARK_LOCAL_DIRS="${TMPDIR:-/tmp}/spark-$SLURM_JOB_ID"
mkdir -p "$SPARK_LOCAL_DIRS"

cd /home/sreyas/cs5644/term_project/final

spark-submit \
    --master "local[$SLURM_CPUS_PER_TASK]" \
    --driver-memory 48g \
    scripts/phase1_dimensionality.py
