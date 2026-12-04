#!/usr/bin/env bash
# Slurm job for scripts/slurm/search_interleaved.sh (all logic lives there). Submit from the CUSI root:
#   sbatch --output="$results_dir/logs/search_interleaved_%j.out" slurm/search_interleaved.sh \
#       --env <web|android> --seed <seed> --phase <typing|random>
# Arguments after the script name are passed through to scripts/slurm/search_interleaved.sh.
# --phase typing serves its --model with vLLM on every GPU of the job (Gemma-4-31B needs 2: --gres=gpu:rtxa6000:2);
# --phase random needs none (--gres=none).
#SBATCH --job-name=cusi-search-interleaved
#SBATCH --partition=medium-lg
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:00:00
# (Every launch resumes the phase, so resubmit the same command to continue; a finished phase is a no-op.)
[[ -f scripts/slurm/search_interleaved.sh ]] || { echo "Submit from the CUSI root"; exit 1; }
bash scripts/slurm/search_interleaved.sh "$@"
