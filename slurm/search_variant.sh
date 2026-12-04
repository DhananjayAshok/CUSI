#!/usr/bin/env bash
# Slurm job for scripts/slurm/search_variant.sh (all logic lives there). Submit from the CUSI root:
#   sbatch --output="$results_dir/logs/search_variant_%j.out" slurm/search_variant.sh \
#       --env <web|android> --run <run> --structure <tree|episodes> --expander <random|vlm_w_typing> \
#       --steps <steps> --node_threshold <node_threshold> --max_expansions <max_expansions> \
#       --image_embedder <image_embedder> --text_embedder <text_embedder> --novelty_scorer <novelty_scorer>
# Arguments after the script name are passed through to scripts/slurm/search_variant.sh.
# With --expander vlm_w_typing, vLLM gets every GPU the search process doesn't need (Gemma-4-31B needs 2:
# --gres=gpu:rtxa6000:2); --expander random needs none (--gres=none).
#SBATCH --job-name=cusi-search-variant
#SBATCH --partition=medium-lg
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:00:00
# (Every launch resumes the run, so resubmit the same command to continue.)
[[ -f scripts/slurm/search_variant.sh ]] || { echo "Submit from the CUSI root"; exit 1; }
bash scripts/slurm/search_variant.sh "$@"
