#!/usr/bin/env bash
# One phase of the interleaved tree on Web or Android (cusi/search/interleave.py): random search, then the typing-only
# VLM explorer, then random search again, inside the main trees' budget of expansion wall seconds.
#   phase 1  the first --random_first_s of the existing random tree --source_run   run <name>_p1_random
#   phase 2  --phase typing: vlm_typing_only from phase 1, at most --typing_max_s   run <name>_p2_typing
#   phase 3  --phase random: random from phase 2, until the tree has --total_s      run <name>
# Run from the CUSI root (Slurm wrapper: slurm/search_interleaved.sh). --phase typing builds phase 1 first if it is not
# there (on the node, a few minutes, no GPU). Resubmitting the same command resumes the phase; a finished phase is a
# no-op, and --phase random refuses to start before phase 2 has finished. The search itself is scripts/slurm/search.sh
# (run_search.py --from_run), which this script calls unchanged; the source tree is never written to.
#
# GPUs: --phase typing serves --model with vLLM on every visible GPU; --phase random needs none.
#
#   bash scripts/slurm/search_interleaved.sh --env <web|android> --seed <seed> --phase <typing|random> \
#       [--model <value>] [--name <value>] [--source_run <value>] [--random_first_s <value>] \
#       [--typing_max_s <value>] [--total_s <value>] [--vllm_port <value>] [--vllm_extra "<more vllm serve flags>"]
#
# --name defaults to sat_interleaved_s<seed> and --source_run to sat_random_s<seed>. --model goes with --phase typing.
# The search's steps, node threshold, saturation patience, max expansions, seed and state encoding are the source
# tree's own (read from its config).
source scripts/utils.sh || { echo "Could not source utils"; exit 1; }
SEARCH_INTERLEAVED_ESSENTIALS=("env" "seed" "phase")
declare -A SEARCH_INTERLEAVED_DEFAULTS=(
    ["model"]="none"
    ["name"]="none"
    ["source_run"]="none"
    ["random_first_s"]="72000"
    ["typing_max_s"]="104400"
    ["total_s"]="248400"
    ["vllm_port"]="none"
    ["vllm_extra"]="none"
)
declare -A ARGS
populate_dict SEARCH_INTERLEAVED_DEFAULTS ARGS
REQUIRED_ARGS=()
populate_array SEARCH_INTERLEAVED_ESSENTIALS REQUIRED_ARGS
parse_args ARGS REQUIRED_ARGS "$@"

ENV_NAME="${ARGS["env"]}"
PHASE="${ARGS["phase"]}"
MODEL="${ARGS["model"]}"
NAME="${ARGS["name"]}"; [[ "$NAME" == "none" ]] && NAME="sat_interleaved_s${ARGS["seed"]}"
SOURCE_RUN="${ARGS["source_run"]}"; [[ "$SOURCE_RUN" == "none" ]] && SOURCE_RUN="sat_random_s${ARGS["seed"]}"
case "$PHASE" in
    typing) [[ "$MODEL" != "none" ]] || { echo "Error: --phase typing needs --model."; exit 1; } ;;
    random) [[ "$MODEL" == "none" ]] || { echo "Error: --model goes with --phase typing only."; exit 1; } ;;
    *) echo "Error: --phase is typing or random."; exit 1 ;;
esac
TREE=(--env "$ENV_NAME" --source_run "$SOURCE_RUN" --name "$NAME" --random_first_s "${ARGS["random_first_s"]}"
      --typing_max_s "${ARGS["typing_max_s"]}" --total_s "${ARGS["total_s"]}")
echo "Node: $(hostname)  interleaved tree $NAME from $SOURCE_RUN, phase $PHASE"

if [[ "$PHASE" == "typing" ]]; then
    python run_interleaved.py prefix "${TREE[@]}" || { echo "Building phase 1 failed"; exit 1; }
fi
PLAN=$(python run_interleaved.py plan "${TREE[@]}" --phase "$PHASE") || { echo "$PLAN"; echo "Planning failed"; exit 1; }
plan_value() { echo "$PLAN" | sed -n "s/^plan_$1=//p"; }
echo "$PLAN" | grep "^plan_"
if [[ "$(plan_value action)" == "done" ]]; then
    echo "Phase $PHASE of $NAME is finished ($(plan_value reason)); nothing to run."
    exit 0
fi
[[ "$(plan_value action)" == "run" ]] || { echo "No plan for phase $PHASE"; exit 1; }

SEARCH=(--env "$ENV_NAME" --run "$(plan_value run)" --max_expansions "$(plan_value max_expansions)"
        --image_embedder "$(plan_value image_embedder)" --text_embedder "$(plan_value text_embedder)"
        --novelty_scorer "$(plan_value novelty_scorer)" --expander "$(plan_value expander)")
[[ "$MODEL" != "none" ]] && SEARCH+=(--model "$MODEL")
[[ "${ARGS["vllm_port"]}" != "none" ]] && SEARCH+=(--vllm_port "${ARGS["vllm_port"]}")
[[ "${ARGS["vllm_extra"]}" != "none" ]] && SEARCH+=(--vllm_extra "${ARGS["vllm_extra"]}")
bash scripts/slurm/search.sh "${SEARCH[@]}" --extra "$(plan_value extra)"
STATUS=$?
python run_interleaved.py report "${TREE[@]}"
exit $STATUS
