#!/usr/bin/env bash
# An alternate search procedure for the VLM explorer on Web or Android (run_search_variant.py: plain episodes, or the
# tree search with another hint). Run from the CUSI root (Slurm wrapper: slurm/search_variant.sh). Resubmitting the
# same command resumes the run. scripts/slurm/search.sh and its runs are untouched by this.
#
# GPUs: with --expander vlm_w_typing, vLLM serves --model on every visible GPU (the search process itself needs none
# with the random_patch image embedder; with cnn / siglip it takes the first visible GPU and vLLM the rest).
# --expander random needs no GPU. Both envs run in the CUSI container (Android starts one emulator, which needs
# /dev/kvm).
#
#   bash scripts/slurm/search_variant.sh --env <web|android> --run <run> --structure <tree|episodes> \
#       --expander <random|vlm_w_typing> --steps <steps> --node_threshold <node_threshold> \
#       --max_expansions <max_expansions> --image_embedder <image_embedder> --text_embedder <text_embedder> \
#       --novelty_scorer <novelty_scorer> \
#       [--model <value>] [--hint <stay|notebook>] [--temperature <value>] [--vllm_port <value>] \
#       [--overwrite <value>] [--ignore_config_violation <value>] [--vllm_extra "<more vllm serve flags>"] \
#       [--extra "<more run_search_variant.py flags>"]
#
# --model, --hint and --temperature go with --expander vlm_w_typing. --extra passes further run_search_variant.py
# flags verbatim, e.g. --extra "--saturation_patience 50 --seed 1 --budget_metric wall_s --budget 248400".
source scripts/utils.sh || { echo "Could not source utils"; exit 1; }
SEARCH_VARIANT_ESSENTIALS=("env" "run" "structure" "expander" "steps" "node_threshold" "max_expansions"
                           "image_embedder" "text_embedder" "novelty_scorer")
declare -A SEARCH_VARIANT_DEFAULTS=(
    ["model"]="none"
    ["hint"]="none"
    ["temperature"]="none"
    ["vllm_port"]="none"
    ["vllm_extra"]="none"
    ["extra"]="none"
    ["overwrite"]="false"
    ["ignore_config_violation"]="false"
)
declare -A ARGS
populate_dict SEARCH_VARIANT_DEFAULTS ARGS
REQUIRED_ARGS=()
populate_array SEARCH_VARIANT_ESSENTIALS REQUIRED_ARGS
parse_args ARGS REQUIRED_ARGS "$@"

ENV_NAME="${ARGS["env"]}"
MODEL="${ARGS["model"]}"
IS_VLM=false; [[ "${ARGS["expander"]}" == vlm_* ]] && IS_VLM=true
HAS_MODEL=false; [[ "$MODEL" != "none" ]] && HAS_MODEL=true
if [[ "$IS_VLM" != "$HAS_MODEL" ]]; then
    echo "Error: --model goes with --expander vlm_w_typing, and only with it."; exit 1
fi
JOB="${SLURM_JOB_ID:-local$$}"
PORT="${ARGS["vllm_port"]}"
if [[ "$PORT" == "none" ]]; then
    PORT=$(( 8100 + $(echo "$JOB" | tr -cd '0-9' | tail -c 6 | sed 's/^0*//;s/^$/0/') % 800 ))
fi
echo "Node: $(hostname)  GPUs: ${CUDA_VISIBLE_DEVICES:-none}  env=$ENV_NAME run=${ARGS["run"]} structure=${ARGS["structure"]} expander=${ARGS["expander"]} hint=${ARGS["hint"]} model=$MODEL"

FLAGS=(--env "$ENV_NAME" --run_name "${ARGS["run"]}" --structure "${ARGS["structure"]}"
       --expander "${ARGS["expander"]}" --steps "${ARGS["steps"]}" --node_threshold "${ARGS["node_threshold"]}"
       --max_expansions "${ARGS["max_expansions"]}" --image_embedder "${ARGS["image_embedder"]}"
       --text_embedder "${ARGS["text_embedder"]}" --novelty_scorer "${ARGS["novelty_scorer"]}")
[[ "$MODEL" != "none" ]] && FLAGS+=(--model_name "$MODEL" --model_backend vllm --vllm_base_url "http://127.0.0.1:$PORT/v1/")
[[ "${ARGS["hint"]}" != "none" ]] && FLAGS+=(--hint "${ARGS["hint"]}")
[[ "${ARGS["temperature"]}" != "none" ]] && FLAGS+=(--temperature "${ARGS["temperature"]}")
[[ "${ARGS["overwrite"]}" == "true" ]] && FLAGS+=(--overwrite)
[[ "${ARGS["ignore_config_violation"]}" == "true" ]] && FLAGS+=(--ignore_config_violation)
EXTRA=()
[[ "${ARGS["extra"]}" != "none" ]] && read -r -a EXTRA <<< "${ARGS["extra"]}"

SEARCH_NEEDS_GPU=false
if [[ "${ARGS["image_embedder"]}" == "cnn" || "${ARGS["image_embedder"]}" == "siglip" \
      || "${ARGS["novelty_scorer"]}" == "world_model" ]]; then
    SEARCH_NEEDS_GPU=true
fi
SEARCH_GPU=""
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$SEARCH_NEEDS_GPU" == "true" ]]; then
    SEARCH_GPU=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f1)
fi
echo "Search process GPU: ${SEARCH_GPU:-none}"
if [[ "$MODEL" != "none" ]]; then
    if [[ -n "$SEARCH_GPU" ]]; then
        VLLM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f2- -s)
        VLLM_GPUS="${VLLM_GPUS:-$CUDA_VISIBLE_DEVICES}"
    else
        VLLM_GPUS="$CUDA_VISIBLE_DEVICES"
    fi
    VEXTRA=(); [[ "${ARGS["vllm_extra"]}" != "none" ]] && VEXTRA=(--extra "${ARGS["vllm_extra"]}")
    CUDA_VISIBLE_DEVICES="$VLLM_GPUS" bash scripts/serve_vllm.sh --model "$MODEL" --port "$PORT" "${VEXTRA[@]}" || exit 1
    trap "bash scripts/stop_vllm.sh --port $PORT" EXIT
fi
JOB_GPUS="${CUDA_VISIBLE_DEVICES:-}"
export CUDA_VISIBLE_DEVICES="$SEARCH_GPU"
# The container gets the job's GPUs whenever it has any, so NVML can account for them (a vLLM server's included);
# CUDA_VISIBLE_DEVICES still decides what the search process itself uses.
NV=0
[[ -n "$JOB_GPUS" ]] && NV=1

CMD="python -u run_search_variant.py ${FLAGS[*]@Q} ${EXTRA[*]@Q}"
case "$ENV_NAME" in
    web) CUSI_CONTAINER_NV=$NV bash scripts/container.sh bash -c "$CMD" ;;
    android)
        CUSI_CONTAINER_NV=$NV bash scripts/container.sh bash -c "
            bash scripts/android_emulator.sh --action start --snapshots true || exit 1
            trap 'bash scripts/android_emulator.sh --action stop' EXIT
            $CMD
        " ;;
    *) echo "Unknown --env $ENV_NAME (web or android)"; exit 1 ;;
esac
