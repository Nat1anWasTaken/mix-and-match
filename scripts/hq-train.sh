#!/usr/bin/env bash
# One training run as a HyperQueue task: the environment scripts/train.sbatch sets up, then
# torchrun on the GPUs HQ gave this task. Queue it with scripts/hq-submit-train.sh, which
# passes the train.py arguments through.
#
# HQ restarts a task whose worker was lost (node fault, pool job hitting its --time). The
# restart has the same arguments, and train.py refuses to start over a run directory that
# already holds checkpoints, so this adds --resume whenever the run has one.
set -euo pipefail
exec 2>&1

# sbatch passes BASH_ENV (Lmod's init) down to the worker, but not when the pool was
# submitted by the HQ server's allocation queue, which runs outside a login shell. Then
# load Lmod's init directly: /etc/profile.d/lmod.sh returns early inside a Slurm job
# (it checks SLURM_NODELIST), so sourcing it defines nothing. MODULEPATH as it sets it
# (and Lmod's init reads unset variables such as FPATH, so not under set -u). That
# environment also lacks the login shell's PATH, where uv is
if ! type module &>/dev/null; then
    export MODULEPATH=${MODULEPATH:-/work/envstack/apps/modulefiles/x86/application:/work/envstack/apps/modulefiles/x86/tools:/work/envstack/apps/modulefiles/x86/cores}
    set +u
    source /opt/ohpc/admin/lmod/lmod/init/bash
    set -u
fi
command -v uv &>/dev/null || export PATH=$HOME/.local/bin:$PATH
module purge
module load cuda/13.0

export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS=4
export WANDB_MODE="${WANDB_MODE:-online}"
export PYTHONUNBUFFERED=1
# S3 keys from the flock profile, which renews them; see scripts/train.sbatch
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE=flock
export AWS_ENDPOINT_URL=https://s3.flock.cerulean.works
# Each task is a --standalone torchrun on one node; see scripts/train.sbatch
export NCCL_SOCKET_IFNAME=lo

args=("$@")
run_name="" output_dir=checkpoints resume=0
for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
        --run-name) run_name=${args[i + 1]} ;;
        --run-name=*) run_name=${args[i]#*=} ;;
        --output-dir) output_dir=${args[i + 1]} ;;
        --output-dir=*) output_dir=${args[i]#*=} ;;
        --resume) resume=1 ;;
    esac
done
# The same test as PretrainedCheckpointer.latest: any step-<N> directory (a save still in
# progress is step-<N>.partial and does not count)
if (( ! resume )) && [[ -n $run_name ]] &&
    compgen -G "$output_dir/$run_name/step-*" | grep -E '/step-[0-9]+$' >/dev/null; then
    echo "$output_dir/$run_name holds a checkpoint, adding --resume"
    args+=(--resume)
fi

gpus=$(tr ',' '\n' <<<"$CUDA_VISIBLE_DEVICES" | wc -l)
commit=$(git rev-parse --short HEAD)
echo "hq task $HQ_JOB_ID.$HQ_TASK_ID (attempt ${HQ_INSTANCE_ID:-?}) in slurm job $SLURM_JOB_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, CPUs $HQ_CPUS, commit $commit"
if [[ -n ${HQ_SUBMIT_COMMIT:-} && $HQ_SUBMIT_COMMIT != "$commit" ]]; then
    echo "warning: queued at commit $HQ_SUBMIT_COMMIT, but the checkout is now at $commit"
fi
echo "args: ${args[*]}"
# The task can see every GPU on the node; CUDA uses only these
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"

# A run that dies before its first training step because of the cluster, not our code,
# is tried again here, up to MAX_ATTEMPTS times. HQ itself only restarts tasks whose
# worker was lost; a task that exits non-zero stays failed.
#
#   - a service refusing (Hugging Face's 429 rate limit, flock-api answering 5xx, as
#     the S3 credential process reports it): wait a minute and try again on this node
#   - no network answer at all (S3 timeouts): this node may be bad.
#     ~/.local/opt/hyperqueue/hq-health.sh suspect records it; at the second such failure
#     on this node within 15 minutes it marks the node bad (bin/sbatch then keeps new
#     pools off it) and stops this pool's worker, so HQ starts this task and the others
#     here again on other nodes. Before that, the task tries again on this node
#
# A run that got to a training step is not retried: whatever happened is not a startup
# problem.
MAX_ATTEMPTS=3
SERVICE_ERRORS='429 Too Many Requests|answered 5[0-9][0-9]'
NETWORK_ERRORS='NETWORK_CONNECTION|curlCode: 28|Timeout was reached|Connection timed out'
health=$HOME/.local/opt/hyperqueue/hq-health.sh
output=$(mktemp)
trap 'rm -f "$output"' EXIT
stopping=0

for ((attempt = 1; ; attempt++)); do
    (( attempt > 1 )) && echo "attempt $attempt of $MAX_ATTEMPTS on this node"
    : >"$output"
    # --no-sync: tasks on one node start at the same time, and uv syncing the shared
    # .venv from several of them at once would race. Run `uv sync --frozen` before
    # queueing. In the background, so a TERM (HQ cancelling the task or stopping its
    # worker) reaches the trap at once and is passed on to torchrun
    uv run --frozen --no-sync torchrun --standalone --nproc_per_node="$gpus" \
        train.py "${args[@]}" > >(tee -a "$output") 2>&1 &
    child=$!
    trap 'stopping=1; kill -TERM "$child" 2>/dev/null' TERM INT
    status=0
    wait "$child" || status=$?
    # A TERM ends the first wait early; wait for torchrun itself to exit
    while kill -0 "$child" 2>/dev/null; do wait "$child" || status=$?; done
    trap - TERM INT
    # tee may still be writing the last lines
    sleep 1

    (( status == 0 )) && exit 0
    (( stopping )) && exit "$status"

    if grep -qE '^step [0-9]+:' "$output" || (( attempt >= MAX_ATTEMPTS )); then
        exit "$status"
    fi

    if grep -qE "$SERVICE_ERRORS" "$output"; then
        echo "failed on a service error ($(grep -m1 -oE "$SERVICE_ERRORS" "$output")), trying again in 60 s"
        sleep 60
        continue
    fi

    if reason=$(grep -m1 -oE "($NETWORK_ERRORS).{0,100}" "$output"); then
        if [[ -x $health ]] && "$health" suspect "$reason"; then
            echo "this node is marked bad and its worker is stopping; HQ will run this task elsewhere"
            # Until the worker's stop reaches this task
            trap 'exit "$status"' TERM INT
            sleep 600 &
            wait $! || true
            exit "$status"
        fi
        echo "failed on a network error, trying again on this node"
        continue
    fi

    exit "$status"
done
