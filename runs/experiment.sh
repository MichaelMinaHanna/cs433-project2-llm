#!/bin/bash
# CS-433 Project 2 -- experiment runner: rebuilds our submitted model from scratch.
# data (FineWeb 4 + FineMath 15 shards) -> tokenizer -> pretrain d12 math_30 6700 steps
# -> standard SFT -> RL 5e7 math + 5e7 code -> evaluation -> packaging. ~95% of B.
#   bash runs/experiment.sh   |   NPROC=4 bash runs/experiment.sh
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-project2_final_math30}"
mkdir -p "$NANOCHAT_BASE_DIR" results
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
# Step 1-2: data, tokenizer, RL problems
python -m scripts.prepare_data --config configs/data/project2_final_15.json
python -m scripts.tok_train
python -m scripts.prepare_data --rl
# Step 3: pretraining
$LAUNCH scripts.base_train $SEP --depth=12 --max-seq-len=1024 --window-pattern=L \
    --num-iterations=6700 --batch-size=512 --device-batch-size=32 --save-every=1000 \
    --mixture=configs/mixtures/math_30.json --model-tag=$TAG --run=$WANDB_RUN
# Step 4: SFT
$LAUNCH scripts.chat_sft $SEP --model-tag=$TAG --output-tag=$TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 --val-every=0 --save-every=25 --run=$WANDB_RUN
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output results/${TAG}_sft.json
# Step 5: RL
$LAUNCH scripts.chat_rl $SEP --model-tag=$TAG --output-tag=$TAG \
    --math-tokens 5e7 --code-tokens 5e7 --run=$WANDB_RUN
# Step 6: evaluation
$LAUNCH scripts.evaluate $SEP --model rl:$TAG --output results/${TAG}_rl.json \
    --save-outputs results/${TAG}_rl_outputs.jsonl
# Step 7: packaging
python -m scripts.make_submission --model rl:$TAG --runner runs/experiment.sh --out submission
