## Anonymous Supplementary Artifact

This repository contains the code accompanying the anonymous submission. It is provided solely for the purpose of reproducing the experimental results reported in the paper. No author or affiliation information is included in this artifact.

## Installation

Install Python packages(Python >=3.10):

```bash
pip install -r ppl/requirements.txt
pip install -r longbench/requirements.txt
```

## Training and evaluation

**For example**, we describe how to run experiments for **PrismCache** using **HIGGS** as the quantizer.

The experiments are divided into two parts:

1. Perplexity evaluation in the `ppl` directory.
2. LongBench evaluation in the `longbench` directory.

For perplexity evaluation, we use the base/non-instruct model, e.g., `meta-llama/Meta-Llama-3.1-8B`.  
For LongBench evaluation, we use the corresponding instruct model, e.g., `meta-llama/Meta-Llama-3.1-8B-Instruct`.

### Extract WBT parameters

**For convenience**, we first extract and save the WBT parameters using `ppl/extract_basepredictor/extract_basepredictors_baseonly.py`.

The following example extracts PrismCache's WBT parameters for the base model used in PPL evaluation:

```bash
#!/usr/bin/env bash
set -euo pipefail

# model
MODEL_ID="meta-llama/Meta-Llama-3.1-8B"
MODEL_SLUG="$(printf '%s' "$MODEL_ID" | tr '/:' '_')"

# script
PY_SCRIPT="ppl/extract_basepredictor/extract_basepredictors_baseonly.py"

# output
OUT_DIR="ppl/extract_basepredictor/BasePredictors_baseonly"
mkdir -p "$OUT_DIR"

# pseudo-inverse parameter
PINV_RCOND="0.1"
PINV_RCOND_TAG="$(printf '%s' "$PINV_RCOND" | sed 's/+//g; s/\./p/g')"

# runtime
export CUDA_VISIBLE_DEVICES=0
TORCH_DTYPE="bfloat16"
DEVICE="cuda:0"

PREDICTORS_OUT="${OUT_DIR}/BasePredictors_${MODEL_SLUG}_rcond-${PINV_RCOND_TAG}.pt"
LOG_FILE="${OUT_DIR}/extract_basepredictors_baseonly_${MODEL_SLUG}_rcond-${PINV_RCOND_TAG}.log"

nohup python -u "$PY_SCRIPT" \
  --model_name "$MODEL_ID" \
  --torch_dtype "$TORCH_DTYPE" \
  --device "$DEVICE" \
  --pinv_rcond "$PINV_RCOND" \
  --skip_layer0 \
  --output_path "$PREDICTORS_OUT" \
  --local_files_only \
  --trust_remote_code \
  > "$LOG_FILE" 2>&1 &

echo "Started."
echo "Log -> $LOG_FILE"
echo "Output predictors -> $PREDICTORS_OUT"
```

If predictors are used for LongBench, enter `longbench` and extract another WBT file for the instruct model by changing:

```bash
MODEL_ID="meta-llama/Meta-Llama-3.1-8B-Instruct"
```

### Perplexity evaluation

For perplexity evaluation, we use `ppl/evaluate_perplexity_basediagaffine.py`.

The following example runs PrismCache with HIGGS on `meta-llama/Meta-Llama-3.1-8B`:

```bash
#!/usr/bin/env bash
set -euo pipefail

cd ppl

# runtime
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=16

# script / model
PY_SCRIPT="evaluate_perplexity_basediagaffine.py"
MODEL_ID="meta-llama/Meta-Llama-3.1-8B"
MODEL_SLUG="$(printf '%s' "$MODEL_ID" | tr '/:' '_')"

# evaluation parameters
MODEL_SEQLEN=8192
CHUNK_SIZE=32
RECENT_BUFFER_SIZE=128
PREFIX_SIZE=4
TORCH_DTYPE="bfloat16"
SEED=0

# HIGGS parameters
EDENN_D=4
EDENN_N=16
HADAMARD_GROUPSIZE=1024

USE_DIAGAFFINE_CORRECTION=true
DIAGAFFINE_CHUNK_SIZE=64
SIDE_INFO_DTYPE="int4"
SIDE_INFO_GROUP_SIZE=64
DIAGAFFINE_EPS="1e-6"

# predictor path
PINV_RCOND="0.1"
PINV_RCOND_TAG="$(printf '%s' "$PINV_RCOND" | sed 's/+//g; s/\./p/g')"

PREDICTORS_DIR="extract_basepredictor/BasePredictors_baseonly"
PREDICTORS_FILE="BasePredictors_${MODEL_SLUG}_rcond-${PINV_RCOND_TAG}.pt"
PREDICTORS_INPUT_PATH="${PREDICTORS_DIR}/${PREDICTORS_FILE}"

# output
OUT_DIR="eval_ppl_out/basediagaffine/HIGGS/${MODEL_SLUG}"
mkdir -p "$OUT_DIR"
LOG_FILE="${OUT_DIR}/${MODEL_SLUG}__eval_ppl.log"

python -u "$PY_SCRIPT" \
  --model_name "$MODEL_ID" \
  --torch_dtype "$TORCH_DTYPE" \
  --model_seqlen "$MODEL_SEQLEN" \
  --seed "$SEED" \
  --chunk_size "$CHUNK_SIZE" \
  --recent_buffer_size "$RECENT_BUFFER_SIZE" \
  --hadamard_groupsize "$HADAMARD_GROUPSIZE" \
  --prefix_size "$PREFIX_SIZE" \
  --use_diagaffine_correction "$USE_DIAGAFFINE_CORRECTION" \
  --diagaffine_chunk_size "$DIAGAFFINE_CHUNK_SIZE" \
  --side_info_dtype "$SIDE_INFO_DTYPE" \
  --side_info_group_size "$SIDE_INFO_GROUP_SIZE" \
  --diagaffine_eps "$DIAGAFFINE_EPS" \
  --edenn_d "$EDENN_D" \
  --edenn_n "$EDENN_N" \
  --predictors_input_path "$PREDICTORS_INPUT_PATH" \
  > "$LOG_FILE" 2>&1

echo "Log -> $LOG_FILE"
echo "Predictor -> $PREDICTORS_INPUT_PATH"
```

### LongBench evaluation

For LongBench evaluation, we use `longbench/evaluate_longbench_basediagaffine.py`.

The following example runs PrismCache with HIGGS on `meta-llama/Meta-Llama-3.1-8B-Instruct`:

```bash
#!/usr/bin/env bash
set -euo pipefail

cd longbench

# runtime
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=16

# script / model
PY_SCRIPT="evaluate_longbench_basediagaffine.py"

# MODEL_NAME must be one of the names defined in the MODELS list
# of evaluate_longbench_basediagaffine.py.
MODEL_NAME="llama-3.1-8B-Instruct"
MODEL_ID="meta-llama/Meta-Llama-3.1-8B-Instruct"
MODEL_SLUG="$(printf '%s' "$MODEL_ID" | tr '/:' '_')"

# LongBench datasets
DATASETS="narrativeqa,qasper,multifieldqa_en,passage_retrieval_en,2wikimqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,hotpotqa"

# HIGGS parameters
EDENN_D=4
EDENN_N=16
HADAMARD_GROUPSIZE=1024
RECENT_BUFFER_SIZE=128
PREFIX_SIZE=4

USE_DIAGAFFINE_CORRECTION=1
DIAGAFFINE_CHUNK_SIZE=64
SIDE_INFO_DTYPE="int4"
SIDE_INFO_GROUP_SIZE=64
DIAGAFFINE_EPS=1e-6

# predictor path
PINV_RCOND="0.1"
PINV_RCOND_TAG="$(printf '%s' "$PINV_RCOND" | sed 's/+//g; s/\./p/g')"

PREDICTORS_DIR="extract_basepredictor/BasePredictors_baseonly"
PREDICTORS_FILE="BasePredictors_${MODEL_SLUG}_rcond-${PINV_RCOND_TAG}.pt"
PREDICTORS_INPUT_PATH="${PREDICTORS_DIR}/${PREDICTORS_FILE}"

# output
BIT_CONFIG="$(python - <<EOF
import math
d = int("${EDENN_D}")
n = int("${EDENN_N}")
bit = math.log2(n) / d
print(f"{bit:.2f}".rstrip("0").rstrip(".") + "bit")
EOF
)"

OUT_ROOT="eval_longbench_out/basediagaffine/HIGGS/${MODEL_SLUG}_${BIT_CONFIG}_d${EDENN_D}_n${EDENN_N}"
OUT_PATH="${OUT_ROOT}/pred"
LOG_FILE="${OUT_ROOT}/run.log"
mkdir -p "$OUT_PATH"

python -u "$PY_SCRIPT" \
  --model "$MODEL_NAME" \
  --out_path "$OUT_PATH" \
  --datasets "$DATASETS" \
  --quantize \
  --edenn_d "$EDENN_D" \
  --edenn_n "$EDENN_N" \
  --hadamard_groupsize "$HADAMARD_GROUPSIZE" \
  --recent_buffer_size "$RECENT_BUFFER_SIZE" \
  --prefix_size "$PREFIX_SIZE" \
  --diagaffine_chunk_size "$DIAGAFFINE_CHUNK_SIZE" \
  --side_info_dtype "$SIDE_INFO_DTYPE" \
  --side_info_group_size "$SIDE_INFO_GROUP_SIZE" \
  --diagaffine_eps "$DIAGAFFINE_EPS" \
  --predictors_input_path "$PREDICTORS_INPUT_PATH" \
  > "$LOG_FILE" 2>&1

echo "Predictions -> $OUT_PATH"
echo "Log -> $LOG_FILE"
echo "Predictor -> $PREDICTORS_INPUT_PATH"
```

The PPL evaluation reports perplexity under the selected PrismCache and HIGGS settings.  
The LongBench evaluation saves predictions to `OUT_PATH`, which can then be used for LongBench scoring.

Additional scripts named `evaluate_*_aquakv.py`, `evaluate_*_asymkv.py`, `evaluate_*_kivi.py`, and `evaluate_*_xquant.py` provide baseline evaluations. TurboQuant is evaluated using the evaluation scripts provided for AQUA-KV.

## Choosing grid parameters for HIGGS quantizer

Grid configurations, such as `EDENN_D = 4` and `EDENN_N = 16`, can be generated with the grid generation script. For example:

```bash
mkdir grids
python grid_generator.py -d 4 -n 16 -o grids
```

The repository already contains the grid files used in the paper. The above command is only needed to generate new grids.

## Third-party components

This artifact incorporates or adapts components from KIVI, LongBench, AsymKV, XQuant, AQUA-KV, and TurboQuant PyTorch. Relevant copyright and license notices in the corresponding source files have been retained.