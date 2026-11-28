#!/usr/bin/env bash
set -euo pipefail

IMAGES_ZIP="${IMAGES_ZIP:?set IMAGES_ZIP to bdd100k_images_100k.zip}"
LABELS_ZIP="${LABELS_ZIP:?set LABELS_ZIP to bdd100k_det_20_labels_trainval.zip}"
EPOCHS="${EPOCHS:-30}"
BATCH="${BATCH:-32}"
RUNS="${RUNS:-sup_day sup_day_x2 pseudo_t30 pseudo_t50 pseudo_t70 oracle}"
PREP_ARGS="${PREP_ARGS:-}"
TRAIN_ARGS="${TRAIN_ARGS:-}"
PY="${PY:-python}"
TEACHER="${TEACHER:-dino_basic}"

[ -f data/bdd_subset/manifest.json ] || $PY scripts/prepare_bdd.py --images "$IMAGES_ZIP" --labels "$LABELS_ZIP" $PREP_ARGS

$PY scripts/predict.py --models dino_basic dino_descriptive dino_synonyms --splits night_val
$PY scripts/evaluate.py --models dino_basic dino_descriptive dino_synonyms --splits night_val --out results/prompt_selection.json

$PY scripts/predict.py --models "$TEACHER" --splits night_train day_test night_test
$PY scripts/build_datasets.py --pseudo "preds/$TEACHER/night_train.json"

for run in $RUNS; do
  $PY scripts/train.py --run "$run" --epochs "$EPOCHS" --batch "$BATCH" $TRAIN_ARGS
done

$PY scripts/predict.py --models yolo11n_pretrained $RUNS --splits day_test night_test
$PY scripts/evaluate.py --models yolo11n_pretrained $RUNS "$TEACHER"
$PY scripts/benchmark.py
$PY scripts/plot.py
$PY scripts/qualitative.py --split night_test
