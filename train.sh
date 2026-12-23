#!/usr/bin/env bash
set -eu
torchrun --standalone --nproc_per_node="${NPROC:-4}" train_val_no_wfc.py \
  --data-path datasets --output-dir runs --model-name h_model \
  --input-irreps 64x0e --radius 8.0 --num-basis 64 --trace-out-len 81 \
  --target hamiltonian --target-blocks-type all --is-accurate-label \
  --ham-loss-mode original --epochs 30 --seed 42 --batch-size 1 \
  --eval-batch-size 1 --workers 0 --lr 3e-4 --min-lr 1e-6 \
  --weight-decay 0 --warmup-epochs 0 --sched cosine "$@"
