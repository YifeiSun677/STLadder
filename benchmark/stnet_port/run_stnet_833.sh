#!/bin/bash
set -u

PANEL=/workspace/panels/panel_train.txt
ROOT=output/densenet121_224/top_833

cd /workspace/ST-Net
mkdir -p "$ROOT"

GENES=$(cat "$PANEL")
echo "panel genes: $(wc -w <<< "$GENES")"

ALL="A B C D E F G H"

for P in $ALL; do
  TRAIN=$(echo $ALL | sed "s/$P//")
  echo "=== held-out $P  ($(date)) ==="
  python -m stnet run_spatial \
    --model densenet121 \
    --pretrained \
    --window 224 \
    --epochs 25 \
    --lr 1e-5 \
    --optim SGD \
    --momentum 0.9 \
    --batch 32 \
    --workers 16 \
    --gene_transform log \
    --norm \
    --gpu \
    --test 0.25 \
    --testpatients "$P" \
    --checkpoint "$ROOT/${P}_checkpoints/epoch_" \
    --keep_checkpoints 7 \
    --pred_root "$ROOT/${P}_" \
    --logfile "$ROOT/${P}_gene.log" \
    --trainpatients $TRAIN \
    --gene_list $GENES \
    --gene
done

echo "=== done $(date) ==="
