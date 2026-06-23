#!/bin/bash

# ── environment ──────────────────────────────────────────────────────────────
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_DEBUG=WARN

node_rank=${NODE_RANK:-0}
master_addr=${MASTER_ADDR:-127.0.0.1}
master_port=${MASTER_PORT:-29600}
nnodes=${NNODES:-1}
nproc_per_node=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}   # auto-detect GPUs

# ── FlexVARd16  2048px SR  (4× 8× 16× mixed-scale) ──────────────────────────
torchrun \
    --nnodes=$nnodes \
    --nproc_per_node=$nproc_per_node \
    --node_rank=$node_rank \
    --master_addr=$master_addr \
    --master_port=$master_port \
    train_sr.py \
        --depth=16 \
        --var_ckpt=pretrained/FlexVARd16-epo179.pth \
        --vae_ckpt=pretrained/FlexVAE.pth \
        --data_path=/mnt/dataset1/VAR_VSR/dataset/image_data/NKUSR8K \
        --hr_size=2048 \
        --sr_scales=4_8_16 \
        --bs=16 \
        --ep=50 \
        --lr=5e-5 \
        --wd=0.05 \
        --grad_clip=2.0 \
        --fp16=2 \
        --ac=1 \
        --workers=4 \
        --save_every=5 \
        --out_dir=out_sr \
        --exp_name=flexvard16_sr2048 \
        --wandb
