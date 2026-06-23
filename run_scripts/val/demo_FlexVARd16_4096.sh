#!/bin/bash
# Inference: 256x256 default (10 steps, depth=24, FlexVARd24-epo349)

source $(conda info --base)/etc/profile.d/conda.sh
conda activate pho_varsr

cd "$(dirname "$0")/../.."

var_ckpt="pretrained/FlexVARd16-epo179.pth"
vae_ckpt="pretrained/FlexVAE.pth"
# args_infer_patch_nums="1_2_3_4_5_6_7_8_9_10_12_14_16"
# args_infer_patch_nums="1_2_4_8_16_32_64_128"
# args_infer_patch_nums="1_2_4_8_16_32_48_64_96_112_128_256"
args_infer_patch_nums="1_256"
args_cfg=3.0
args_maxpn=16
depth=16

export TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=1 torchrun --nnodes=1 --nproc_per_node=1 --node_rank=0 --master_port=29500 eval_c2i.py \
    --batch_size 1 \
    --cfg $args_cfg \
    --top_k 900 \
    --maxpn $args_maxpn \
    --infer_patch_nums $args_infer_patch_nums \
    --var_ckpt $var_ckpt \
    --vae_ckpt $vae_ckpt \
    --depth $depth \
    --save_dir result_val/demo/FlexVARd16_4096