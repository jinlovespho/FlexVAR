
# FlexVARSR d16  –  overfitting sanity check on 2 fixed samples
# Goal: loss should drop steadily to near-zero; PSNR should rise above 30 dB.
# If that doesn't happen, training is broken before any full-scale run.

node_rank=${NODE_RANK:-0}
master_addr=${MASTER_ADDR:-127.0.0.1}
master_port=${MASTER_PORT:-$(python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")}

# --var_ckpt=pretrained/FlexVARd16-epo179.pth \
# --exp_name=flexvar-sr-2048-overfit-scratch \
# --sr_scales=4_8_16 \

# LR conditioning strategy:
#   vqvae  — pool VQ-VAE features → 2-layer MLP → [B,C]                       (FlexVARSR)
#   conv   — ResNet CNN → global avg pool → [B,C]                              (FlexVARSRConv)
#   prefix — ControlNet CNN → spatial tokens prepended as prefix sequence      (FlexVARSRPrefix)
#   scale  — CNN feature map bilinearly interpolated to each VAR scale as residuals (FlexVARSRScale)
lr_cond_type=vqvae
# lr_cond_type=conv
# lr_cond_type=prefix
# lr_cond_type=scale

seed=24

ts=$(date +%Y%m%d_%H%M)
exp_name=flexvar-sr-2048__scale-16__overfit__LRcond-${lr_cond_type}__scratch
out_dir=result_train/FlexVARd16_SR_overfit
run_dir="${out_dir}/${ts}_${exp_name}"
mkdir -p "$run_dir"

CUDA_VISIBLE_DEVICES=4 python train_sr_overfit.py \
        --depth=16 \
        --var_ckpt="" \
        --vae_ckpt=pretrained/FlexVAE.pth \
        --data_path=/mnt/dataset1/VAR_VSR/dataset/image_data/NKUSR8K \
        --hr_size=2048 \
        --sr_scales=16 \
        --lr_cond_type=${lr_cond_type} \
        --overfit_n=1 \
        --bs=1 \
        --ep=100 \
        --iters_per_ep=200 \
        --lr=1e-4 \
        --wd=0.05 \
        --grad_clip=2.0 \
        --fp16=2 \
        --save_every=50 \
        --eval_every=5 \
        --log_every=5 \
        --out_dir="$out_dir" \
        --exp_name="$exp_name" \
        --ts="$ts" \
        --seed=${seed} \
        --wandb \
        2>&1 | tee "${run_dir}/train.log"
