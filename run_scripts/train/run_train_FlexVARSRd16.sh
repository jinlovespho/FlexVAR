
# FlexVARSR d16  –  1024px SR fine-tuning  (4× / 8× / 16× mixed scales)

# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate pho_varsr

node_rank=${NODE_RANK:-0}
master_addr=${MASTER_ADDR:-127.0.0.1}
master_port=${MASTER_PORT:-$(python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")}

gpus=2,3,4,5
n_gpus=$(echo "$gpus" | tr ',' '\n' | wc -l)
gpu_tag="gpu$(echo "$gpus" | tr ',' '-')"

bs=12
hr_size=1024

ts=$(date +%Y%m%d_%H%M%S)
out_dir=result_train/FlexVARd16_SR
run_dir="${out_dir}/SRd16--${ts}"
mkdir -p "$run_dir"

CUDA_VISIBLE_DEVICES=$gpus torchrun \
    --nnodes=1 \
    --nproc_per_node=$n_gpus \
    --node_rank=$node_rank \
    --master_addr=$master_addr \
    --master_port=$master_port \
    train_sr.py \
        --depth=16 \
        --var_ckpt=pretrained/FlexVARd16-epo179.pth \
        --vae_ckpt=pretrained/FlexVAE.pth \
        --data_path=/mnt/dataset1/VAR_VSR/dataset/image_data/NKUSR8K \
        --hr_size=${hr_size} \
        --sr_scales=4_8_16 \
        --bs=${bs} \
        --ep=50 \
        --lr=5e-5 \
        --wd=0.05 \
        --grad_clip=2.0 \
        --fp16=2 \
        --ac=1 \
        --workers=4 \
        --save_every=1 \
        --eval_every=1 \
        --out_dir="$out_dir" \
        --exp_name="${gpu_tag}__flexvar-sr${hr_size}__bs${bs}" \
        --ts="$ts" \
        --wandb \
        2>&1 | tee "${run_dir}/train.log"
