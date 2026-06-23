

# d16
CUDA_VISIBLE_DEVICES=0 torchrun --nnodes=1 --nproc_per_node=1 --node_rank=$node_rank  --master_addr=$master_addr --master_port=$master_port  train.py \
                                                                --depth=16 --bs=768 --ep=180 --fp16=1 --alng=1e-3 --wpe=0.1