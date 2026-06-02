#!/bin/bash
set -x  # print the commands

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-'0'}  # Set the GPU you want to use

ROOT_DIR=/path/to/project
OUTPUT_DIR=${ROOT_DIR}/path/to/workdir
DATA_PATH=${ROOT_DIR}/path/to/csv
DATA_ROOT=${ROOT_DIR}/path/to/data

GPUS_PER_NODE=${GPUS_PER_NODE:-1}  # Number of GPUs in each node

OMP_NUM_THREADS=1 python -m torch.distributed.run --nproc_per_node=${GPUS_PER_NODE} --master_port=29500 \
        run_mae_pretraining.py \
        --fname_tmpl '{}.jpg' \
        --data_root ${DATA_ROOT} \
        --data_path ${DATA_PATH} \
        --mask_type tube \
        --mask_ratio 0.9 \
        --decoder_mask_type run_cell \
        --decoder_mask_ratio 0.5 \
        --model pretrain_videomae_small_patch16_224 \
        --decoder_depth 4 \
        --use_rope \
        --batch_size 128 \
        --num_sample 1 \
        --num_frames 16 \
        --sampling_rate 3 \
        --input_size 224 \
        --num_workers 10 \
        --lr 1e-3 \
        --opt adamw \
        --opt_betas 0.9 0.95 \
        --warmup_epochs 20 \
        --save_ckpt_freq 100 \
        --epochs 200 \
        --log_dir ${OUTPUT_DIR} \
        --output_dir ${OUTPUT_DIR}