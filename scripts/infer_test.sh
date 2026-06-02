set -x

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-'3'}

ROOT_DIR=~/301_pretrain
DATA_PATH=${ROOT_DIR}/data/finetune/CAG诊断二尖瓣重度反流202502
MODEL_PATH=${ROOT_DIR}/VideoMAEv2/work_dir/vit_b_cag_pt_200e_mr2502_ft_10e_rope/checkpoint-latest.pth

OMP_NUM_THREADS=1 python -m torch.distributed.run \
  ${ROOT_DIR}/VideoMAEv2/infer_test.py \
  --checkpoint ${MODEL_PATH} \
  --data_root ${DATA_PATH} \
  --model vit_base_patch16_224 \
  --num_classes 2 \
  --num_frames 16 \
  --sampling_rate 3 \
  --input_size 224 \
  --warmup 10 \
  --repeat 50
