#!/bin/bash
#./run.sh 1 5.0 500 64 0 'sym'
python -m egg.zoo.context_game2.train \
    --perceptual_dimensions "[20, 20]" \
    --vocab_size 200 \
    --n_distractors 1 \
    --n_epoch 25 \
    --n_agents 4 \
    --max_len 1  \
    --task_no 2 \
    --temperature 5.0 \
    --sender_lr 0.0001 \
    --receiver_lr 0.0001 \
    --sender_hidden 1000 \
    --receiver_hidden 20 \
    --heterog_value 1 \
    --batch_size 64 \
    --random_seed 498 \
    --data_seed 527 \
    --train_samples 80 \
    --validation_samples 15\
    --test_samples 5 \
    --run_idx 1 \
    --evaluate \
    --mode 'ffw' \
    --dump_msg_folder '../messages' \
    --dump_data_folder './data' \
    --shuffle_train_data

