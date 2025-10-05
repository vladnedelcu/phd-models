#!/bin/bash
#./run.sh 1 5.0 500 64 0 'sym'
# for colour -> 0.0004, 1.5
#120/60
python -m egg.zoo.context_game2.train \
    --perceptual_dimensions "[30, 30]" \
    --vocab_size ${12} \
    --n_distractors 1 \
    --n_epoch 60 \
    --n_agents 3 \
    --max_len 1  \
    --task_no $5 \
    --temperature $2 \
    --sender_lr 0.0004 \
    --receiver_lr 0.0004 \
    --sender_hidden $3 \
    --run_stats ${10} \
    --checkpoint_idx ${11} \
    --receiver_hidden 20 \
    --heterog_value $1 \
    --batch_size $4 \
    --run_idx $7 \
    --random_seed 698 \
    --data_seed $8 \
    --train_samples 80 \
    --validation_samples 15 \
    --kl_incr $9 \
    --test_samples 5 \
    --evaluate \
    --mode $6 \
    --dump_msg_folder '../messages' \
    --dump_data_folder './data' \
    --shuffle_train_data

