#!/bin/bash
#./run.sh 1 5.0 500 64 0 'sym'
# for comp -> 0.001?, 250recv hi
# for colour -> 0.0004, 1.5 (20 recv hidden)
#120/60
#make 4 agents, change nr distractors 
python -m egg.zoo.context_game2.train \
    --perceptual_dimensions "[30, 30]" \
    --vocab_size ${12} \
    --n_distractors ${13} \
    --n_epoch 50 \
    --n_agents 4 \
    --max_len 4  \
    --task_no $5 \
    --temperature $2 \
    --sender_lr ${17} \
    --receiver_lr ${17} \
    --sender_hidden $3 \
    --sender_layers ${18} \
    --length_cost ${15} \
    --run_stats ${10} \
    --checkpoint_idx ${11} \
    --receiver_hidden $3 \
    --heterog_value $1 \
    --batch_size $4 \
    --run_idx $7 \
    --random_seed 698 \
    --data_seed $8 \
    --train_samples 80 \
    --validation_samples 15 \
    --kl_incr $9 \
    --test_samples 5 \
    --sender_ent ${16} \
    --evaluate \
    --mode $6 \
    --embeddings ${14} \
    --dump_msg_folder '../messages2' \
    --dump_data_folder './data' \
    --shuffle_train_data

