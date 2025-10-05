import torch
import torch.nn as nn

from string import ascii_lowercase, punctuation, digits, ascii_uppercase

from itertools import combinations
#from Levenshtein import distance
import numpy as np
import scipy.stats as stats
from datetime import datetime


from torchvision import datasets, transforms
from torch import nn
from torch.nn import functional as F

from os import path, walk, makedirs

from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Union
from attr import asdict, define, make_class, Factory


from egg.zoo.context_game2.analyser import Analyser
from egg.zoo.context_game2.util import get_complexity

class Checkpoint(NamedTuple):
    epoch: int
    model_state_dict: Dict[str, Any]
    optimizer_state_dict: Dict[str, Any]
    optimizer_scheduler_state_dict: Optional[Dict[str, Any]]

class Evaluator(object):
    
    def __init__(self, opts, game, eval_data, inter_data, test_data, testf_data, s_seed=False, write=True):
        self.opts = opts
        self.game = game
        self.eval_data = eval_data
        self.inter_data = inter_data
        self.test_data = test_data
        self.testf_data = testf_data
        self.write = write
        if s_seed:
            self.s_seed = s_seed
        else:
            self.s_seed = self.opts.data_seed
        self.eval_steps = range(0, 100, 10)
        
        self.checkpoint_dir = 'data'

        self.checkpoint_prefix_old = ('task_no_{}_bsize_{}_heterog_value_{}_'
                                  'temperature_{}_mode_{}_max_len_2_seed_{}').format(
            self.opts.task_no,
            self.opts.batch_size,
            self.opts.heterog_value,
            self.opts.temperature,
            self.opts.mode,
            self.opts.data_seed,
        )
        
        self.checkpoint_prefix = ('task_no_{}_bsize_{}_heterog_value_{}_sender_hidden_{}_'
                                  'n_agents_{}_n_distractors_{}_vocab_size_{}_embeddings_{}_'
                                  'temperature_{}_mode_{}_max_len_{}_lays_{}_seed_{}').format(
            self.opts.task_no,
            self.opts.batch_size,
            self.opts.heterog_value,
            self.opts.sender_hidden,
            self.opts.n_agents,
            self.opts.n_distractors,
            self.opts.vocab_size,
            self.opts.embeddings,
            self.opts.temperature,
            self.opts.mode,
            self.opts.max_len,
            self.opts.sender_layers,
            self.s_seed,
        )
        
        self.logger_file = ('logs_no_{}_bsize_{}_heterog_value_{}_sender_hidden_{}_'
                                  'n_agents_{}_n_distractors_{}_vocab_size_{}_embeddings_{}_'
                                  'temperature_{}_mode_{}_max_len_{}_seed_{}').format(
            self.opts.task_no,
            self.opts.batch_size,
            self.opts.heterog_value,
            self.opts.sender_hidden,
            self.opts.n_agents,
            self.opts.n_distractors,
            self.opts.vocab_size,
            self.opts.embeddings,
            self.opts.temperature,
            self.opts.mode,
            self.opts.max_len,
            self.opts.data_seed,
        )

    def eval(self):
        all_res = []
        all_comp = []
        for eval_step in self.eval_steps:
            filepath = f"{self.checkpoint_dir}/{self.checkpoint_prefix}_{eval_step}.tar"
            if self.check_path(filepath):
                analyser = self.get_checkpoint(filepath)
                results = self.eval_step(analyser, self.current_epoch, self.eval_data, self.inter_data, self.test_data, self.testf_data, self.write)
                comp = get_complexity(analyser.signals.tolist())
                results[f'comp'] = comp
                print(results)
                all_res.append(results)
                #self.save_in_stream(results, step=eval_step)
        return all_res
        
    def eval_direct(self, signals):
        analyser = Analyser(self.opts, self.game, self.eval_data)
        
        split_results = {}
        print("SIG ", len(signals))
        #analyser.get_interactions(my_data)
        
        #split_results[f'acc'] = analyser.get_accuracy(self.testf_data)
        #print("is ", analyser.get_accuracy(testf_data))
        #split_results[f'acc'] = analyser.interaction.aux['acc'].mean().item()
        #split_results[f'acc_or'] = analyser.interaction.aux['acc_or'].mean().item()
        #print((analyser.signals.tolist()))
        
        split_results.update( 
            analyser.full_prob_analysis(
                self.eval_data, 
                signals, 
                n_gram_size=1
            )
        )
        
        split_results[f'topsim'] = analyser.top_sim(
                signals, 
                self.eval_data
        )
        
        comp = get_complexity(signals)
        split_results[f'comp'] = comp
        
        print(split_results)

        return split_results

    def check_path(self, filepath):
        exist = path.exists(filepath)
        if not exist:
            print(f'not found: {filepath}')
        return exist

    def get_checkpoint(self, filepath):
        checkpoint = self.load_from_checkpoint(filepath)
        analyser = Analyser(self.opts, self.game, self.eval_data)
        return analyser

    '''
    def save_in_stream(self, results, step, commit=True):
        if commit:
            self.streamer.record(results, dtype='eval')
        else:
            self.streamer.add(results)
    '''
    def get_signals(self):
        return analyser.signals.tolist()

    def eval_step(self, analyser: Analyser, step: int, data: list, my_data: list, test_data: list, testf_data: list, write=True):
        print("===================================================")
        print(f'{datetime.now()}  Evaluating Epoch: {step}')
        print("===================================================")
        split_results = {}
        analyser.get_interactions(my_data)
        
        split_results[f'inf'] = analyser.get_accuracy(testf_data)
        split_results[f'acc'] = analyser.get_accuracy(test_data)
        #print("is ", analyser.get_accuracy(my_data))
        #split_results[f'acc'] = analyser.interaction.aux['acc'].mean().item()
        #split_results[f'acc_or'] = analyser.interaction.aux['acc_or'].mean().item()
        #print("SIG ", len(analyser.signals.tolist()))
        
        split_results.update( 
            analyser.full_prob_analysis(
                data, 
                analyser.signals.tolist(), 
                n_gram_size=1
            )
        )

        
        split_results[f'topsim'] = analyser.top_sim(
                analyser.signals.tolist(), 
                data
        )
        ''' 
        split_results[f'{split}_posdis'] = analyser.pos_dis(
                data,
                analyser.signals
        )
        '''
        
        if write:
            for measure in split_results:
                print(f"\t  - {measure}: {split_results[measure]}")
        
            filepath = f"{self.checkpoint_dir}/{self.logger_file}"
            with open(filepath, "a") as f:
                f.write(f'\n{datetime.now()}  Evaluating Epoch: {step}\n')
                for measure in split_results:
                    f.write(f"\t  - {measure}: {split_results[measure]}\n")


        return split_results
        

    def save_analyser(self, analyser, step):
        path = f'{self.save_prefix}_{step}.eval'
        torch.save(analyser, path)


    def load_from_checkpoint(self, path):
        """
        Loads the game, agents, and optimizer state from a file
        :param path: Path to the file
        """
        print(f"# loading trainer state from {path}")
        checkpoint = torch.load(path, map_location=torch.device('cpu')) 
    
        self.load(checkpoint)
    
    def load(self, checkpoint: Checkpoint):
        self.game.load_state_dict(checkpoint.model_state_dict)
        self.sender = self.game.sender
        self.receiver0 = self.game.receiver0
        self.receiver1 = self.game.receiver1
        self.receiver2 = self.game.receiver2
        self.current_epoch = checkpoint.epoch

