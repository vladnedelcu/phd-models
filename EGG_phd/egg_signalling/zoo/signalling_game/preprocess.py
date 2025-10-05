from io import open
import unicodedata
import string
import re
import random
import attr
import os
import json
from datetime import datetime

import itertools
from collections import defaultdict
from os.path import exists

#import dataloader
from egg.zoo.context_game2.features import TwoPredicatesLang

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import optim
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence


device = torch.device("cpu")


class Preprocesser():
    def __init__(self, perceptual_dimensions, add_EOS=False):
        
        self.perceptual_dimensions = perceptual_dimensions
        #self.name = str(perceptual_dimensions)
        #self.split = split
        self.EOS_Token = 1
        self.SOS_Token = 0

        self.add_EOS = add_EOS
        
        in_lang, out_lang, pairs = self.prepareData()
        self.input_lang = in_lang 
        self.output_lang = out_lang
        self.raw_data = pairs
        self.tensor_x, self.tensor_y = self.tensorsFromPair()
        
    def indexesFromSentence(self, lang, sentence):
        return [lang.word2index[word] for word in sentence.split(' ')]

    def tensorFromSentence(self, lang, sentence):
        indexes = self.indexesFromSentence(lang, sentence)
        if self.add_EOS:
            indexes.append(self.EOS_Token)
        return torch.tensor(indexes, dtype=torch.long, device=device).view(-1, 1)
    
    def get_data(self, x_data, y_data, bs=32):
        train_ds = Dataset(x_data, y_data)
        train_dl = DataLoader(train_ds, batch_size=bs)
        return train_dl

    def tensorsFromPair(self):
        tensor_x, tensor_y = [], []
        for pair in self.raw_data:
            tensor_x.append(self.tensorFromSentence(self.input_lang, pair[0]))
            tensor_y.append(self.tensorFromSentence(self.output_lang, pair[1]))

        return tensor_x, tensor_y

    def readLangs(self, lang1, lang2, reverse=False):
            
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))

        # Split every line into pairs and normalize
        pairs = [[str(i) + ' ' + str(j), str(i) + ' ' + str(j)] for (i,j) in all_meanings]

        #Lang = registry.lookup("preprocess_lang", self.args.dataset)

        # Reverse pairs, make Lang instances
        input_lang = TwoPredicatesLang(lang1)
        output_lang = TwoPredicatesLang(lang2)

        return input_lang, output_lang, pairs

    def prepareData(self, reverse=False):
        input_lang, output_lang, pairs = self.readLangs('source', 'target', reverse)
        print("Read %s sentence pairs" % len(pairs))
        for pair in pairs:
            input_lang.addSentence(pair[0])
            output_lang.addSentence(pair[1])

        input_lang.get_pos(input_lang.pos_words)
        output_lang.get_pos(output_lang.pos_words)

        print("Counted words:")
        print(input_lang.name, input_lang.n_words)
        print(output_lang.name, output_lang.n_words)
        return input_lang, output_lang, pairs
    
    def pad_collate(self, batch):
        (xx, yy) = zip(*batch)
        x_lens = [len(x) for x in xx]
        y_lens = [len(y) for y in yy]

        xx_pad = pad_sequence(xx, batch_first=True, padding_value=0)
        yy_pad = pad_sequence(yy, batch_first=True, padding_value=0)

        return xx_pad, yy_pad, x_lens, y_lens

    def save_preprocess(self):
        save_path = f'data/preprocess/'
        for section in [
                ('enc_preprocess', self.input_lang), 
                ('dec_preprocess', self.output_lang)
                ]:

            section_path = f"{save_path}/{section[0]}"
            os.makedirs(section_path, exist_ok= True)
            print("here")
            
            lang_dict = section[1].to_dict()
            with open(f"{section_path}/lang.json", "w") as outfile:
                json.dump(lang_dict, outfile, indent=4)

            with open(f"{section_path}/data.json", "w") as outfile:
                for sentence in section[1].sentences:
                    json.dump(sentence, outfile)
                    outfile.write('\n')


    
    def __len__(self):
        return len(self.raw_data)
    
    def __getitem__(self, idx):
        return self.tensor_x[idx], self.tensor_y[idx]
    
    def get_packed_loader(self, shuffle=True, bs=32):
        return DataLoader(self, batch_size=bs, collate_fn=self.pad_collate, shuffle=shuffle)

    
