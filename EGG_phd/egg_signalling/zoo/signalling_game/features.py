# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import itertools
from itertools import permutations
from itertools import combinations
from itertools import product
import attr
import os
import pathlib
import random
from functools import reduce

import numpy as np
import copy
import torch
from torch.utils import data

import json

from collections import defaultdict

from egg.zoo.context_game2.util import compute_binomial

class Graph:

    def __init__(self, vertices, pos_meanings, random_state):
        self.V = vertices
        self.possible_meanings = pos_meanings
        self.graph = [[0 for column in range(vertices)]
                    for row in range(vertices)]
        self.random_state = random_state

    def add_edge(self, v, w):
        self.graph[v][w] = 1
        # Note: the graph is undirected
        self.graph[w][v] = 1
        return True

    def get_edges(self):
        ctxts = []
        for i in range(self.V):
            for j in range(self.V):
                if self.graph[i][j] == 1 and i < j:
                    ctxts.append([self.possible_meanings[i], self.possible_meanings[j]])
        return ctxts

    def print_graph(self):
        for i in range(len(self.graph)):
            print(self.graph[i])
        print()

    def mutate_asymmetric(self, order):
        for i in range(order):
            v = self.random_state.randint(0, high=self.V - 1)
            w = self.random_state.randint(0, high=self.V - 1)
            while w == v:
                w = self.random_state.randint(0, high=self.V - 1)
            if self.graph[v][w] == 1:
                self.graph[v][w] = 0
                self.graph[w][v] = 0
            else:
                self.graph[v][w] = 1
                self.graph[w][v] = 1
        return True

    def mutate_symmetric(self, order):
        balance = 0
        for i in range(order):
            v = self.random_state.randint(0, high=self.V - 1)
            w = self.random_state.randint(0, high=self.V - 1)
            while w == v or (balance >= 1 and self.graph[v][w] == 1) or (balance <= -1 and self.graph[v][w] == 0):
                v = self.random_state.randint(0, high=self.V - 1)
                w = self.random_state.randint(0, high=self.V - 1)
            if self.graph[v][w] == 1:
                self.graph[v][w] = 0
                self.graph[w][v] = 0
                balance += 1
            else:
                self.graph[v][w] = 1
                self.graph[w][v] = 1
                balance -= 1
        return True


    # A utility function to check if the current color assignment is safe for vertex v
    def is_safe(self, v, colour, c):
        for i in range(self.V):
            if self.graph[v][i] == 1 and colour[i] == c:
                return False
        return True

    def is_isolated(self, v):
        for i in range(self.V):
            if self.graph[v][i] == 1:
                return False
        return True

    # A recursive utility function to solve m coloring problem
    def graph_colour_util(self, m, colour, v):
        if v == self.V:
            return True

        for c in range(1, m + 1):
            if self.is_safe(v, colour, c) == True:
                if not self.is_isolated(v):
                    colour[v] = c
                if self.graph_colour_util(m, colour, v + 1) == True:
                    return True
                colour[v] = 0

    def graph_colouring(self, m):
        colour = [0] * self.V
        if self.graph_colour_util(m, colour, 0) == None:
            #print("Solution does not exist")
            return False

        #print("Following are the assigned colours:")
        #for c in colour:
        #    print(c, end=' ')
        #print()
        return colour

    def min_colouring(self):
        i = 1
        while True:
            colours = self.graph_colouring(i)
            if colours:
                return colours
            i += 1

    def ideal_language(self, colours):
        lang = []
        for signal in range(4):
            word = []
            for meaning in range(len(self.possible_meanings)):
                if meaning < len(colours) and signal + 1 == colours[meaning]:
                    word.append(1)
                else:
                    word.append(0)
            lang.append(word)
        true_lang = []
        for word in lang:
            true_word = []
            for value in word:
                true_word.append(value/max(1,sum(word)))
            true_lang.append(true_word)
        return true_lang

class VectorsLoader:
    def __init__(
        self,
        perceptual_dimensions=[4, 4, 4, 4, 4],
        n_distractors=1,
        batch_size=32,
        train_samples=80,
        validation_samples=15,
        test_samples=5,
        n_agents=1,
        task_no=0,
        shuffle_train_data=False,
        dump_data_folder=None,
        load_data_path=None,
        seed=None,
        heterog_value=0,
        mode='ffw',
        embeddings='1h',
    ):

        self.perceptual_dimensions = perceptual_dimensions
        self._n_features = len(self.perceptual_dimensions)
        self.n_distractors = n_distractors
        self.n_agents = n_agents
        self.task_no = task_no
        self.heterog_value = heterog_value
        self.mode = mode
        self.factor = 1
        self.embeddings = embeddings

        self.batch_size = batch_size
        self.train_samples = train_samples
        self.validation_samples = validation_samples
        self.test_samples = test_samples

        self.shuffle_train_data = shuffle_train_data

        self.load_data_path = load_data_path

        self.dump_data_folder = (
            pathlib.Path(dump_data_folder) if dump_data_folder is not None else None
        )

        seed = seed if seed else np.random.randint(0, 2 ** 31)
        self.random_state = np.random.RandomState(seed)
        self.v_matx = self.inputs_from_features(self.perceptual_dimensions, self.perceptual_dimensions, chunk=1, mode=0)
        self.s_matx = self.inputs_from_features(self.perceptual_dimensions, self.perceptual_dimensions, chunk=1, mode=1)
        self.r_matx = [torch.randn(dim).tolist() for dim in self.perceptual_dimensions]
        #self.v_matx = self.inputs_from_features(self.perceptual_dimensions, 
        #    (self.perceptual_dimensions[0]*2, self.perceptual_dimensions[1]*2), chunk=2)
        print(self.v_matx)

    @property
    def n_features(self):
        return self._n_features

    @n_features.setter
    def n_features(self, n_features):
        self._n_features = n_features

    def upd_cl_options(self, opts):
        opts.perceptual_dimensions = self.perceptual_dimensions
        opts.train_samples = self.train_samples
        opts.validation_samples = self.validation_samples
        opts.test_samples = self.test_samples
        opts.n_distractors = self.n_distractors

    def load_data(self, data_file):
        data = np.load(data_file)
        train, train_labels = data["train"], data["train_labels"]
        valid, valid_labels = data["valid"], data["valid_labels"]
        test, test_labels = data["test"], data["test_labels"]

        # train valid and test are of shape b_size X n_distractors+1 X n_features
        self.train_samples = train.shape[0]
        self.validation_samples = valid.shape[0]
        self.test_samples = test.shape[0]

        self.n_distractors = train.shape[1] - 1
        self.perceptual_dimensions = [-1] * train.shape[-1]
        self._n_features = len(self.perceptual_dimensions)

        return (train, train_labels), (valid, valid_labels), (test, test_labels)
    
    def _fill_split(self, all_vectors, n_samples, tuple_dict):
        split_list = []
        len_all_vectors = len(all_vectors)
        tuple_dim = self.n_distractors + 1
        done = 0
        while done < n_samples:
            candidates_tuple = self.random_state.choice(
                len_all_vectors, replace=False, size=tuple_dim
            )
            key = ""
            for vector_idx in candidates_tuple:
                key += f"{str(vector_idx)}-"
            key = key[:-1]
            if key not in tuple_dict:
                tuple_dict[key] = True
                possible_batch = all_vectors[candidates_tuple]
                split_list.append(possible_batch)
                done += 1
            else:
                continue

        target_idxs = self.random_state.choice(self.n_distractors + 1, n_samples)
        agent_no = self.random_state.choice(3, n_samples)

        return (np.array(split_list), target_idxs, np.array([None] * n_samples), agent_no), tuple_dict
    
    def _fill_split_ctx(self, all_vectors, n_samples, tuple_dict):
        split_list = []
        len_all_vectors = len(all_vectors)
        done = 0
        while done < n_samples:
            candidates_tuple = self.random_state.choice(
                len_all_vectors, replace=False
            )
            key = str(all_vectors[candidates_tuple])
            if True:
                tuple_dict[key] = True
                possible_batch = all_vectors[candidates_tuple]
                split_list.append(possible_batch)
                done += 1
            else:
                continue

        target_idxs = self.random_state.choice(self.n_distractors + 1, n_samples)
        split_point = int(n_samples / self.n_agents)
        agent_no = []
        for agent_idx in range(self.n_agents):
            agent_no.extend([agent_idx] * split_point)

        return (np.array(split_list), target_idxs, np.array([None] * n_samples), np.array(agent_no)), tuple_dict
    
    def _fill_split_ctx_determ(self, all_vectors, n_samples, start_point):
        split_list = []
        final_targets, final_splits, final_agents = [], [], []
        len_all_vectors = len(all_vectors)
        split_point = int(len_all_vectors / self.n_agents)
        print("splitting at ", split_point)
        needed_agent = int(n_samples / self.n_agents)
        count = 0
        count2 = self.n_agents - 1
        for count in range(self.n_agents):
            for done in range(count * split_point + start_point, count * split_point + start_point + needed_agent):
                split_list.append(all_vectors[done])

        target_idxs = self.random_state.choice(self.n_distractors + 1, n_samples)
        agent_no = []
        for agent_idx in range(self.n_agents):
            agent_no.extend([agent_idx] * needed_agent)
            
        for curr in range(needed_agent//self.batch_size):
            for idx in range(curr*self.batch_size, len(split_list), needed_agent):
                for jdx in range(idx, idx+self.batch_size):
                    final_splits.append(split_list[jdx])
                    final_targets.append(target_idxs[jdx])
                    final_agents.append(agent_no[jdx]) 

        print("other lengths ", len(agent_no), len(split_list), len(target_idxs), n_samples)
        
        return (np.array(final_splits), np.array(final_targets), np.array([None] * n_samples), np.array(final_agents))
        #return (np.array(split_list), target_idxs, np.array([None] * n_samples), np.array(agent_no))
        
    def _fill_split_ctx_determ_div(self, all_vectors, n_samples, start_point):
        split_list = []
        div_splits = []
        len_all_vectors = len(all_vectors)
        split_point = int(len_all_vectors / self.n_agents)
        print("splitting at ", split_point)
        needed_agent = int(n_samples / self.n_agents)
        count = 0
        all_splits = []
        all_targets = []
        all_agents = []
        final_splits = []
        final_targets = []
        final_agents = []
        for count in range(self.n_agents):
            split_list = []
            for done in range(count * split_point + start_point, count * split_point + start_point + needed_agent):
                split_list.append(all_vectors[done])

            target_idxs = self.random_state.choice(self.n_distractors + 1, needed_agent)
            all_splits.extend(split_list)
            print(len(split_list))
            all_targets.extend(target_idxs)
            #target_idxs = [0] * needed_agent
            agent_no = [count] * needed_agent
            all_agents.extend(agent_no)
            div_splits.append((np.array(split_list), target_idxs, np.array([None] * needed_agent), np.array(agent_no)))
            print("other lengths ", (len(target_idxs), len(split_list), len(agent_no)))

        for curr in range(needed_agent//self.batch_size):
            for idx in range(curr*self.batch_size, len(all_splits), needed_agent):
                for jdx in range(idx, idx+self.batch_size):
                    final_splits.append(all_splits[jdx])
                    final_targets.append(all_targets[jdx])
                    final_agents.append(all_agents[jdx])   
        final_needs = [None] * needed_agent * self.n_agents 
        print(len(final_needs))  
        jnt_splits = [(np.array(final_splits), np.array(final_targets), np.array(final_needs), np.array(final_agents))]
        print(len(final_splits))
        #print(final_agents)
        #print(np.array(split_list))
        return jnt_splits
        #return div_splits
    
    def _fill_quary_gs(self):
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        split_list = []
        target_idxs = []
        for _ in range(25):
            for i in range(len(all_meanings)):
                split_list.append(all_meanings)
                target_idxs.append(i)
        return (np.array(split_list), np.array(target_idxs), np.array([None] * 25 * len(all_meanings)),
                np.array([2] * 25 * len(all_meanings)))
    
    def _fill_quary_sym(self):
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        v_dict = np.eye(self.perceptual_dimensions[0])
        sample_list = []
        for value in all_meanings:
            sample = [v_dict[v-1] for v in value]
            sample = np.concatenate(sample, axis=0)
            sample_list.append(sample)
        split_list = []
        target_idxs = []
        for _ in range(25):
            for i in range(len(all_meanings)):
                #split_list.append(all_meanings)
                split_list.append(sample_list)
                target_idxs.append(i)
        return (np.array(split_list), np.array(target_idxs), np.array([None] * 25 * len(all_meanings)),
                np.array([None] * 25 * len(all_meanings)))
                
    def _fill_quary_otp(self):
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        sample_list = []
        split_list = []
        target_idxs = []
        for ct in range(25):
            for i in range(len(all_meanings)):
                sample_list = []
                value = all_meanings[i]
                sample = np.outer(self.v_matx[0][value[0]-1], self.v_matx[1][value[1]-1])
                sample1 = np.outer(self.v_matx[0][value[0]-1], self.r_matx[0])
                sample2 = np.outer(self.v_matx[1][value[1]-1], self.r_matx[1])
                #sample = np.add(sample1, sample2)
                sample = np.concatenate(sample, axis=0)
                sample_list.append(sample)
                to_look = list(range(i)) + list(range(i + 1, len(all_meanings) - 1))
                sampl_meanings = random.sample(to_look, k=10)
                #print(sampl_meanings)
                for value_i in sampl_meanings:
                    value = all_meanings[value_i]
                    sample = np.outer(self.v_matx[0][value[0]-1], self.v_matx[1][value[1]-1])
                    sample1 = np.outer(self.v_matx[0][value[0]-1], self.r_matx[0])
                    sample2 = np.outer(self.v_matx[1][value[1]-1], self.r_matx[1])
                    #sample = np.add(sample1, sample2)
                    sample = np.concatenate(sample, axis=0)
                    sample_list.append(sample)
                target_idxs.append(0)
                split_list.append(sample_list)
            #print("finished ", ct)
        
        return (np.array(split_list), np.array(target_idxs), np.array([None] * 25 * len(all_meanings)),
                np.array([None] * 25 * len(all_meanings)))
                
    def _fill_quary_gs_cmp(self, count):
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        print("ALL: ",len(all_meanings))
        v_dict = np.eye(self.perceptual_dimensions[0])
        sample_list = []
        split_list = []
        target_idxs = []
        #count = 25
        #count = 1
        for _ in range(count):
            for i in range(len(all_meanings)):
                sample_list = []
                value = all_meanings[i]
                #sample = np.outer(self.s_matx[0][value[0]-1], self.s_matx[1][value[1]-1])
                sample = [v_dict[v-1] for v in value]
                #sample = [v_dict[value[0]-1], v_dict[self.perceptual_dimensions[0]+value[1]-1]]
                #sample = np.outer(v_dict[value[0]-1], v_dict[value[1]-1])
                sample = np.concatenate(sample, axis=0)
                #sample = np.sum(sample, axis=0)
                sample_list.append(sample)
                to_look = list(range(i)) + list(range(i + 1, len(all_meanings) - 1))
                sampl_meanings = random.sample(to_look, k=10)
                for value_i in sampl_meanings:
                    value = all_meanings[value_i]
                    #sample = np.outer(self.s_matx[0][value[0]-1], self.s_matx[1][value[1]-1])
                    sample = [v_dict[v-1] for v in value]
                    #sample = [v_dict[value[0]-1], v_dict[self.perceptual_dimensions[0]+value[1]-1]]
                    #sample = np.outer(v_dict[value[0]-1], v_dict[value[1]-1])
                    sample = np.concatenate(sample, axis=0)
                    #sample = np.sum(sample, axis=0)
                    sample_list.append(sample)
                target_idxs.append(0)
                split_list.append(sample_list)
        
        return (np.array(split_list), np.array(target_idxs), np.array([None] * count * len(all_meanings)),
                np.array([1] * count * len(all_meanings)))
    
    def generate_pseudorandom_contexts(self, partner, nr, diff, possible_meanings):
        #others.append(list(partner))
        others = []
        for i in range(nr):
            g = Graph(len(possible_meanings), possible_meanings, self.random_state)
            for context in partner:
                g.add_edge(possible_meanings.index(tuple(context[0])), possible_meanings.index(tuple(context[1])))

            g.mutate_symmetric(diff)
            next_partner = np.array(g.get_edges())
            self.random_state.shuffle(next_partner)
            others.append(next_partner)
        self.random_state.shuffle(partner)
        for other in others:
            partner = np.concatenate((partner, other), axis=0)
        return partner
    
    def duplicate_contexts(self, partner, nr, possible_meanings):
        #others.append(list(partner))
        others = []
        for i in range(nr):
            next_partner = np.array(partner)
            self.random_state.shuffle(next_partner)
            others.append(next_partner)
        self.random_state.shuffle(partner)
        for other in others:
            partner = np.concatenate((partner, other), axis=0)
        return partner
        
    def population_fractions(self, mode, no_agents, possible_meanings):
        #others.append(list(partner))
        others = []
        old_len = 0
        for i in range(no_agents):
            if self.heterog_value == 0:
                new_partner_ag, new_partner_oh, some_len = self.generate_contexts_by_meanings_discont(no_agents, point1=0.3, point2=0.5)
            elif self.heterog_value == 1:
                if i%2==0:
                    new_partner_ag, new_partner_oh, some_len = self.generate_contexts_by_meanings_discont(no_agents, point1=0.3, point2=0.5)
                else:
                    new_partner_ag, new_partner_oh, some_len = self.generate_contexts_by_meanings_discont(no_agents, point1=0.5, point2=0.7)
            else:
                new_partner_ag, new_partner_oh, some_len = self.generate_contexts_by_meanings_discont(no_agents, point1=0.3, point2=0.7)
            assert (
                old_len == 0 or old_len == some_len
            ), f"Data not equally divided between agents"
            old_len = some_len
            if mode != 'sym':
                next_partner = np.array(new_partner_ag)
            else:
                next_partner = np.array(new_partner_oh)
            self.random_state.shuffle(next_partner)
            others.append(next_partner)
        partner = np.array(others[0])
        for other in others[1:]:
            partner = np.concatenate((partner, other), axis=0)
        return partner, no_agents * some_len
        
    def population_dimensions(self, mode, no_agents, possible_meanings, h):
        #others.append(list(partner))
        others = []
        old_len = 0
        for i in range(no_agents):
            if h == 0:
                new_partner_ag, new_partner_oh, some_len = self.generate_contexts_by_dimension(0)
            elif h == 1:
                if i%2==0:
                    new_partner_ag, new_partner_oh, some_len = self.generate_contexts_by_dimension(0)
                else:
                    new_partner_ag, new_partner_oh, some_len = self.generate_contexts_by_dimension(1)
            else:
                new_partner_ag, new_partner_oh, some_len = self.generate_contexts_by_dimension(-1)

            assert (
                old_len == 0 or old_len == some_len
            ), f"Data not equally divided between agents"
            old_len = some_len
            if mode != 'sym' and self.embeddings != '1h':
                next_partner = np.array(new_partner_ag)
            else:
                next_partner = np.array(new_partner_oh)
            self.random_state.shuffle(next_partner)
            others.append(next_partner)
        partner = np.array(others[0])
        for other in others[1:]:
            partner = np.concatenate((partner, other), axis=0)
        return partner, no_agents * some_len

    def generate_quads(self, no_quads, no_groups, size, weight,old_v=True):
        mat_rep = []
        ct = 0
        for i in range(no_quads[0]):
            line_rep = []
            for j in range(no_quads[1]):
                line_rep.append(ct)
                ct += 1
            mat_rep.append(line_rep)
        neighs = {}
        for i in range(no_quads[0]):
            for j in range(no_quads[1]):
                my_neighs = []
                if i != 0:
                    my_neighs.append(mat_rep[i-1][j])
                if j != 0:
                    my_neighs.append(mat_rep[i][j-1])
                if i != no_quads[0] - 1:
                    my_neighs.append(mat_rep[i+1][j])
                if j != no_quads[0] - 1:
                    my_neighs.append(mat_rep[i][j+1])
                neighs[mat_rep[i][j]] = my_neighs
        marked = []
        groups = []
        for i in range(no_groups):
            ps = []
            for j in range(no_quads[0]*no_quads[1]):
                if j in marked:
                    ps.append(0)
                else:
                    ps.append(1/(no_quads[0]*no_quads[1] - len(set(marked))))
            group = [self.random_state.choice(no_quads[0]*no_quads[1], 1, p=ps)[0]]
            marked.append(group[0])
            ps = []
            for j in range(no_quads[0]*no_quads[1]):
                if j in marked:
                    ps.append(0)
                elif j in neighs[group[0]]:
                    ps.append(weight)
                else:
                    ps.append(1)
            my_sum = sum(ps)
            for j in range(no_quads[0]*no_quads[1]):
                ps[j] /= my_sum
            group.extend(self.random_state.choice(no_quads[0]*no_quads[1], size-1, p=ps, replace=False))
            marked.extend(group)
            groups.append([g + 1 for g in group])
        if not old_v:
            for j in range(no_quads[0]*no_quads[1]):
                if j not in marked:
                    groups.append([j+1]) 
        return groups

    def population_quads(self, mode, no_agents, possible_meanings):
        #others.append(list(partner))
        others = []
        old_len = 0
        quads_agents = []
        for i in range(no_agents):
            quads_agents.append(self.generate_quads((4,4), 6, 2, 1))
            #quads_agents.append(self.generate_quads((4,4), 2, 8, 1))
            #quads_agents.append(self.generate_quads((10,10), 50, 2, 1))
        print(quads_agents)
        # if each agent gets different v_matx then why is performance so high?
        for i in range(no_agents):
            if self.heterog_value == 0:
                new_partner_ag, new_partner_oh, new_partner_op, some_len = self.generate_contexts_by_quadrant(dist=3, 
                    quads=[[1],[2],[3],[9],[10],[13],[14],[15],[18],[19],[20],[23],[24],[25]])
            elif self.heterog_value == 1:
                if i%2==0:
                    new_partner_ag, new_partner_oh, new_partner_op, some_len = self.generate_contexts_by_quadrant(dist=3, 
                        quads=[[1],[2],[3],[9],[10],[13],[14],[15],[18],[19],[20],[23],[24],[25]])
                        #quads=[1,2,3,9,10,13,14,15,18,19,20,23,24,25])
                else:
                    new_partner_ag, new_partner_oh, new_partner_op, some_len = self.generate_contexts_by_quadrant(dist=3, 
                        quads=[[1],[2],[4],[5],[6],[7],[8],[12],[13],[16],[17],[18],[22],[23]])
                        #quads=[1,2,3,9,10,13,14,15,18,19,20,23,24,25])
            elif self.heterog_value == 2:
                quad_gen = quads_agents[0]
                #quad_gen = [[1,3],[2,4],[9,11],[10,12],[6],[7],[13],[16]]
                new_partner_ag, new_partner_oh, new_partner_op, some_len = self.generate_contexts_by_quadrant(dist=4, #4? 
                    quads=quad_gen)
            elif self.heterog_value == 3:
                quad_gen = quads_agents[i]
                if i%2==0:
                    #quad_gen = [[1,2],[3,4],[9,10],[11,12],[5],[8],[14],[15]]
                    new_partner_ag, new_partner_oh, new_partner_op, some_len = self.generate_contexts_by_quadrant(dist=4, 
                        quads=quad_gen)
                        #quads=[1,2,3,9,10,13,14,15,18,19,20,23,24,25])
                else:
                    #quad_gen = [[1,3],[2,4],[9,11],[10,12],[6],[7],[13],[16]]
                    new_partner_ag, new_partner_oh, new_partner_op, some_len = self.generate_contexts_by_quadrant(dist=4, 
                        quads=quad_gen)
                        #quads=[1,2,3,9,10,13,14,15,18,19,20,23,24,25])
            else:
                new_partner_ag, new_partner_oh, new_partner_op, some_len = self.generate_contexts_by_quadrant(dist=3, 
                        quads=[1,2,3,4,5,6,7,8,9,10,12,13,14,15,16,17,18,19,20,22,23,24,25])

            if mode != 'sym' and mode != 'otp' and mode != 'otp_rf':
                next_partner = np.array(new_partner_ag)
            elif mode == 'sym':
                next_partner = np.array(new_partner_oh)
            else:
                next_partner = np.array(new_partner_op)
            assert (
                old_len == 0 or old_len == some_len
            ), f"Data not equally divided between agents"
            old_len = some_len
            #if mode != 'sym':
            #    next_partner = np.array(new_partner_ag)
            #else:
            #    next_partner = np.array(new_partner_oh)
            self.random_state.shuffle(next_partner)
            others.append(next_partner)
        partner = np.array(others[0])
        for other in others[1:]:
            partner = np.concatenate((partner, other), axis=0)
        return partner, no_agents * some_len


    def generate_contexts_by_meanings_discont(self, no_agents, point1=0.33, point2=0.5):
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        meanings_g1 = all_meanings[:int(point1*len(all_meanings))]
        meanings_g2 = all_meanings[int(point2*len(all_meanings)):]
        #all_poss = list(itertools.combinations(all_meanings, self.n_distractors + 1))
        #len_poss = int((0.3*len(all_poss)) // (self.batch_size * no_agents)) * self.batch_size * no_agents
        select_ctxts = list(itertools.combinations(meanings_g1, self.n_distractors + 1)) + list(
            itertools.combinations(meanings_g2, self.n_distractors + 1))
        len_poss = int(len(select_ctxts) // (self.batch_size)) * self.batch_size
        print("Here are, ", len(select_ctxts))
        v_dict = np.eye(self.perceptual_dimensions[0])
        sample_matrix = []
        for this_pair in select_ctxts:
            sample_list = []
            for value in this_pair:
                sample = [v_dict[v-1] for v in value]
                sample = np.concatenate(sample, axis=0)
                sample_list.append(sample)
            sample_matrix.append(sample_list)
        print("length is ",len(select_ctxts), len(sample_matrix))
        #indxs_select = list(self.random_state.choice(len(select_ctxts), size=len_poss//no_agents, replace=False))
        indxs_select = list(self.random_state.choice(len(select_ctxts), size=len_poss, replace=False))
        return np.array(select_ctxts)[indxs_select], np.array(sample_matrix)[indxs_select], len_poss
        
        
    def generate_contexts_by_meanings_cont(self, no_agents):
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        all_poss = list(itertools.combinations(all_meanings, self.n_distractors + 1))
        len_poss = int(len(all_poss) // (self.batch_size * no_agents)) * self.batch_size * no_agents
        select_ctxts = list(itertools.combinations(all_meanings, self.n_distractors + 1))
        v_dict = np.eye(self.perceptual_dimensions[0])
        sample_matrix = []
        for this_pair in select_ctxts:
            sample_list = []
            for value in this_pair:
                sample = [v_dict[v-1] for v in value]
                sample = np.concatenate(sample, axis=0)
                sample_list.append(sample)
            sample_matrix.append(sample_list)
        print("length is ",len(select_ctxts), len(sample_matrix), len(all_poss), len_poss)
        indxs_select = list(self.random_state.choice(len(select_ctxts), size=len_poss//no_agents, replace=False))
        return np.array(select_ctxts)[indxs_select], np.array(sample_matrix)[indxs_select], len_poss

    def generate_contexts_by_dimension(self, dimension=-1):
        all_contexts = []
        dim_contexts = []
        sample_matrix = []
        all_matrix = []
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        #all_meanings = list(itertools.product(*list_of_dims))
        #print(all_meanings)
        for fixed_dim in range(len(list_of_dims)):
            fixed_dim_v = list_of_dims[fixed_dim]
            contexts_dim = []
            sample_submatrix = []
            for fixed_elem in range(len(fixed_dim_v)):
                fixed_elem_v = fixed_dim_v[fixed_elem]
                list_to_comb = list_of_dims[0:fixed_dim] + [[fixed_elem_v]] + list_of_dims[fixed_dim+1:]
                #print(list_to_comb)
                meanings_list = list(itertools.product(*list_to_comb))
                limit_pairs = int(len(list(itertools.combinations(meanings_list, 2))) * self.factor*2)
                these_pairs = list(itertools.combinations(meanings_list, self.n_distractors + 1))
                #print(fixed_elem_v)
                if len(these_pairs) > limit_pairs:
                    self.random_state.shuffle(these_pairs)
                    these_pairs = these_pairs[:limit_pairs]
                    #print(these_pairs[:3])
                    #return
                
                v_dict = np.eye(self.perceptual_dimensions[0])
                
                for this_pair in these_pairs:
                    sample_list = []
                    for value in this_pair:
                        #sample = [v_dict[value[0]-1], v_dict[self.perceptual_dimensions[0]+value[1]-1]]
                        sample = [v_dict[v-1] for v in value]
                        sample = np.concatenate(sample, axis=0)
                        sample_list.append(sample)
                    sample_submatrix.append(sample_list)
                    
                for this_pair in these_pairs:
                    #if fixed_dim == 0:
                    #    print(this_pair)
                    sample_outer = []
                    for value in this_pair:
                        if len(value) > 3:
                            raise NotImplementedError(f"Objects have more than three features")
                        elif len(value) == 2:
                            sample = np.outer(self.s_matx[0][value[0]-1], self.s_matx[1][value[1]-1])
                            #sample = np.outer(v_dict[value[0]-1], v_dict[value[1]-1])
                            sample = np.concatenate(sample, axis=0)
                            #sample = np.sum(sample, axis=0)
                        elif len(value) == 3:
                            sample = np.outer(self.s_matx[0][value[0]-1], self.s_matx[1][value[1]-1])
                            #sample = np.outer(v_dict[value[0]-1], v_dict[value[1]-1])
                            sample = np.sum(sample, axis=0)
                            sample = np.outer(sample, self.s_matx[2][value[2]-1])
                            #sample = np.outer(sample, v_dict[value[2]-1])
                            sample = np.sum(sample, axis=0)
                        #print(sample)
                        sample_outer.append(sample)
                    contexts_dim.append(sample_outer)

                #contexts_dim.extend(these_pairs) <- uncomment for simple
            all_contexts.extend(contexts_dim)
            dim_contexts.append(contexts_dim)
            all_matrix.extend(sample_submatrix)
            sample_matrix.append(sample_submatrix)
        #print(sample_matrix[0][0],dim_contexts[0][0])
        print("what i want: ",len(sample_matrix[dimension]), len(dim_contexts[dimension]))

        if dimension > -1:
            #len_poss = int(len(dim_contexts[dimension]) // (self.batch_size * self.n_agents)) * self.batch_size * self.n_agents
            len_poss = int(len(dim_contexts[dimension]) // (self.batch_size)) * self.batch_size
            return np.array(dim_contexts[dimension][:len_poss]), np.array(sample_matrix[dimension][:len_poss]), len_poss
        len_poss = int(len(all_contexts) // (self.batch_size)) * self.batch_size
        return np.array(all_contexts[:len_poss]), np.array(all_matrix[:len_poss]), len_poss

    def define_points_eqd(self, num_x):
        return list(map(lambda a: tuple(a), np.mgrid[0:num_x[0]:1, 0:num_x[1]:1].reshape(2,-1).T))

    def distance_mht(self, p1, p2, w):
        dist = 0
        for i in range(len(p1)):
            if dist == 0:
                dist = w[i] * abs(p1[i] - p2[i])
            else:
                dist = max(dist,w[i] * abs(p1[i] - p2[i]))
        return (dist)

    def distance_ecl(self, p1, p2, w):
        dist = 0
        for i in range(len(p1)):
            dist += w[i] * (p1[i] - p2[i]) * (p1[i] - p2[i])
        return sqrt(dist)

    def similarity(self, p1, p2, w, c):
        return self.distance_mht(p1, p2, w)

    def compute_similarity_matrix(self, p_list, c):
        sim_mat = {}
        for p1 in p_list:
            sim_lin = []
            for p2 in p_list:
                sim_lin.append((p2, self.similarity(p1, p2, [1,1], c)))
            sim_mat[p1] = sim_lin
        return sim_mat

    def get_quads_divisions(self, size, dist):
        eqd = self.define_points_eqd(size)
        mat = self.compute_similarity_matrix(eqd,1)
        a = np.zeros(size)
        new_no = 1
        to_check = []
        counter = -1
        for (point,_) in np.ndenumerate(a):
            counter += 1
            sett = False
            for check in to_check:
                if mat[check][counter][1] <= dist and not sett:
                    a[point] = a[check]
                    sett = True
            if not sett:
                a[point] = new_no
                to_check.append(point)
                new_no += 1
        quads = {}
        for (point,score) in np.ndenumerate(a):
            if score not in quads:
                quads[score] = [point]
            else:
                quads[score].append(point)
        return quads, a
        
    def inputs_from_features(self, dimensions, elements, chunk=1, mode=0):
        inputs_all = []
        for i in range(len(elements)):
            element = elements[i]
            inputs_one = [torch.randn(element).tolist()]
            while len(inputs_one) < dimensions[i]:
                if mode == 0:
                    inputs_one_cp = copy.deepcopy(inputs_one[-1])
                    for c in range(chunk):
                        index = self.random_state.randint(0, element - 1)
                        index = chunk * (len(inputs_one) - 1) + c
                        inputs_one_cp[index] = torch.randn(1)[0].tolist()
                else:
                    inputs_one_cp = [torch.randn(element).tolist()]
                inputs_one.append(inputs_one_cp)
            inputs_all.append(inputs_one)
        return inputs_all
    

    def generate_contexts_by_quadrant_rand(self, dist=4, quads=[1,2,3,4], numb=30000, how_m=1000, exhaustive=False):
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        select_ctxts = []
        sample_matrix = []
        quads = np.array(quads, dtype=object)
        quad_split, quad_mat = self.get_quads_divisions(self.perceptual_dimensions, dist)
        while len(select_ctxts) < numb:
            #print(len(select_ctxts))
            quads_sel_i = self.random_state.choice(range(len(quads)), self.n_distractors + 1, replace=False)
            quads_sel = quads[quads_sel_i]
            quads_i = [[y for x in [quad_split[z] for z in quad_sel] for y in x] for quad_sel in quads_sel]
            if exhaustive:
                these_quads = np.array(list(itertools.product(*quads_i)))
                select_quads = np.array(self.random_state.choice(len((these_quads)), how_m, replace=False))
                select_ctxts.extend(list(these_quads[select_quads]))
            else:
                this_elem = []
                for quad_i in quads_i:
                   this_pos = self.random_state.choice(len(quad_i))
                   this_elem.append(quad_i[this_pos])
                select_ctxts.append(list(this_elem))
        print("sunt ", len(select_ctxts))
        #print(sorted(select_ctxts, key=lambda tup: tup[0]))
        v_dict = np.eye(self.perceptual_dimensions[0])
        #self.v_matx=self.inputs_from_features(self.perceptual_dimensions, self.perceptual_dimensions, chunk=1)
        np.set_printoptions(linewidth=np.inf)
        sample_matrix = []
        for this_pair in select_ctxts:
            sample_list = []
            for value in this_pair:
                sample = [v_dict[v-1] for v in value]
                sample = np.concatenate(sample, axis=0)
                sample_list.append(sample)
            sample_matrix.append(sample_list)
           
        sample_outerm = [] 
        for this_pair in select_ctxts:
            sample_outer = []
            for value in this_pair:
                if len(value) > 2:
                    raise NotImplementedError(f"Objects have more than two features")
                #sample = np.outer(self.v_matx[0][value[0]-1], self.v_matx[1][value[1]-1])
                sample1 = np.outer(self.v_matx[0][value[0]-1], self.r_matx[0])
                sample2 = np.outer(self.v_matx[1][value[1]-1], self.r_matx[1])
                sample = np.add(sample1, sample2)
                sample = np.concatenate(sample, axis=0)
                sample_outer.append(sample)
            sample_outerm.append(sample_outer)

        len_poss = int(len(select_ctxts) // (self.batch_size)) * self.batch_size
        print("length is ",len(select_ctxts), len(sample_matrix), len_poss)
        return np.array(select_ctxts[:len_poss]), np.array(sample_matrix[:len_poss]), np.array(sample_outerm[:len_poss]), len_poss

    def generate_contexts_by_quadrant(self, dist=4, quads=[1,2,3,4]): # [1] [2,3] [4,5]
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        select_ctxts = []
        sample_matrix = []
        quad_split, quad_mat = self.get_quads_divisions(self.perceptual_dimensions, dist)
        #print(quad_split)
        for i in range(len(quads)):
            quads_i = [y for x in [quad_split[z] for z in quads[i]] for y in x]
            #print("q ",quads[i])
            #print((quads_i))
            #contexts_level = []
            for j in range(i+1, len(quads)):
                quads_j = [y for x in [quad_split[z] for z in quads[j]] for y in x]
                if self.n_distractors == 1:
                    these_quads = list(itertools.product(quads_i, quads_j))
                    #contexts_level.extend(these_quads)
                    select_ctxts.extend(these_quads)
                else:
                    for k in range(j+1, len(quads)):
                        quads_k = [y for x in [quad_split[z] for z in quads[k]] for y in x]
                        if self.n_distractors == 2:
                            these_quads = np.array(list(itertools.product(quads_i, quads_j, quads_k)))
                            how_m = 500
                            select_quads = np.array(self.random_state.choice(len((these_quads)), how_m, replace=False))
                            #print(these_quads[select_quads])
                            select_ctxts.extend(list(these_quads[select_quads]))
                        elif self.n_distractors == 3:
                            for l in range(k+1, len(quads)):
                                quads_l = [y for x in [quad_split[z] for z in quads[l]] for y in x]
                                these_quads = np.array(list(itertools.product(quads_i, quads_j, quads_k, quads_l)))
                                how_m = 10
                                select_quads = np.array(self.random_state.choice(len((these_quads)), how_m, replace=False))
                                #print(these_quads[select_quads])
                                select_ctxts.extend(list(these_quads[select_quads]))
            #print((contexts_level))
        print("sunt ", len(select_ctxts))
        #print(sorted(select_ctxts, key=lambda tup: tup[0]))
        v_dict = np.eye(self.perceptual_dimensions[0])
        #self.v_matx=self.inputs_from_features(self.perceptual_dimensions, self.perceptual_dimensions, chunk=1)
        np.set_printoptions(linewidth=np.inf)
        sample_matrix = []
        for this_pair in select_ctxts:
            sample_list = []
            for value in this_pair:
                sample = [v_dict[v-1] for v in value]
                sample = np.concatenate(sample, axis=0)
                sample_list.append(sample)
            sample_matrix.append(sample_list)
           
        sample_outerm = [] 
        for this_pair in select_ctxts:
            sample_outer = []
            for value in this_pair:
                if len(value) > 2:
                    raise NotImplementedError(f"Objects have more than two features")
                sample = np.outer(self.v_matx[0][value[0]-1], self.v_matx[1][value[1]-1])
                sample1 = np.outer(self.v_matx[0][value[0]-1], self.r_matx[0])
                sample2 = np.outer(self.v_matx[1][value[1]-1], self.r_matx[1])
                #sample = np.add(sample1, sample2)
                sample = np.concatenate(sample, axis=0)
                sample_outer.append(sample)
            sample_outerm.append(sample_outer)

        len_poss = int(len(select_ctxts) // (self.batch_size)) * self.batch_size
        print("length is ",len(select_ctxts), len(sample_matrix), len_poss)
        return np.array(select_ctxts[:len_poss]), np.array(sample_matrix[:len_poss]), np.array(sample_outerm[:len_poss]), len_poss


    def generate_tuples(self, data):
        data = np.array(data)
        # use different "data" vars for any/mixed/one-feature
        train_data, tuple_dict = self._fill_split_ctx(data, self.train_samples, {})
        valid_data, tuple_dict = self._fill_split_ctx(data, self.validation_samples, tuple_dict)
        test_data, _ = self._fill_split_ctx(data, self.test_samples, tuple_dict)
        return train_data, valid_data, test_data
    
    def generate_tuples_determ(self, data, len_tot):
        data = np.array(data)
        self.no_train = int(int((self.train_samples/100) * len_tot) / (self.n_agents * self.batch_size)) * self.n_agents * self.batch_size
        self.no_validation = int(int((self.validation_samples/100) * len_tot) / (self.n_agents * self.batch_size)) * self.n_agents * self.batch_size
        self.no_test = int(int((self.test_samples/100) * len_tot) / (self.n_agents * self.batch_size)) * self.n_agents * self.batch_size
        #print(no_train,no_validation)
        # use different "data" vars for any/mixed/one-feature
        train_data = self._fill_split_ctx_determ_div(data, self.no_train, 0)
        valid_data = self._fill_split_ctx_determ(data, self.no_validation, self.no_train // self.n_agents)
        test_data = self._fill_split_ctx_determ(data, self.no_test, (self.no_train + self.no_validation) // self.n_agents)
        print("lengths of each, ", len(train_data), len(train_data[0][0]), len(valid_data[0]), len(test_data[0]))
        #print(train_data[0], train_data[1])
        print(self.no_train, self.no_validation, self.no_test)
        return train_data, valid_data, test_data

    def collate(self, batch):
        tuples, target_idxs = [elem[0] for elem in batch], [elem[1] for elem in batch]
        agent_indxs = [elem[3] for elem in batch]
        receiver_input = np.reshape(
            tuples, (self.batch_size, self.n_distractors + 1, -1)
        )
        labels = np.array(target_idxs)
        targets = receiver_input[np.arange(self.batch_size), labels]
        agents_n = np.array(agent_indxs)
        return (
            torch.from_numpy(targets).float(),
            torch.from_numpy(labels).long(),
            torch.from_numpy(receiver_input).float(),
            torch.from_numpy(agents_n).long(),
        )
        
    def collate_temp(self, batch):
        tuples, target_idxs = [elem[0] for elem in batch], [elem[1] for elem in batch]
        agent_indxs = [elem[3] for elem in batch]
        receiver_input = np.reshape(
            tuples, (self.no_test, self.n_distractors + 1, -1)
        )
        labels = np.array(target_idxs)
        targets = receiver_input[np.arange(self.no_test), labels]
        agents_n = np.array(agent_indxs)
        return (
            torch.from_numpy(targets).float(),
            torch.from_numpy(labels).long(),
            torch.from_numpy(receiver_input).float(),
            torch.from_numpy(agents_n).long(),
        )
    
    def collate_quary(self, batch):
        tuples, target_idxs = [elem[0] for elem in batch], [elem[1] for elem in batch]
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        receiver_input = np.reshape(
            tuples, (self.batch_size, len(all_meanings), -1)
        )
        labels = np.array(target_idxs)
        targets = receiver_input[np.arange(self.batch_size), labels]
        return (
            torch.from_numpy(targets).float(),
            torch.from_numpy(labels).long(),
            torch.from_numpy(receiver_input).float(),
        )
        
    def collate_quary_otp(self, batch):
        tuples, target_idxs = [elem[0] for elem in batch], [elem[1] for elem in batch]
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        receiver_input = np.reshape(
            tuples, (self.batch_size, 11, -1)
        )
        labels = np.array(target_idxs)
        targets = receiver_input[np.arange(self.batch_size), labels]
        return (
            torch.from_numpy(targets).float(),
            torch.from_numpy(labels).long(),
            torch.from_numpy(receiver_input).float(),
        )
        
    def collate_evlt(self, batch):
        tuples, target_idxs = [elem[0] for elem in batch], [elem[1] for elem in batch]
        agent_indxs = [elem[3] for elem in batch]
        list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        all_meanings = list(itertools.product(*list_of_dims))
        receiver_input = np.reshape(
            tuples, (len(all_meanings), 11, -1)
        )
        labels = np.array(target_idxs)
        targets = receiver_input[np.arange(len(all_meanings)), labels]
        agents_n = np.array(agent_indxs)
        return (
            torch.from_numpy(targets).float(),
            torch.from_numpy(labels).long(),
            torch.from_numpy(receiver_input).float(),
            torch.from_numpy(agents_n).long(),
        )

    def get_iterators(self):
        list_of_dim = [range(1, elem + 1) for elem in self.perceptual_dimensions]
        possible_meanings = list(itertools.product(*list_of_dim))
        if self.load_data_path:
            train, valid, test = self.load_data(self.load_data_path)
        else:  # if load_data_path wasn't given then I need to generate the tuple
            world_dim = reduce(lambda x, y: x * y, self.perceptual_dimensions)
            possible_tuples = compute_binomial(world_dim, self.n_distractors + 1)
            
            #all_vectors = list(itertools.combinations(itertools.product(*list_of_dim), self.n_distractors + 1))
            #ctxts_ag_1, ctxts_oh_1, total_s = self.generate_contexts_by_meanings_cont(self.n_agents)
            #ctxts_ag_1, ctxts_oh_1, total_s = self.generate_contexts_by_meanings_discont(self.n_agents)
            #ctxts_ag_1, ctxts_oh_1, total_s = self.generate_contexts_by_dimension(0)
            #print(len(ctxts_oh_1))
            #if self.mode == 'ffw':
            #	all_vectors = self.generate_pseudorandom_contexts(ctxts_ag_1, self.n_agents - 1, 
            #                                                  self.heterog_value, possible_meanings)
            #else:
            #    all_vectors = self.generate_pseudorandom_contexts(ctxts_oh_1, self.n_agents - 1, 
            #                                                  self.heterog_value, possible_meanings)
            #if self.mode == 'ffw':
            #    all_vectors = self.duplicate_contexts(ctxts_ag_1, self.n_agents - 1, possible_meanings)
            #else:
            #    all_vectors = self.duplicate_contexts(ctxts_oh_1, self.n_agents - 1, possible_meanings)
            if self.task_no == 0:
                all_vectors, total_s = self.population_fractions(self.mode, self.n_agents, possible_meanings)
                all_vectors_f, total_sf = all_vectors, total_s
            elif self.task_no == 1:
                all_vectors, total_s = self.population_dimensions(self.mode, self.n_agents, possible_meanings, self.heterog_value)
                all_vectors_f, total_sf = self.population_dimensions(self.mode, self.n_agents, possible_meanings, 1)
            else:
                all_vectors, total_s = self.population_quads(self.mode, self.n_agents, possible_meanings)
                all_vectors_f, total_sf = all_vectors, total_s
            
            print("After len is ", len(all_vectors))

            assert (
                self.train_samples > 0
                and self.validation_samples > 0
                and self.test_samples > 0
            ), "Train size, validation size and test size must all be greater than 0"
            assert (
                possible_tuples
                > self.train_samples + self.validation_samples + self.test_samples
            ), f"Not enough data for requested split sizes. Reduced split samples or increase perceptual_dimensions"
            train, valid, test = self.generate_tuples_determ(data=all_vectors, len_tot=total_s)
            _, _, test_f = self.generate_tuples_determ(data=all_vectors_f, len_tot=total_sf)
            print("got here ")
            if self.mode == 'gs':
                quary = self._fill_quary_gs_cmp(25)
                evlt = self._fill_quary_gs_cmp(1)
                #quary = self._fill_quary_gs()
            elif self.mode != 'sym' and self.mode != 'otp' and self.mode != 'otp_rf':
            	quary = self._fill_quary_gs()
            	#evlt = self._fill_quary_gs()
            elif self.mode == 'otp' or self.mode == 'otp_rf':
                quary = self._fill_quary_otp()
                #evlt = self._fill_quary_otp()
            else:
                quary = self._fill_quary_sym()
                #evlt = self._fill_quary_sym()

            #print(train)
            #print(quary)

        #assert (
        #    self.train_samples >= self.batch_size
        #    and self.validation_samples >= self.batch_size
        #    and self.test_samples >= self.batch_size
        #), "Batch size cannot be smaller than any split size"

        if len(train) == 1:
            train_dataset = [TupleDataset(*(train[0]))]
        else:
            train_dataset = []
            print("len is", len(train))
            for train_el in train:
                train_dataset.append(TupleDataset(*train_el))
        valid_dataset = TupleDataset(*valid)
        test_dataset = TupleDataset(*test)
        testf_dataset = TupleDataset(*test_f)
        quary_dataset = TupleDataset(*quary)
        if self.task_no != 1:
            evlt_dataset = None
            eval_dataset = None
        else:
            evlt_dataset = TupleDataset(*evlt)
            eval_dataset = TupleDatasetEval(*evlt)
            #eval_dataset = TupleDatasetEval(*test)

        if len(train_dataset) == 0:
            train_it = data.DataLoader(
                train_dataset,
                batch_size=self.batch_size,
                collate_fn=self.collate,
                drop_last=True,
                shuffle=False,
            )
        else:
            train_it = []
            for train_d in train_dataset:
                train_it.append(data.DataLoader(
                train_d,
                batch_size=self.batch_size,
                collate_fn=self.collate,
                drop_last=True,
                shuffle=False,
            ))
        validation_it = data.DataLoader(
            valid_dataset,
            batch_size=self.batch_size,
            collate_fn=self.collate,
            drop_last=True,
        )
        test_it = data.DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            collate_fn=self.collate,
            drop_last=True,
        )
        
        testf_it = data.DataLoader(
            testf_dataset,
            batch_size=self.batch_size,
            collate_fn=self.collate,
            drop_last=True,
        )
        if self.mode == 'otp' or self.mode == 'otp_rf' or self.mode == 'gs':
            quary_it = data.DataLoader(
                quary_dataset,
                batch_size=self.batch_size,
                collate_fn=self.collate_quary_otp,
                drop_last=True,
            )
            
            evlt_it = data.DataLoader(
                evlt_dataset,
                batch_size=len(possible_meanings),
                collate_fn=self.collate_evlt,
                drop_last=True,
            )
            
        else:
            quary_it = data.DataLoader(
                quary_dataset,
                batch_size=self.batch_size,
                collate_fn=self.collate_quary,
                drop_last=True,
            )
            evlt_it = None

        if self.dump_data_folder:
            self.dump_data_folder.mkdir(exist_ok=True)
            path = (
                self.dump_data_folder
                / f"{self.perceptual_dimensions}_{self.n_distractors}_distractors"
            )
            #np.savetxt('./save_here.txt', train[0][0])
            #np.savez_compressed(
            #    path,
            #    train=train[0][0]+train[1][0]+train[2][0],
            #    train_labels=train[0][1]+train[1][1]+train[2][1],
            #    valid=valid[0],
            #    valid_labels=valid[1],
            #    test=test[0],
            #    test_labels=test[1],
            #    n_distractors=self.n_distractors,
            #)

        return train_it, validation_it, test_it, quary_it, evlt_it, eval_dataset, testf_it

device = torch.device("cpu")

@attr.s
class TwoPredicatesExample:
    source = attr.ib()
    target = attr.ib()
    dep_tags = attr.ib(default=None)
    pos_tags = attr.ib(default=None)
    source_tensor = attr.ib(default=None)
    target_tensor = attr.ib(default=None)

class Lang:
    ''''
    A general class for preprocessing datasets. A lang is created
    for the input and output languages. This should be subclassed for each
    dataset. Built-in methods for normalization can be overwritten.
    Each subclss should implement methods for adding each sentence to 
    the language
    
    '''
    def __init__(self, name):
        pass

    def addSentence(self, sentence):
        raise NotImplementedError

    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
            self.words.append(word)
        else:
            self.word2count[word] += 1

    def to_dict(self):
        raise NotImplementedError

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return self.sentences[idx] 


class TwoPredicatesLang(Lang):
    def __init__(self, name):
        self.name = name
        self.word2index = {}
        self.word2count = {}
        self.eos_idx = 0
        self.words = []
        self.index2word = {2: "<SOS>", 1: "<EOS>", 0: "<PAD>", 3: "<UNK>"}
        self.n_words = 2  # Count SOS and EOS
        self.num_special = len(self.words)

        self.pos_words = defaultdict(lambda: set())
        self.dep_words = defaultdict(lambda: set())

        self.sentences = []

        self.pos_tags = []
        self.dep_tags = []

    def addSentence(self, sentence):
        dep, pos = ['w1', 'w2'], ['NOUN', 'NOUN']

        for i, word in enumerate(sentence.split(' ')):
            self.addWord(word)
            self.pos_words[pos[i]].add(word)
            self.dep_words[dep[i]].add(word)
 
        self.sentences.append(
            {
                self.name : sentence.split(' '), 
                'pos_tags': pos, 
                'dep_tags': dep
            }
        )

    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
            self.words.append(word)
        else:
            self.word2count[word] += 1

    def to_dict(self):
        list_pos_words, list_dep_words = {}, {}
        for pos in self.pos_words.keys():
            list_pos_words[pos] = list(self.pos_words[pos])

        for dep in self.dep_words.keys():
            list_dep_words[dep] = list(self.dep_words[dep])

        lang_dict = {
            'name': self.name,
            'vocab': self.words,
            'word2index': self.word2index,
            'index2word': self.index2word,
            'word2count': self.word2count,
            'pos_words': list_pos_words,
            'dep_words': list_dep_words,
        }
        return lang_dict

    def __len__(self):
        return len(self.index2word.keys())+3 

    def __getitem__(self, idx):
        return self.words[idx] if idx < len(self.words) else self.unk_word


    def get_pos(self, pos_words):
        for pos in pos_words.keys():
            s_pos = pos.lower()+'s'
            setattr(self, s_pos, list(pos_words[pos]))

    def load(self, as_dict):
        self.words = as_dict['vocab']
        self.word2index = as_dict['word2index']
        self.index2word = as_dict['index2word']
        self.word2count = as_dict['word2count']
        self.pos_words = as_dict['pos_words']
        self.dep_words = as_dict['dep_words']
        self.n_words = len(self.index2word)

        self.get_pos(self.pos_words)

class TupleDataset(data.Dataset):
    def __init__(self, tuples, target_idxs, empty_space, agent_indxs):
        self.list_of_tuples = tuples
        self.target_idxs = target_idxs
        self.empty_space = empty_space
        self.agent_idxs = agent_indxs

    def __len__(self):
        return len(self.list_of_tuples)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.list_of_tuples):
            raise RuntimeError(
                "Accessing dataset through wrong index: < 0 or >= max_len"
            )
        return self.list_of_tuples[idx], self.target_idxs[idx], self.empty_space[idx], self.agent_idxs[idx]

class TupleDatasetEval(data.Dataset):
    def __init__(self, tuples, target_idxs, empty_space, agent_indxs):
        self.list_of_tuples = tuples
        self.target_idxs = target_idxs
        self.empty_space = empty_space
        self.agent_idxs = agent_indxs
        
        #self.opts = opts
                    
        self.load_preproc()
        #self.tensors_from_preproc(self.enc_lang, self.dec_lang, self.examples)

        self.true_len = len(self.examples)

        self.n_attributes = len(self.enc_lang.dep_words.keys())
        self.n_values = self.enc_lang.n_words

        super().__init__()

    def load_preproc(self):
        save_path = f'data/preprocess'

        paired_examples, langs, loaded_data = [], [], []
        for section in ['enc_preprocess', 'dec_preprocess']:
            section_path = f"{save_path}/{section}"
            with open(f"{section_path}/lang.json", "rb") as outfile:
                lang = json.load(outfile)
            examples = []
            with open(f"{section_path}/data.json") as outfile:
                for line in outfile:
                    examples.append(json.loads(line))
            
            langs.append(lang)
            paired_examples.append(examples)

        for src_example, target_example in zip(*paired_examples):
            ex = TwoPredicatesExample(
                source=src_example['source'],
                target=target_example['target'],
                dep_tags=src_example['dep_tags'],
                pos_tags=src_example['pos_tags']

            )
            loaded_data.append(ex)

        enc_lang, dec_lang = TwoPredicatesLang('encoder'), TwoPredicatesLang('decoder')
        enc_lang.load(langs[0])
        dec_lang.load(langs[1])

        self.enc_lang = enc_lang
        self.dec_lang = dec_lang
        self.examples = loaded_data

        print('   -Preprocess found and loaded')

    def __len__(self):
        return len(self.list_of_tuples)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.list_of_tuples):
            raise RuntimeError(
                "Accessing dataset through wrong index: < 0 or >= max_len"
            )
        return self.list_of_tuples[idx], self.target_idxs[idx], self.empty_space[idx], self.agent_idxs[idx]
