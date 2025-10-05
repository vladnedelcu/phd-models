#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python
# coding: utf-8

# In[1]:


from itertools import combinations, permutations, product, chain
#from pymc3.variational.callbacks import CheckParametersConvergence
from numpy import linalg as LA


import random
from math import log, log1p, exp, sqrt
from scipy.special import logsumexp
import copy

import functools
import pickle
import sys

# In[2]:


import numpy as np
import pymc3 as pm
import matplotlib.pyplot as plt
import theano
from theano import tensor as T
import arviz as az
from scipy import stats
#import tensorflow_probability as tfp
#theano.config.compute_test_value = 'off'
#theano.config.compile__timeout = 10000
#theano.config.compile__wait = 10
#theano.config.check_input = False
# In[3]:

#theano.config.compute_test_value = 'ignore'


# In[ ]:




def define_categorical(probabs):
    ctg = tfp.distributions.Categorical(probs=probabs)
    return ctg

def sample_categorical(categ):
    return categ.sample().numpy()


def define_dirichlet(a, alpha):
    param = list(map(lambda x: a * x, alpha))
    ctg = tfp.distributions.Dirichlet(param)
    return ctg

def sample_dirichlet(diri):
    return list(diri.sample().numpy())


# In[6]:


def dirichlet_pymc(name, a, alpha):
    param = list(map(lambda x: a * x, alpha))
    ctg = pm.Dirichlet(name, a=param)
    return ctg


def t_calculate_logprior(theta):
    phi = define_categorical(sample_dirichlet(theta))
    return sample_categorical(phi)


# In[7]:


def create_alpha_set(start, end, step):
    i = 0.1
    alpha_s = []
    while i < 10:
        alpha_s.append(i)
        i += 0.1
    #print(alpha_s)

#alpha_set = list(np.arange(0.1, 10.01, 0.3))
alpha_set = [0.1, 0.5, 1, 5, 10]
possible_alphas = []
#possible_alphas_noob = [[0.99, 0.01], [0.75, 0.25], [0.5, 0.5], [0.25, 0.75], [0.01, 0.99]]
possible_alphas_noob = [[0.9, 0.05, 0.05], [0.5, 0.25, 0.25], [0.33, 0.33, 0.33], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5],
                        [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]]
#possible_alphas_noob = [[0.7, 0.15, 0.15], [0.15, 0.7, 0.15], [0.15, 0.15, 0.5], [0.33, 0.33, 0.33]]
#possible_alphas_noob = [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]
#for al in alpha_set:
#    alpha = define_dirichlet(2, [1, al])
#    possible_alphas.append(alpha)



# In[10]:

def setup_language_space(c, emp_sim):
    possible_meanings = define_points_eqd(3, 4)
    H = compute_similarity_matrix(possible_meanings, c)
    possible_meanings.append('nl')
    possible_meanings.append('emp')
    possible_signals = ['a', 'b', 'c','null']
    
    #emp_sim = get_emp_similarity(H)
    for key in H.keys():
        H[key].append(('emp', emp_sim))

    #partner = [[(1, 3), (2, 3), 'nl'],[(1, 3), (2, 1), 'nl'],[(0, 2), (2, 3), 'nl'],[(0, 2), (2, 1), 'nl']]
    partner = [[(0, 0), (0, 2), 'nl'],[(0, 0), (2, 0), 'nl'],[(2, 2), (0, 2), 'nl'],[(2, 2), (2, 0), 'nl']]
    #partner = [[(0, 3), (2, 3), 'nl'],[(0, 3), (2, 1), 'nl'],[(0, 1), (2, 3), 'nl'],[(0, 1), (2, 1), 'nl']]
    contexts = generate_pseudorandom_contexts(partner, 2, int(sys.argv[2]), possible_meanings)
    print("Contexts are: ", contexts)
    #contexts[0] = [[(0,0), (2,0), 'nl'], [(0,1), (2,0), 'nl'], [(0,2), (2,0), 'nl'], [(1,0), (2,0), 'nl']]
    #contexts[1] = [[(0,1), (2,0), 'nl'], [(0,3), (2,0), 'nl'], [(0,1), (2,2), 'nl'], [(0,3), (2,2), 'nl']]
    #contexts[2] = [[(1,0), (2,2), 'nl'], [(0,2), (2,2), 'nl'], [(1,0), (2,3), 'nl'], [(0,3), (2,3), 'nl']]
    #contexts[0] = [[(1,3), (2,3), 'nl'], [(1,3), (2,1), 'nl'], [(0,2), (2,3), 'nl'], [(0,2), (2,1), 'nl']]
    #contexts[1] = [[(0,1), (2,2), 'nl'], [(0,2), (2,3), 'nl'], [(0,0), (2,2), 'nl']]
    #contexts[2] = [[(1,3), (2,2), 'nl'], [(1,3), (2,3), 'nl'], [(1,2), (0,1), 'nl'], [(1,2), (0,2), 'nl']] 
 
    possible_contexts = []
    for context_list in contexts.values():
        for possible_context in context_list:
            if possible_context not in possible_contexts:
                possible_contexts.append(possible_context)
    
    return H, possible_meanings, possible_signals, possible_contexts, contexts

def setup_language_space2():
    possible_meanings = ['02','03','04','12','13','14','nl']
    possible_meanings_no_nl = ['02','03','04','12','13','14']
    possible_signals = ['a','b','null']
    H = {}
    #H['02'] = [('02',0.8),('03',0.06),('04',0.06),('12',0.06),('13',0.01),('14',0.01)]
    #H['03'] = [('02',0.06),('03',0.8),('04',0.06),('12',0.01),('13',0.06),('14',0.01)]
    #H['04'] = [('02',0.06),('03',0.06),('04',0.8),('12',0.01),('13',0.01),('14',0.06)]
    #H['12'] = [('02',0.06),('03',0.01),('04',0.01),('12',0.8),('13',0.06),('14',0.06)]
    #H['13'] = [('02',0.01),('03',0.06),('04',0.01),('12',0.06),('13',0.8),('14',0.06)]
    #H['14'] = [('02',0.01),('03',0.01),('04',0.06),('12',0.06),('13',0.06),('14',0.8)]   
    H['02'] = [('02',0.9),('03',0.2),('04',0.2),('12',0.2),('13',0.05),('14',0.05)]
    H['03'] = [('02',0.2),('03',0.9),('04',0.2),('12',0.05),('13',0.2),('14',0.05)]
    H['04'] = [('02',0.2),('03',0.2),('04',0.9),('12',0.05),('13',0.05),('14',0.2)]
    H['12'] = [('02',0.2),('03',0.05),('04',0.05),('12',0.9),('13',0.2),('14',0.2)]
    H['13'] = [('02',0.05),('03',0.2),('04',0.05),('12',0.2),('13',0.9),('14',0.2)]
    H['14'] = [('02',0.05),('03',0.05),('04',0.2),('12',0.2),('13',0.2),('14',0.9)]
    possible_contexts = []
    for i in possible_meanings_no_nl:
        for j in possible_meanings_no_nl:
            if i != j:
                possible_contexts.append([i, j, 'nl'])
    contexts = {}
    #contexts[0] = [['03', '13', 'nl'], ['04', '14', 'nl'], ['03', '14', 'nl'], ['04', '13', 'nl']]
    contexts[0] = [['03', '12', 'nl'], ['02', '12', 'nl'], ['04', '12', 'nl']]
    #contexts[1] = [['02', '14', 'nl'], ['03', '14', 'nl'], ['12', '14', 'nl']]
    contexts[1] = [['02', '14', 'nl'], ['12', '14', 'nl'], ['03', '14', 'nl']]
    #contexts[1] = [['02', '03'], ['02', '04'], ['02', '12']]
    
    #contexts[0] = [['02','03']]

    return H, possible_meanings, possible_signals, possible_contexts, contexts

def setup_language_space1():
    possible_meanings = ['02','03','12','13']
    possible_signals = ['a','b','null']
    H = {}
    H['02'] = [('02',0.8),('03',0.05),('12',0.05),('13',0.02)]
    H['03'] = [('02',0.05),('03',0.8),('12',0.02),('13',0.05)]
    H['12'] = [('02',0.05),('03',0.02),('12',0.8),('13',0.05)]
    H['13'] = [('02',0.02),('03',0.05),('12',0.05),('13',0.8)]
    possible_contexts = []
    for i in possible_meanings:
        for j in possible_meanings:
            if i != j:
                possible_contexts.append([i, j])
    contexts = {}
    contexts[0] = [['02','12'], ['03', '12']]
    contexts[1] = [['02','12'], ['02', '03']]
    
    #contexts[0] = [['02','03']]

    return H, possible_meanings, possible_signals, possible_contexts, contexts


# In[ ]:



# In[644]:


# Python3 program for solution of M Coloring
# problem using backtracking


class graph():

    def __init__(self, vertices, pos_meanings):
        self.V = vertices
        self.possible_meanings = pos_meanings
        self.graph = [[0 for column in range(vertices)]
                    for row in range(vertices)]
        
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
                    ctxts.append([self.possible_meanings[i], self.possible_meanings[j], self.possible_meanings[-2]])
        return ctxts
    
    def print_graph(self):
        for i in range(len(self.graph)):
            print(self.graph[i])
        print()
    
    def mutate_asymmetric(self, order):
        for i in range(order):
            v = random.randint(0, self.V - 1)
            w = random.randint(0, self.V - 1)
            while w == v:
                w = random.randint(0, self.V - 1)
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
            v = random.randint(0, self.V - 1)
            w = random.randint(0, self.V - 1)
            while w == v or (balance >= 1 and self.graph[v][w] == 1) or (balance <= -1 and self.graph[v][w] == 0):
                v = random.randint(0, self.V - 1)
                w = random.randint(0, self.V - 1)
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

def generate_pseudorandom_contexts(partner, nr, diff, possible_meanings):
    others = {}
    others[0] = partner
    for i in range(nr):
        g = graph(len(possible_meanings[:-2]), possible_meanings)
        for context in partner:
            g.add_edge(possible_meanings.index(context[0]), possible_meanings.index(context[1]))

        g.mutate_symmetric(diff)
        others[i+1] = g.get_edges()
    return others

def get_optimal_language(partners):
    g = graph(len(possible_meanings[:-2]), possible_meanings)
    for partner in partners:
        for context in partner:
            g.add_edge(possible_meanings.index(context[0]), possible_meanings.index(context[1]))

    #g.graph = [[0, 1, 1, 1], [1, 0, 1, 0], [1, 1, 0, 1], [1, 0, 1, 0]]
    #g.print_graph()
    colours = g.min_colouring()
    #print(g.get_edges())
    
    return g.ideal_language(colours)

def get_informativeness(actual, partners):
    optimal = get_optimal_language(partners)
    score = 99999
    for actual_v in list(permutations(actual)):
        diff = np.subtract(optimal, actual_v).tolist()
        score = min(score, LA.norm(diff))
    return score


# In[645]:


#partners = generate_pseudorandom_contexts(contexts[0], 3, 3)
#print(partners)
#print(get_optimal_language(partners))
#actual = [[0.16666666666666666, 0.0, 0.0, 0.16666666666666666, 0.0, 0.16666666666666666, 0.16666666666666666, 0.0, 0.0, 0.16666666666666666, 0.0, 0.16666666666666666, 0.0, 0.0], 
#          [0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0], 
#          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]

#get_informativeness(actual, partners)


# In[646]:



def define_points_eqd(num_x, num_y):
    return list(map(lambda a: tuple(a), np.mgrid[0:num_x:1, 0:num_y:1].reshape(2,-1).T))

def define_points_lnr(num_x, num_y):
    return list(map(lambda a: tuple(a), np.mgrid[0:1:num_x, 0:1:num_y].reshape(2,-1).T))

def distance_ecl(p1, p2, w):
    dist = 0
    for i in range(len(p1)):
        dist += w[i] * (p1[i] - p2[i]) * (p1[i] - p2[i])
    return sqrt(dist)

def distance_mht(p1, p2, w):
    dist = 0
    for i in range(len(p1)):
        dist += w[i] * abs(p1[i] - p2[i])
    return (dist)

def similarity(p1, p2, w, c):
    return exp(-c * distance_ecl(p1, p2, w))

def compute_similarity_matrix(p_list, c):
    sim_mat = {}
    for p1 in p_list:
        sim_lin = []
        for p2 in p_list:
            sim_lin.append((p2, similarity(p1, p2, [1,1], c)))
        sim_mat[p1] = sim_lin
    return sim_mat


# In[4]:


def generate_beta(beta, size):
    res = []
    for i in range(size - 1, -1, -1):
        res.append(pow(beta, i))
    return res

def get_emp_similarity(H):
    za_min = 1.1
    avg = 0
    for each_row in list(H.values()):
        indxs = []
        for each_elem in each_row:
            avg += each_elem[1]
            indxs.append(each_elem[0])
            if za_min > each_elem[1]:
                za_min = each_elem[1]
        avg -= 1
    avg /= (len(each_row) - 1) * len(list(H.values()))
    #return [(i, avg) for i in indxs]
    return avg


# In[ ]:



# In[14]:


def vectorize_likelihood_learner():
    p = []
        
    for i in range(len(possible_languages)):
        possible_language = possible_languages[i][0]
        
        meaning_probabs = []
        for meaning in possible_meanings:
            signal_probabs = []
            for signal in possible_signals:
                signal_probabilities = s0(meaning,possible_language)
                signal_index = possible_signals.index(signal)
                signal_probabs.append(exp(signal_probabilities[signal_index]))

            meaning_probabs.append((signal_probabs))
        p.append(meaning_probabs)

    return p

def get_likelihood_learner_old(possible_language):                
    meaning_probabs = []
    for meaning in possible_meanings:
        
        signal_probabs = s0(meaning,possible_language)
        meaning_probabs.append(signal_probabs)

    return meaning_probabs

def get_likelihood_learner_big(possible_language):                
    meaning_probabs = []
    for meaning in possible_meanings:
        signal_probabs = s0(meaning,possible_language)
        for i in range(len(possible_meanings)-len(possible_signals)):
            signal_probabs.append(pm.math.constant(0))

        meaning_probabs.append((signal_probabs))

    return meaning_probabs

def get_likelihood_learner(possible_language):                
    meaning_probabs = []
    for signal in possible_signals:
        
        signal_probabs = l0_no_ctx(signal,possible_language)
        meaning_probabs.append(signal_probabs)

    return meaning_probabs

# In[21]:


def vectorize_likelihood_speaker():
    p = []
        
    for i in range(len(possible_languages)):
        signal_probabs = []
        possible_language = possible_languages[i][0]
        context_type = possible_languages[i][1]
        
        for signal in possible_signals:
            meaning_probabs = []
            for meaning in possible_meanings:
                this_posterior = []
                for context in contexts[context_type]:
                    meaning_probabilities = l0(signal,possible_language,context)
                    meaning_index = possible_meanings.index(meaning)
                    this_posterior.append(exp(meaning_probabilities[meaning_index]) * (1/len(contexts[context_type])))

                meaning_probabs.append(sum(this_posterior))
            signal_probabs.append(meaning_probabs)
        p.append(signal_probabs)

    return p

def get_likelihood_pragmatic_speaker(possible_language):
    context_probabs = []
    
    for context in possible_contexts:
        signal_probabs = []
        for signal in possible_signals:
            meaning_probabs = []
            for meaning in possible_meanings:
                if signal == 'null':
                    #meaning_probabs.append(pm.math.constant(0.001))
                    #meaning_this_prob =  pm.math.constant(1 / (len(possible_meanings) - 1))
                    meaning_this_prob =  pm.math.constant(0.001)
                    #meaning_this_prob =  (1 / (len(possible_meanings) - 1))
                else:
                    meaning_probabilities = l0(signal,possible_language,context)
                    meaning_index = possible_meanings.index(meaning)
                    meaning_this_prob = meaning_probabilities[meaning_index]
                meaning_probabs.append(meaning_this_prob)
            signal_probabs.append(meaning_probabs)
        context_probabs.append(signal_probabs)

    return context_probabs

# In[22]:

def vectorize_likelihood_listener():
    p = []
        
    for i in range(len(possible_languages)):
        context_probabs = []
        possible_language = possible_languages[i][0]
        
        for context in possible_contexts:
            meaning_probabs = []
            for meaning in possible_meanings:
                signal_probabs = []
                for signal in possible_signals:
                    if meaning in context:
                        signal_probabilities = s1(meaning,possible_language,context)
                        signal_index = possible_signals.index(signal)
                        signal_probabs.append(exp(signal_probabilities[signal_index]))
                    else:
                        signal_probabs.append(fault_probability)
                for j in range(len(possible_meanings)-len(possible_signals)):
                    signal_probabs.append(pm.math.constant(0))

                meaning_probabs.append(signal_probabs)
            context_probabs.append(meaning_probabs)
        p.append(context_probabs)

    return p

# don't need to go through all of them probably; generate dynamically
def get_likelihood_pragmatic_listener(possible_language):
        
    context_probabs = []
        
    for context in possible_contexts:
        meaning_probabs = []
        for meaning in possible_meanings:
            signal_probabs = []
            for signal in possible_signals:
                if meaning in context:
                    signal_probabilities = s1(meaning,possible_language,context)   
                    signal_index = possible_signals.index(signal)
                    signal_probabs.append(signal_probabilities[signal_index])
                else:
                    signal_probabs.append(pm.math.constant(0.001))
            for j in range(len(possible_meanings)-len(possible_signals)):
                signal_probabs.append(pm.math.constant(0))

            meaning_probabs.append(signal_probabs)
        context_probabs.append(meaning_probabs)

    return context_probabs

# In[23]:


def calculate_L1(p, l):
    nd_list = np.array(p)
    s0(target_meaning,l,context)
    return index


# In[24]:


def logp_to_p(logps):
    ps = []
    for logp in logps:
        ps.append(exp(logp))
    return ps


# In[91]:
def normalize_language(l):
    new_l = []
    for col in l:
        minim = col[0]
        for elem in col[1:]:
            minim = pm.math.minimum(minim, elem)
        centred = []
        for logp in col:
            centred.append(logp - pm.math.minimum(minim, pm.math.constant(0)) + pm.math.constant(0.00001))
        logtotal = sum(centred)
        new_col = []
        for logp in centred:
            new_col.append(logp / logtotal)
        new_l.append(new_col)
    return new_l
    #print(l)    


def normalize_lambda(l):
    new_l = []
    for col in l:
        minim = col[0]
        for elem in col[1:]:
            minim = min(minim, elem)
        centred = []
        for logp in col:
            centred.append(logp - min(minim, 0) + 0.00001)
        logtotal = sum(centred)
        new_col = []
        for logp in centred:
            new_col.append(logp / logtotal)
        new_l.append(new_col)
    return new_l
    #print(l)
    


# In[647]:


def kurtosis_word(word):
    s = np.std(word)
    m = np.mean(word)
    k = 0
    for i in range(len(word)):
        k += pow(word[i] - m, 4)
    k = k / (len(word) * s + 0.0001)
    return k
word1 = [0.19148849565346995, 0.10327428743316586, 0.1215183352549881, 0.0568027493173538, 
         0.04229734240053051, 0.0728618439754005, 0.07243634166386237, 0.04808442136739285, 
         4.328041026398564e-06, 0.00962968399973953, 0.009834457781171813, 0.03617360663871957,
         0.08371658085879728, 0.01]
word = [0.036191469120004066, 0.015339001251845025, 0.020091674177163663, 0.03295267301711314, 0.02056028040792437, 0.0004405398950058999, 3.0015661743773313e-06, 0.009925956715336212, 0.03487377114630305, 0.0169495607485824, 0.007210894407211527, 0.03436095898864548]
word = [0.06740170849767912, 0.0936238500298364, 0.1670090352668174, 0.09955821309079656, 0.05425707619524973, 0.058115728733400616, 0.08689348150699806, 0.06518469289408615, 0.05545740698808982, 0.05403671580617412, 0.0636279457429219, 0.05836106547416111]
word = [0.0675445454884889, 0.046486748632710344, 1.630596773278084e-06, 0.0811163244433983, 0.0669268842761017, 0.07092701815187354, 0.043370206071653955, 0.04287576431179607, 0.07853319676773994, 0.08338626517360904, 0.0777364995195714, 0.07826623244607653]
#word = [0.06417969442496896, 0.047254009352783496, 1.404524920224606e-06, 0.03210456768929156, 0.07654751838287507, 0.08112794866441604, 0.045236494011485745, 0.022552070356945543, 0.10069074979057319, 0.13540063578117958, 0.1591735777772636, 0.12454726680843578]
#word = [0.12226653126508051, 0.17656226004983486, 0.1457716674490982, 0.10504442592700042, 0.07958150187093548, 0.07359038716636346, 1.547249611590069e-06, 0.00989502443911266, 0.07925289861362327, 0.06759022532491432, 0.0044264964594241335, 0.0034036595625114596, 0.09033439147487418, 0.04227898314761511]
kurtosis_word(word)
emp_limit = 0.00006


# In[648]:



def update_posterior_lrn(agent, meaning_l, signal_l):
    new_ag_m, new_ag_s = [], []
    new_ag_m.extend(meaning_l)
    new_ag_s.extend(signal_l)
    print(new_ag_s, new_ag_m)
    with pm.Model() as model:
        l = []
        for signal in range(len(possible_signals)):
            these_languages = []
            l_list = []
            lambda_list = []
            for meaning in range(len(possible_meanings)):
                this_lambda = pm.Normal('λ'+str(signal)+str(meaning), mu=0, sigma=1)
                lambda_list.append(this_lambda)
            
            #new_lambda_list = []
            #mean = pm.math.sum(pm.math.stack(lambda_list, axis=0))
            #const = pm.Potential('constant'+str(signal), pm.math.switch(pm.math.eq(mean, 1), 0, -np.inf))
            #for this_lambda in lambda_list:
            #    new_lambda_list.append(this_lambda/mean)
            
            for meaning in range(len(possible_meanings)):
                this_lambda = lambda_list[meaning]
                this_language = pm.Normal('l'+str(signal)+str(meaning), mu=this_lambda, sigma=1)
                #pm.Potential('positive'+str(signal)+str(meaning), pm.math.switch(pm.math.ge(this_language, 0), 0, -np.inf))
                l_list.append(this_language)
            
            #new_l_list = []
            #mean = pm.math.sum(pm.math.stack(l_list, axis=0))
            #pm.Potential('sum'+str(signal), pm.math.switch(pm.math.eq(mean, 1.), 0, -np.inf))
            #sum_0 = pm.Deterministic('sum_0'+str(signal), mean)
            #total = pm.Normal('total'+str(signal), mu=sum_0, sigma=1., observed=1.)
            
            l.append(l_list)
        
        l_norm = normalize_language(l)
        p_lst = get_likelihood_learner(l_norm)
        nd_list = np.array(p_lst)
        L_lst = nd_list[new_ag_s]
        d = pm.math.stack(L_lst.tolist(), axis=0)

        res = pm.Categorical(
            'guesses',
            p=d,
            observed=new_ag_m,
            shape=len(new_ag_m)
        )

        #trace = pm.sample(
        #   draws=4000,
        #    tune=4000,
        #    cores=1,
        #    chains=1,
        #    return_inferencedata=False,
        #    target_accept=0.99
        #)

        trace = pm.fit(10000)#, callbacks=[pm.callbacks.CheckParametersConvergence(diff="absolute")])

        #print(az.plot_trace(trace))
    return ((new_ag_m, new_ag_s), trace)

def update_posterior_comm_spk(agent, meaning_l, signal_l, context_l, rounds_l, ignore=False):
    # need to add context attribute in population
    new_ag_m_l, new_ag_s_l, new_ag_c_l = [], [], []
    new_ag_m, new_ag_s, new_ag_c = [], [], []
    this_ag_m, this_ag_s, this_ag_c = agent[3]
    for i in range(len(this_ag_m)):
        new_ag_m.append(this_ag_m[i])
        new_ag_s.append(this_ag_s[i])
        new_ag_c.append(this_ag_c[i])
    
    new_ag_m_i, new_ag_s_i, new_ag_c_i = [], [], []
    count_ag = 0
    ct_this = -1
    for i in range(len(new_ag_m)):
        ct_this += 1
        new_ag_m_i.append(new_ag_m[i])
        new_ag_s_i.append(new_ag_s[i])
        new_ag_c_i.append(new_ag_c[i])
        if (ct_this + 1) % rounds_l[count_ag] == 0 and i > 0:
            count_ag += 1
            ct_this = -1
            new_ag_m_l.append(new_ag_m_i)
            new_ag_s_l.append(new_ag_s_i)
            new_ag_c_l.append(new_ag_c_i)
            new_ag_m_i, new_ag_s_i, new_ag_c_i = [], [], []
    
    lrn_ag_m, lrn_ag_s = agent[2]
    new_ag_m.extend(meaning_l)
    new_ag_s.extend(signal_l)
    new_ag_c.extend(context_l)
    new_ag_m_i.extend(meaning_l)
    new_ag_s_i.extend(signal_l)
    new_ag_c_i.extend(context_l)
    new_ag_m_l.append(new_ag_m_i)
    new_ag_s_l.append(new_ag_s_i)
    new_ag_c_l.append(new_ag_c_i)
    print(str(new_ag_s) + ", " + str(new_ag_m) + ", " + str(new_ag_c))
    print(str(new_ag_s_l) + ", " + str(new_ag_m_l) + ", " + str(new_ag_c_l))
    #print(new_ag_s, new_ag_m, new_ag_c)
    with pm.Model() as model:
        l = []
        for signal in range(len(possible_signals)):
            l_all = []
            these_languages = []
            lambda_list = []
            for meaning in range(len(possible_meanings)):
                #maybe see what happens if i make the sigma here smaller => less noise?
                this_lambda = pm.Normal('λ'+str(signal)+str(meaning), mu=0, sigma=1)
                lambda_list.append(this_lambda)
            #new_lambda_list = []
            #mean = pm.math.sum(pm.math.stack(lambda_list, axis=0))
            #for this_lambda in lambda_list:
            #    new_lambda_list.append(this_lambda/mean)
            for i in range(len(new_ag_s_l)):
                l_one = []
                for meaning in range(len(possible_meanings)):
                    this_lambda = lambda_list[meaning]
                    #should i try higher sigma value for more allowed partner-specific adaption?
                    this_language = pm.Normal('l'+str(i)+str(signal)+str(meaning), mu=this_lambda, sigma=1)
                    l_one.append(this_language)
                l_all.append(l_one)
            if signal == 0:
                for each_l in l_all:
                    l.append([each_l])
            else:
                for i in range(len(l)):
                    l[i].append(l_all[i])
            #l.append(l_list)
        # list of all normalized languages
        l_norms = []
        for each_l in l:
            l_norms.append(normalize_language(each_l))
        
        # list of listener likelihoods for each language
        p_lst_l = []
        nd_list_l = []
        L_lst_l = []
        for l_norm in l_norms[:1]:
            p_lst_l.append(get_likelihood_learner(l_norm))
            nd_list_l.append(np.array(p_lst_l[-1]))
            L_lst_l.extend(nd_list_l[-1][lrn_ag_s].tolist())
        #print(L_lst_l)
        d_l = pm.math.stack(L_lst_l, axis=0)
        
        p_lst_s = []
        nd_list_s = []
        L_lst_s = []
        for i in range(len(l_norms)):
            p_lst_s.append(get_likelihood_pragmatic_speaker(l_norms[i]))
            nd_list_s.append(np.array(p_lst_s[-1]))
            L_lst_s.extend(nd_list_s[-1][new_ag_c_l[i], new_ag_s_l[i]].tolist())
        #print(L_lst_s)
        d_s = pm.math.stack(L_lst_s, axis=0)

        #res = pm.Categorical(
        #    'guesses',
        #    p=T.concatenate([d_l, d_s], axis=0),
        #    observed=lrn_ag_s+new_ag_m,
        #    shape=len(lrn_ag_s)+len(new_ag_m)
        #)
        
        #if not ignore:
        #    weights = np.array(generate_beta(0.95, len(lrn_ag_s) * len(l) + len(new_ag_m)))
        #    res = pm.Potential('weighted_guesses',
        #         weights * pm.Categorical.dist(p=T.concatenate([d_l, d_s], axis=0)).
        #                       logp(np.array(lrn_ag_s * len(l) + new_ag_m)))
        if not ignore:
            weights = generate_beta(0.95, len(new_ag_m_l[0])+len(lrn_ag_m))
            for i in range(len(new_ag_m_l) - 1):
                weights += generate_beta(0.95, len(new_ag_m_l[i + 1]))
            weights = np.array(weights)
            res = pm.Potential('weighted_guesses', 
                 weights * pm.Categorical.dist(p=T.concatenate([d_l, d_s], axis=0)).
                               logp(np.array(lrn_ag_m + new_ag_m)))
        else:
            weights = np.array(generate_beta(0.95, len(lrn_ag_m) * len(l)))
            res = pm.Potential('weighted_guesses', 
                 weights * pm.Categorical.dist(p=d_l).
                               logp(np.array(lrn_ag_m * len(l))))

        #trace = pm.sample(
        #    draws=4000,
        #    tune=4000,
        #    cores=1,
        #    chains=1,
        #    return_inferencedata=False,
        #    target_accept=0.99
        #)
        
        trace = pm.fit(10000)
        #print(az.plot_trace(trace))
    return ((new_ag_m, new_ag_s, new_ag_c), trace)


# In[127]:
def update_posterior_comm_lst(agent, meaning_l, signal_l, context_l):
    # need to add context attribute in population
    new_ag_m, new_ag_s, new_ag_c = agent[3]
    #print(new_ag_s, new_ag_m, new_ag_c)
    lrn_ag_m, lrn_ag_s = agent[2]
    new_ag_m.extend(meaning_l)
    new_ag_s.extend(signal_l)
    new_ag_c.extend(context_l)
    #print(str(new_ag_s) + ", " + str(new_ag_m) + ", " + str(new_ag_c))
    #print(new_ag_s, new_ag_m, new_ag_c)
    with pm.Model() as model:
        l = []
        for signal in range(len(possible_signals)):
            l_list = []
            these_languages = []
            lambda_list = []
            for meaning in range(len(possible_meanings)):
                this_lambda = pm.Normal('λ'+str(signal)+str(meaning), mu=0, sigma=1)
                lambda_list.append(this_lambda)
            #new_lambda_list = []
            #mean = pm.math.sum(pm.math.stack(lambda_list, axis=0))
            #for this_lambda in lambda_list:
            #    new_lambda_list.append(this_lambda/mean)
            for meaning in range(len(possible_meanings)):
                this_lambda = lambda_list[meaning]
                this_language = pm.Normal('l'+str(signal)+str(meaning), mu=this_lambda, sigma=1)
                l_list.append(this_language)
            #new_l_list = []
            #mean = pm.math.sum(pm.math.stack(l_list, axis=0))
            #for this_l in l_list:
            #    new_l_list.append(this_l/mean)   
            #    these_languages.append(this_l/mean)
            l.append(l_list)
        
        l_norm = normalize_language(l)
        p_lst_l = get_likelihood_learner(l_norm)
        nd_list_l = np.array(p_lst_l)
        L_lst_l = nd_list_l[lrn_ag_s]
        #print(L_lst)
        d_l = pm.math.stack(L_lst_l.tolist(), axis=0)

        p_lst_ls = get_likelihood_pragmatic_listener(l_norm)
        nd_list_ls = np.array(p_lst_ls)
        L_lst_ls = nd_list_ls[new_ag_c, new_ag_m]
        #print(L_lst)
        d_ls = pm.math.stack(L_lst_ls.tolist(), axis=0)
        #print(new_ag_s)

        #res = pm.Categorical(
        #    'guesses',
        #    p=T.concatenate([d_l, d_ls], axis=0),
        #    observed=lrn_ag_s+new_ag_s,
        #    shape=len(lrn_ag_s)+len(new_ag_s)
        #)
        
        weights = np.array(generate_beta(0.95, len(lrn_ag_m)+len(new_ag_s)))
        res = pm.Potential('weighted_guesses', 
             weights * pm.Categorical.dist(p=T.concatenate([d_l, d_ls], axis=0)).logp(np.array(lrn_ag_m+new_ag_s)))
        

        #trace = pm.sample(
        #    draws=4000,
        #    tune=4000,
        #    cores=1,
        #    chains=1,
        #    return_inferencedata=False,
        #    target_accept=0.99
        #)
        
        trace = pm.fit(10000)
        #print(az.plot_trace(trace))
    return ((new_ag_m, new_ag_s, new_ag_c), trace)
 


# In[6]:


def sample_language_from_t(t, var, ind):
    trace = t.sample(10000)
    #size = len(trace['l11']) - 1
    l = []
    for i in range(len(possible_signals)):
        row = []
        for j in range(len(possible_meanings)):
            if ind == -1:
                row.append(np.mean(trace[var+str(i)+str(j)]))
            else:
                row.append(np.mean(trace[var+str(ind)+str(i)+str(j)]))
            
        minim = row[0]
        for elem in row[1:]:
            minim = min(minim, elem)
        centred = []
        for logp in row:
            centred.append(logp - min(minim, 0) + 0.00001)
        logtotal = sum(centred)
        normedlogs = []
        for logp in centred:
            normedlogs.append(logp / logtotal)
        l.append(normedlogs)
    #print(l)

    return l


# In[15]:


def log_subtract(x,y):
    return x + log1p(-exp(y - x))

def normalize_logprobs(logprobs):
    logtotal = logsumexp(logprobs)
    normedlogs = []
    for logp in logprobs:
        normedlogs.append(logp - logtotal)
    return normedlogs

def normalize_probs(logprobs):
    minim = logprobs[0]
    for elem in logprobs[1:]:
        minim = pm.math.minimum(minim, elem)
    centred = []
    for logp in logprobs:
        centred.append(logp - pm.math.minimum(minim, pm.math.constant(0)) + pm.math.constant(0.00001))
        #centred.append(logp)
    logtotal = sum(centred)
    normedlogs = []
    for logp in centred:
        normedlogs.append(logp / logtotal)
        #normedlogs.append(1/len(logprobs))
    #print(normedlogs)
    return normedlogs

def normalize_probs_basic(logprobs):
    minim = logprobs[0]
    for elem in logprobs[1:]:
            minim = min(minim, elem)
    centred = []
    for logp in logprobs:
        if minim < 0:
            centred.append(logp - minim + 0.00001)
        else:
            centred.append(logp + 0.00001)
    logtotal = sum(centred)
    normedlogs = []
    for logp in centred:
        normedlogs.append(logp / logtotal)
    return normedlogs

def log_roulette_wheel(normedlogs):
    r=(random.random())
    accumulator = normedlogs[0]
    for i in range(len(normedlogs)):
        if r < accumulator:
            return i
        accumulator = sum([accumulator, normedlogs[i + 1]])

def learn_batch_times(lis, num):
    times = [num // len(lis) + (1 if x < num % len(lis) else 0)  for x in range(len(lis))]
    learn = []
    for i in range(len(times)):
        learn += [lis[i] for j in range(times[i])]
    return learn

# In[33]:


def logprior(language):
    language_index = possible_languages.index(language)
    return logpriors[language_index]
def index(a, b):
    return possible_languages.index((a, b))

def get_H(H, a):
    for (i, j) in H:
        if i==a:
            return j

# In[34]:
def s0(target_meaning,l):
    signal_probs = []
    # consider each possible signal as a candidate to express the target meaning
    for j in range(len(possible_signals)):
        possible_signal = possible_signals[j]
        if target_meaning == 'nl':
            if possible_signal == 'null':
                signal_probs.append(pm.math.constant(1))
            else:
                signal_probs.append(pm.math.constant(0.001))
            continue
        elif possible_signal == 'null':
            signal_probs.append(pm.math.constant(0.001))
            continue
        exten = H[target_meaning]
        maxim = exten[0][1]*l[possible_signals.index(possible_signal)][possible_meanings.index(exten[0][0])]
        # based on the language and knowledge of meaning structure, reason which meaning can be best
        # used as a proxy for the target meaning using the current signal s
        
        for (i, p) in exten[1:]:
            maxim += p*l[possible_signals.index(possible_signal)][possible_meanings.index(i)]
        # assign probability for signal based on how well it describes the proxy meaning and on the number of
        # common features beween the candidate meaning and proxy meaning
        signal_probs.append(maxim)
    return normalize_probs(signal_probs)

# In[34]:
def s0_literal(target_meaning,l):
    signal_probs = []
    # consider each possible signal as a candidate to express the target meaning
    for j in range(len(possible_signals)):
        possible_signal = possible_signals[j]
        #if possible_signal == 'null':
        #    signal_probs.append(pm.math.constant(0.001))
        #    continue
        maxim = l[possible_signals.index(possible_signal)][possible_meanings.index(target_meaning)]
        signal_probs.append(maxim)
    return normalize_probs(signal_probs)

def s0_basic(target_meaning,l):
    signal_probs = []
    # consider each possible signal as a candidate to express the target meaning
    for j in range(len(possible_signals)):
        possible_signal = possible_signals[j]
        if possible_signal == 'null':
            signal_probs.append(0.001)
            continue
        exten = H[target_meaning]
        maxim = exten[0][1]*l[possible_signals.index(possible_signal)][possible_meanings.index(exten[0][0])]
        # based on the language and knowledge of meaning structure, reason which meaning can be best
        # used as a proxy for the target meaning using the current signal s
        
        for (i, p) in exten[1:]:
            maxim += p*l[possible_signals.index(possible_signal)][possible_meanings.index(i)]
        # assign probability for signal based on how well it describes the proxy meaning and on the number of
        # common features beween the candidate meaning and proxy meaning
        signal_probs.append(maxim)
    return normalize_probs_basic(signal_probs)


#def s0(target_meaning,language):
#    return s0_memoized(target_meaning,tuple(language))

@functools.lru_cache(maxsize=None)
def s0_memoized(target_meaning,tuple_language):
    language = list(tuple_language)
    signal_probs = []
    for candidate_signal in possible_signals:
        if (target_meaning, candidate_signal) in language:
            signal_probs.append(log(1 - error_probability))
        else:
            signal_probs.append(log(error_probability/(len(possible_signals)-1)))               
    return normalize_logprobs(signal_probs)


def l0(recv_signal,l,context):
    meanings_probs = []
    # consider each possible meaning m as possibly conveying signal recv_signal
    for j in range(len(possible_meanings)):
        m = possible_meanings[j]
        if m == 'nl':
            tot_nl = pm.math.constant(0.2)
            meanings_probs.append(tot_nl / H_0_0_sum)
        elif m in context:
            similarity_m = H[m]
            (i0, p0) = similarity_m[0]
            maxim = T.switch(pm.math.ge(l[possible_signals.index(recv_signal)][possible_meanings.index(i0)],
                                pm.math.constant(0.04)),
                             p0*l[possible_signals.index(recv_signal)][possible_meanings.index(i0)],
                             pm.math.constant(0.001))
            n = -1
            # based on the language and knowledge of meaning structure, reason which meaning is most likely to
            # be expressed using recv_signal as proxy for current candidate meaning m
            p_max = similarity_m[0][1]
            for (i, p) in similarity_m[1:]:
                maxim += T.switch(pm.math.ge(l[possible_signals.index(recv_signal)][possible_meanings.index(i)],
                                    pm.math.constant(0.04)),
                                 p*l[possible_signals.index(recv_signal)][possible_meanings.index(i)],
                                 pm.math.constant(0.001))
                p_max += p
                #maxim += p*l[possible_signals.index(recv_signal)][possible_meanings.index(i)]
                #maxim = pm.math.maximum(maxim, p*l[possible_signals.index(recv_signal)][possible_meanings.index(i)])

            # assign probability for current meaning based on the number of common features with the best proxy
            # meaning, and on how likely the received signal is to express this meaning through the proxy
            meanings_probs.append(maxim/p_max)
        else:
            meanings_probs.append(pm.math.constant(0.0001))
    
    return normalize_probs(meanings_probs)

def l0_basic(recv_signal,l,context):
    meanings_probs = []
    # consider each possible meaning m as possibly conveying signal recv_signal
    for j in range(len(possible_meanings)):
        m = possible_meanings[j]
        # added so as very small probabilities don't lead to pseudo-random extensions (e.g., 0.003 vs 0.03 in a context
        # would result in the meaning with 0.03 being chosen with a >90% chance by literal listener
        if m == 'nl':
            tot_nl = 0.2
            meanings_probs.append(tot_nl / H_0_0_sum)
        elif m in context:
            similarity_m = H[m]
            (i0, p0) = similarity_m[0]
            if l[possible_signals.index(recv_signal)][possible_meanings.index(i0)] >= 0.04:
                maxim = p0*l[possible_signals.index(recv_signal)][possible_meanings.index(i0)]
            else:
                maxim = 0.001
            n = -1
            # based on the language and knowledge of meaning structure, reason which meaning is most likely to
            # be expressed using recv_signal as proxy for current candidate meaning m
            p_max = similarity_m[0][1]
            for (i, p) in similarity_m[1:]:
                p_max += p
                #print(i, end=' ')
                if l[possible_signals.index(recv_signal)][possible_meanings.index(i)] < 0.04:
                    continue
                maxim += p*l[possible_signals.index(recv_signal)][possible_meanings.index(i)]
                #print(maxim)
                #maxim = pm.math.maximum(maxim, p*l[possible_signals.index(recv_signal)][possible_meanings.index(i)])

            # assign probability for current meaning based on the number of common features with the best proxy
            # meaning, and on how likely the received signal is to express this meaning through the proxy
            meanings_probs.append(maxim/p_max)
        else:
            meanings_probs.append(0.0001)
    
    return normalize_probs_basic(meanings_probs)

def l0_literal(recv_signal,l,context):
    meanings_probs = []
    # consider each possible meaning m as possibly conveying signal recv_signal
    for j in range(len(possible_meanings)):
        m = possible_meanings[j]
        if m in context:
            maxim = l[possible_signals.index(recv_signal)][possible_meanings.index(m)]
            
            meanings_probs.append(maxim)
        else:
            meanings_probs.append(0.001)
    
    return normalize_probs_basic(meanings_probs)

# In[35]:
def l0_no_ctx(recv_signal,l):
    meanings_probs = []
    # consider each possible meaning m as possibly conveying signal recv_signal
    for j in range(len(possible_meanings)):
        m = possible_meanings[j]
        if m == 'nl':
            tot_nl = pm.math.constant(0.1)
            #for mn in possible_meanings:
            #    if mn not in context:
            #        tot_nl += l[possible_signals.index(recv_signal)][possible_meanings.index(mn)]
            meanings_probs.append(tot_nl * 0.0002)
            continue
        elif m == 'emp':
            meanings_probs.append(10*l[possible_signals.index(recv_signal)][possible_meanings.index('emp')])
            continue
        similarity_m = H[m]
        (i0, p0) = similarity_m[0]
        maxim = p0*l[possible_signals.index(recv_signal)][possible_meanings.index(i0)]
        n = -1
        # based on the language and knowledge of meaning structure, reason which meaning is most likely to
        # be expressed using recv_signal as proxy for current candidate meaning m
        for (i, p) in similarity_m[1:]:
            maxim += p*l[possible_signals.index(recv_signal)][possible_meanings.index(i)]
            #maxim = pm.math.maximum(maxim, p*l[possible_signals.index(recv_signal)][possible_meanings.index(i)])

        # assign probability for current meaning based on the number of common features with the best proxy
        # meaning, and on how likely the received signal is to express this meaning through the proxy
        meanings_probs.append(maxim)
    
    return normalize_probs(meanings_probs)

#def l0(received_signal,language,context):
#    return l0_memoized(received_signal,tuple(language),tuple(context))

@functools.lru_cache(maxsize=None)
def l0_memoized(received_signal,tuple_language,tuple_context):
    language = list(tuple_language)
    context = list(tuple_context)
    meaning_probs = []
    for candidate_meaning in possible_meanings:
        if candidate_meaning in context and (candidate_meaning, received_signal) in language:
            meaning_probs.append(log(1 - error_probability))
        elif candidate_meaning in context:
            meaning_probs.append(log(error_probability/(len(possible_meanings)-1))) 
        else:
            meaning_probs.append(log(fault_probability/(len(possible_meanings)-1))) 
    return normalize_logprobs(meaning_probs)


# In[36]:
def s1(target_meaning,language,context):
    signal_probs = []
    target_meaning_index = possible_meanings.index(target_meaning)
    for candidate_signal in possible_signals:
        if candidate_signal == 'null':
            #l0_prob_of_target_meaning = pm.math.constant(1 / (len(possible_meanings) - 1))
            l0_prob_of_target_meaning = pm.math.constant(0.001)
        else:
            l0_prob_of_target_meaning = l0(candidate_signal,language,context)[target_meaning_index]  
        signal_probs.append(pow(l0_prob_of_target_meaning, 4))
    return normalize_probs(signal_probs)

def s1_basic(target_meaning,language,context):
    signal_probs = []
    target_meaning_index = possible_meanings.index(target_meaning)
    for candidate_signal in possible_signals:
        if candidate_signal == 'null':
            #l0_prob_of_target_meaning = 1 / (len(possible_meanings) - 1)
            l0_prob_of_target_meaning = 0.001
        else:
            l0_prob_of_target_meaning = l0_basic(candidate_signal,language,context)[target_meaning_index]  
        signal_probs.append(pow(l0_prob_of_target_meaning, 4))
    return normalize_probs_basic(signal_probs)

def s1_literal(target_meaning,language,context):
    signal_probs = []
    target_meaning_index = possible_meanings.index(target_meaning)
    for candidate_signal in possible_signals:
        if candidate_signal == 'null':
            l0_prob_of_target_meaning = 0.001
        else:
            l0_prob_of_target_meaning = l0_literal(candidate_signal,language,context)[target_meaning_index]  
        signal_probs.append(1.5 * l0_prob_of_target_meaning)
    return normalize_probs_basic(signal_probs)


#def s1(target_meaning,language,context):
#    return s1_memoized(target_meaning,tuple(language),tuple(context))

@functools.lru_cache(maxsize=None)
def s1_memoized(target_meaning,tuple_language,tuple_context):
    language = list(tuple_language)
    context = list(tuple_context)
    signal_probs = []
    target_meaning_index = possible_meanings.index(target_meaning)
    for candidate_signal in possible_signals:
        l0_prob_of_target_meaning = 1.5 * l0(candidate_signal,language,context)[target_meaning_index]  
        signal_probs.append(l0_prob_of_target_meaning)
    return normalize_logprobs(signal_probs)

# In[37]:
def l1(recv_signal,l,context):
    meaning_probs = []
    target_signal_index = possible_signals.index(recv_signal)
    for candidate_meaning in possible_meanings:
        if candidate_meaning in context:# and candidate_meaning != 'nl':
            s1_prob_of_received_signal = s1(candidate_meaning,l,context)[target_signal_index]
        else:
            s1_prob_of_received_signal = pm.math.constant(0.001)
        meaning_probs.append(pow(s1_prob_of_received_signal, 4))
    return normalize_probs(meaning_probs)

def l1_basic(recv_signal,l,context):
    meaning_probs = []
    target_signal_index = possible_signals.index(recv_signal)
    for candidate_meaning in possible_meanings:
        #if candidate_meaning == 'nl':
        #    tot_nl = 0
        #    for mn in possible_meanings:
        #        if mn not in context:
        #            tot_nl += l[possible_signals.index(recv_signal)][possible_meanings.index(mn)]
        #    s1_prob_of_received_signal = tot_nl * 1
        if candidate_meaning in context:# and candidate_meaning != 'nl':
            s1_prob_of_received_signal = s1_basic(candidate_meaning,l,context)[target_signal_index]
        else:
            s1_prob_of_received_signal = (0.001)
        meaning_probs.append(pow(s1_prob_of_received_signal, 4))
    return normalize_probs_basic(meaning_probs)

#def l1(target_meaning,language,context):
#    return l1_memoized(target_meaning,tuple(language),tuple(context))

@functools.lru_cache(maxsize=None)
def l1_memoized(received_signal,tuple_language,tuple_context):
    language = list(tuple_language)
    context = list(tuple_context)
    meaning_probs = []
    target_signal_index = possible_signals.index(received_signal)
    for candidate_meaning in possible_meanings:
        if candidate_meaning in context:
            s1_prob_of_received_signal = s1_ext(candidate_meaning,language,context)[target_signal_index]
        else:
            s1_prob_of_received_signal = 0.001
        meaning_probs.append(1.5 * s1_prob_of_received_signal)
    return normalize_logprobs(meaning_probs)


# In[38]:


def wipe_stored_results():
    s0_memoized.cache_clear()
    l0_memoized.cache_clear()
    s1_memoized.cache_clear()


# In[39]:


def produce(language, target_meaning, context):
    if communication:
        signal_probs = s1_basic(target_meaning,language,context)
    else:
        signal_probs = s0_basic(target_meaning,language)
    signal_index = log_roulette_wheel(signal_probs)
    signal = possible_signals[signal_index]
    return signal

# In[50]:


def new_population(popsize, roles):
    population = []
    data_points_l = ([], [])
    data_points_c = ([], [], [])
    for i in range(popsize):
        population.append(([], roles[i], ([], []), ([], [], []), []))
    return population    


# In[51]:


def to_prob(logp):
    prob = []
    for i in logp:
        prob.append(exp(i))
    return prob


# In[182]:


def population_communication(population, rounds, roles):
    pop_type = [0, 1]
    data = []
    all_the_stats = []
    hier_lp = None
    old_alpha_ps = logprhier
    lang_stats_s = []
    lang_stats_h = []
    lambda_stats = []
    all_my_ctxts = []
    alpha_ps = logprhier
    #print(list(map(lambda x: exp(x), alpha_ps)))
    
    meanings_expr = learn_batch_times(possible_meanings, rounds * (len(population) - 1))
    context_elems = {}
    contexts_comms = {}
    
    for j in range(len(population)):
        role = population[j][1]
        if role == 5:
            continue
        contexts_comms_0 = learn_batch_times(contexts[role], rounds)
        times = [(rounds) // len(contexts[role]) +
             (1 if x < (rounds) % len(contexts[role]) else 0)  for x in range(len(contexts[role]))]
        context_elems_0 = {}
        for i in range(len(contexts[role])):
            times_i = learn_batch_times(contexts[role][i][:-1], times[i])
            context_elems_0[str(contexts[role][i])] = times_i
            
        context_elems[j] = context_elems_0
        contexts_comms[j] = contexts_comms_0
    #print(context_elems)
    #print(len(contexts_comms[0]))
    #print(contexts_comms)
            
    success = 0
    ctx_data = []
    strt = 1
    
    for agent in range(len(population)):
        if population[agent][1] == 5:
            speaker_index = agent

    index_go = 0
    success_rate_l = []
    lang_stats = []
    strt = 1
    rounds_l = [rounds]
    for this_listener in range(len(population)):
        success_0 = 0
        this_success_rate = []
        index_go += 1
        if population[this_listener][1] == 5:
            index_go -= 1
            continue
        
        (_, hier_lp) = update_posterior_comm_spk(population[speaker_index], [possible_meanings.index('nl')], [possible_signals.index('null')], [0], rounds_l)
        population[speaker_index] = (hier_lp, population[speaker_index][1], population[speaker_index][2],
                            population[speaker_index][3], hier_lp)
        all_my_ctxts.append(contexts[population[this_listener][1]])
        #if index_go > 1:
        #    # this won't be necessary anymore, prior over theta will be updated by using observed on it maybe?
        #    this_speaker_priors = recalculate_priors_partner(population[speaker_index][0])
        #    population[speaker_index] = (this_speaker_priors, population[speaker_index][1], 
        #                                         population[speaker_index][2], population[speaker_index][3])  
        #print(speaker_index, this_listener)
        for i in range(rounds):
            speaker_language = sample_language_from_t(population[speaker_index][0], 'l', index_go - 1)
            print("Speaker language " + str(speaker_language))
            
            #print(exp(logsumexp(get_languages(population[speaker_index][0]))))
            hearer_type = population[this_listener][1]
        
            random.shuffle(contexts_comms[index_go - 1])
            l_context = contexts_comms[index_go - 1].pop()

            # pick a random meaning that has to be expressed (o)
            random.shuffle(context_elems[index_go - 1][str(l_context)])
            meaning = 'nl'
            #print(context_elems[hearer_type][str(l_context)])
            while meaning == 'nl':
                meaning = context_elems[index_go - 1][str(l_context)].pop()

            # context is set as identical to that of the listener
            s_context = copy.deepcopy(l_context)
            speaker_signal = produce(speaker_language, meaning, s_context)
            value_signal_probabs = s1_basic(meaning, speaker_language, s_context)
            print("To express meaning " + str(meaning) + " in context " + str(l_context) +
                  " speaker chose signal " + str(speaker_signal) + ", when probabilities where " +
                  str(value_signal_probabs))

            hearer_language = sample_language_from_t(population[this_listener][0], 'l', -1)
            print("Hearer language " + str(hearer_language))

            if communication:
                meaning_probs = l1_basic(speaker_signal, hearer_language, l_context)
            else:
                meaning_probs = l0_basic(speaker_signal, hearer_language, l_context)
            
            if speaker_signal == 'null':
                chosen_meaning = 'nl'
            else:
                chosen_meaning = possible_meanings[log_roulette_wheel(meaning_probs)]

            while chosen_meaning not in l_context:
                chosen_meaning = possible_meanings[log_roulette_wheel(meaning_probs)]
                
            print("Hearer chose meaning " + str(chosen_meaning) + ", where probabilities where " + 
                 str(meaning_probs))
            update = []
            if chosen_meaning == meaning:
                update = 2 * [possible_meanings.index(meaning)]
                success_0 += 1
                success += 1
            else:
                for one_meaning in l_context:
                    if one_meaning != chosen_meaning and one_meaning != 'nl':
                        update.extend(1 * [possible_meanings.index(one_meaning)])
                        
            #print("Update for listener ", one_meaning, speaker_signal, l_context)
            if speaker_signal != 'null':
                (new_comm, language_logprobs) = update_posterior_comm_lst(population[this_listener], 
                                                [possible_meanings.index(meaning)],
                                                [possible_signals.index(speaker_signal)],
                                                [possible_contexts.index(l_context)])
                population[this_listener] = (language_logprobs, population[this_listener][1],
                                                population[this_listener][2], new_comm, population[this_listener][4])

            data.append((meaning, speaker_signal))
        
            #language_logprobs = update_posterior_comm_speaker(population[speaker_index][0], meaning_list, signal_list)
            if chosen_meaning != 'nl':
                (one_new_comm, hier_lp) = update_posterior_comm_spk(population[speaker_index], 
                                1 * [possible_meanings.index(chosen_meaning)],
                                1 * [possible_signals.index(speaker_signal)],
                                1 * [possible_contexts.index(l_context)], rounds_l)
                population[speaker_index] = (hier_lp, population[speaker_index][1], population[speaker_index][2],
                                         one_new_comm, hier_lp)
            one_new_comm, new_comm = [], []
            
            #old_alpha_ps = alpha_ps
            #alpha_ps = get_alpha(hier_lp)
            #print(list(map(lambda x: exp(x), alpha_ps)))
            print("Success rate: " + str(success_0/(i + 1)))
            this_success_rate.append(success_0/(i + 1))
            
            #ctx_data.append(list(population[speaker_index][0]['t'+str(index_go)]))
            lang_stats_s.append(speaker_language)
            lang_stats_h.append(hearer_language)
            lambda_stats.append(sample_language_from_t(population[speaker_index][0], 'λ', -1))
            print("Starting round " + str(i + 1))
            # 33, [50], [33, 50], 26, (33+26), [33, 50, 26], [33, 26, 50]
            if i == rounds - 1 and rounds_l[0] == rounds:
                rounds_l = [len(population[speaker_index][3][0]), rounds]
            elif i == rounds - 1:
                rounds_l.append(len(population[speaker_index][3][0]) - sum(rounds_l) + rounds)
                rounds_l[-1], rounds_l[-2] = rounds_l[-2], rounds_l[-1]
            
            strt = 0
            
        #print("next listener")
        #lambda_stats.append(sample_language_from_t(population[speaker_index][0], 'λ', -1))
        success_rate_l.extend(this_success_rate)
        save_partial([lang_stats_s, lang_stats_h, lambda_stats, all_my_ctxts], sys.argv[1], index_go - 1)
        
    success_rate = success/(rounds * (len(population) - 1))
    all_the_stats.append([lang_stats_s, lang_stats_h, lambda_stats, all_my_ctxts])
    return data, success_rate, success_rate_l, all_the_stats


# In[200]:


def language_stats(posteriors):
    stats = [0, 0, 0, 0, 0]
    posteriors_n = []
    for i in range(len(posteriors)):
        poster = list(posteriors[i][0]['l'])
        posteriors_n.append(poster)
    m = {}
    total = 0
    for p in posteriors_n:
        for i in range(len(p)):
            stats[languagetypes1[p[i]]] += 1
            total += 1
            #stats[language_types[i]] += exp(p[i]) / len(posteriors)
    for i in range(len(stats)):
        stats[i] /= total
    return stats

def context_stats_old(posteriors):
    stats1 = [0., 0., 0.]
    stats2 = [0., 0., 0.]
    posteriors_n = []
    for i in range(len(posteriors)):
        if posteriors[i][1] == 5:
            posteriors_n.append(get_langs(posteriors[i][0]))
    m = {}
    for p in posteriors_n:
        for i in range(len(p)):
            stats1[possible_languages[i][1]] += exp(p[i]) / len(posteriors_n)
            #stats2[possible_languages[i][2]] += exp(p[i]) / len(posteriors_n)
    return (stats1)

def context_stats(posteriors):
    stats1 = [0., 0., 0.]
    stats2 = [0., 0., 0.]
    stats3 = [0., 0., 0.]

    p = get_langs(posteriors[0])
    for i in range(len(p)):
        stats1[possible_languages[i][1]] += exp(p[i])
    
    p = get_langs(posteriors[1])
    for i in range(len(p)):
        stats2[possible_languages[i][1]] += exp(p[i])
        
    p = get_langs(posteriors[2])
    for i in range(len(p)):
        stats3[possible_languages[i][1]] += exp(p[i])
    return (stats1, stats2, stats3)

def print_top_langs(population):
    population_new = []
    for i in range(len(population)):
        population_new.append(get_langs(population[i][0]))
    m = {}
    for i in range(len(population_new[0])):
        m[i] = (population_new[0][i] + population_new[1][i] + population_new[2][i]) / 3
        m[i] = population_new[-1][i]
    sorted_m = sorted(m.items(), key=lambda kv: kv[1], reverse=True)
    i = 0
    for (a, b) in sorted_m:
        print(str(possible_languages[a]) + " " + str(exp(b)))
        i += 1
        if i == 5:
            print("----------------------------------")
            return

def print_top_langs_test(population):
    population_new = []
    for i in range(1):
        population_new.append(get_langs(population))

    m = {}
    posterior = population_new[0]
    for i in range(len(posterior)):
        m[i] = posterior[i]
    sorted_m = sorted(m.items(), key=lambda kv: kv[1], reverse=True)
    i = 0
    for (a, b) in sorted_m:
        print(str(possible_languages[a]) + " " + str((b)) + " " + str(a))
        i += 1
        if i == 15:
            print("----------------------------------")
            return

#(logpriors_alphas, roles[i], ([], []), ([], [], []), logprhier)
def join_pops(target_pop, migr_pop):
    sep = len(target_pop)
    for agent in migr_pop:
        if agent[1] != 5:
            target_pop.append(agent)
    return (target_pop, len(target_pop) - 1)
        
# use theta only when generalizing to new partners (priors) and inferred context-type for the rest?
#    - that might entail having a structure in the order of interactions (i.e., interact with agents in turn)
# how to transmit theta from one generation to the next?
#    - maybe have new agents in the learning phase update all the context-type parameters in the same way (like
#      upd_comm_lst but with summing over contexts as is done in upd_comm_spk)?
#    - maybe just keep learning of languages in the learning phase as it is and have agents learn not the context-type 
#      parameters, but the hyperparamter theta (like upd_comm_lst but with summing over contexts and context-types
#      as is done in upd_alpha) after learning the languages, then update hypotheses learned with context-type inferences
#    - maybe have theta be shared across generations?
# should you transmit the context-type that the speaker used for designing the utterance? -> prob not
# should you transmit the intended meaning or the meaning chosen by the listener? -> prob intended meaning
# maybe make agents have fixed listener roles throughout the simulation?

def simulation_contact(generations, rounds, comm_div, bottleneck, popsize, data, condition, popul=None):
    if not popul:
        population = new_population(popsize, condition)
    else:
        population = popul
        
    data, success, success_l, ctx_data = population_communication(population, rounds, comm_div, condition)
    success_rates.append(success)
    success_rates_rounds.append(success_l)
    print(data)
        
    stats.append(language_stats(population))
    ctx_stats.append(ctx_data)
    #print_top_langs(population)
    if turnover:
        population = new_population(popsize, condition)
    print("Done!")
    
    if generations > 0:
        for i in range(generations):
            #print_top_langs((population))
            for j in range(popsize):
                learn_points = learn_batch_times(data, bottleneck)
                actually_learned_m = []
                actually_learned_s = []
                for k in range(bottleneck):
                    random.shuffle(learn_points)
                    meaning, signal = learn_points.pop()
                    actually_learned_m.append(possible_meanings.index(meaning))
                    actually_learned_s.append(possible_signals.index(signal))
                (lrn_points, upd_alphas) = update_posterior_lrn(population[j], actually_learned_m, actually_learned_s)
                population[j] = (upd_alphas, population[j][1], lrn_points, population[j][3], population[j][4])
                

            #print_top_langs((population))
            data, success, success_l, langs_h, langs_s, lamb_s = population_communication(population, rounds, comm_div, condition)
            success_rates.append(success)
            success_rates_rounds.append(success_l)
            print(data)

            stats.append(language_stats(population))
            ctx_stats.append(ctx_data)
            #print_top_langs(population)
            if turnover and i != generations - 1:
                population = new_population(popsize, condition)
            print("Done!")
        
    return stats, ctx_stats, success_rates_rounds, data
        
def simulation(generations, rounds, bottleneck, popsize, data, condition):
    stats = []
    ctx_stats = []
    success_rates = []
    success_rates_rounds = []
    population = new_population(popsize, condition)

    for i in range(generations):
        #print_top_langs((population))
        for j in range(popsize):
            learn_points = learn_batch_times(data, bottleneck)
            actually_learned_m = []
            actually_learned_s = []
            for k in range(bottleneck):
                random.shuffle(learn_points)
                meaning, signal = learn_points.pop()
                actually_learned_m.append(possible_meanings.index(meaning))
                actually_learned_s.append(possible_signals.index(signal))
            (lrn_points, upd_alphas) = update_posterior_lrn(population[j], actually_learned_m, actually_learned_s)
            population[j] = (upd_alphas, population[j][1], lrn_points, population[j][3], population[j][4])
            print(sample_language_from_t(upd_alphas, 'l', -1))
        
        #print_top_langs((population))
        data, success, success_l, this_gen_stats = population_communication(population, rounds, condition)
        success_rates.append(success)
        success_rates_rounds.append(success_l)
        print(data)
        
        #stats.append(language_stats(population))
        ctx_stats.append(this_gen_stats)
        #print_top_langs(population)
        if turnover:
            population = new_population(popsize, condition)
        print("Done!")
    #save_population(population)
                                   
    return stats, ctx_stats, success_rates_rounds, data

def plot_single_run(result):
    proportion_degenerate = []
    proportion_holistic = []
    proportion_other = []
    proportion_compositional = []
    proportion_one_feature = []
    for i in range(len(result)):
        proportion_degenerate.append(result[i][0])
        proportion_holistic.append(result[i][1])
        proportion_other.append(result[i][2])
        proportion_compositional.append(result[i][3])
        proportion_one_feature.append(result[i][4])

    plt.plot(proportion_degenerate, color='orange', label='degenerate')
    plt.plot(proportion_holistic, color='green', label='holistic')
    plt.plot(proportion_other, color='purple', label='other')
    plt.plot(proportion_compositional, color='grey', label='compositional')
    plt.plot(proportion_one_feature, color='blue', label='one_feature_only')
    plt.xlabel('generations')
    plt.ylabel('proportion')
    plt.ylim([0,1])
    plt.legend()
    plt.grid()
    
def plot_single_run_ctx(result):
    proportion_shape = []
    proportion_mixed = []
    for i in range(len(result)):
        proportion_shape.append(result[i][0])
        proportion_mixed.append(result[i][1])

    plt.plot(proportion_shape, color='green', label='shape-different')
    plt.plot(proportion_mixed, color='purple', label='mixed')
    plt.xlabel('generations')
    plt.ylabel('proportion')
    plt.ylim([0,1])
    plt.legend()
    plt.grid()


# In[201]:


def plot_batch(results):

    average_degenerate = []
    average_holistic = []
    average_other = []
    average_compositional = []
    average_one_value = []

    for i in range(len(results[0])):
        total_degenerate = 0
        total_holistic = 0
        total_other = 0
        total_compositional = 0
        total_one_value = 0
        for result in results:
            total_degenerate += result[i][0]
            total_holistic += result[i][1]
            total_other += result[i][2]
            total_compositional += result[i][3]
            total_one_value += result[i][4]
        average_degenerate.append(total_degenerate / len(results))
        average_holistic.append(total_holistic / len(results))
        average_other.append(total_other / len(results))
        average_compositional.append(total_compositional / len(results))
        average_one_value.append(total_one_value / len(results))

    plt.plot(average_degenerate, color='orange', label='degenerate')
    plt.plot(average_holistic, color='green', label='holistic')
    plt.plot(average_compositional, color='purple', label='compositional')
    plt.plot(average_other, color='grey', label='other')
    plt.plot(average_one_value, color='blue', label='one_feature_only')
    plt.xlabel('generations')
    plt.ylabel('proportion')
    plt.ylim([-0.01,1.01])
    plt.legend()
    plt.grid()
    
def plot_batch_ctx_smol(results, agent):
    
    average_shape = []
    average_mixed = []
    print(results)

    for i in range(len(results[0])):
        total_shape = 0
        total_mixed = 0
        for result in results:
            total_shape += result[i][agent][0]
            total_mixed += result[i][agent][1]
        average_shape.append(total_shape / len(results))
        average_mixed.append(total_mixed / len(results))

    plt.plot(average_shape, color='orange', label='shape-different')
    plt.plot(average_mixed, color='green', label='mixed')
    plt.xlabel('generations')
    plt.ylabel('proportion')
    plt.ylim([-0.01,1.01])
    plt.legend()
    plt.grid()

def plot_batch_ctx(results, agent):
    
    average_shape = []
    average_colour = []
    average_mixed = []

    for i in range(len(results[0])):
        total_shape = 0
        total_colour = 0
        total_mixed = 0
        for result in results:
            total_shape += result[i][agent][0]
            total_colour += result[i][agent][2]
            total_mixed += result[i][agent][1]
        average_shape.append(total_shape / len(results))
        average_colour.append(total_colour / len(results))
        average_mixed.append(total_mixed / len(results))

    plt.plot(average_shape, color='orange', label='shape-different 0')
    plt.plot(average_colour, color='blue', label='colour-different 2')
    plt.plot(average_mixed, color='green', label='mixed 1')
    plt.xlabel('generations')
    plt.ylabel('proportion')
    plt.ylim([-0.01,1.01])
    plt.legend()
    plt.grid()

def plot_batch_hier(results, agent):
    
    average_shape = []
    average_mixed = []

    for i in range(len(results[0])):
        total_shape = 0
        total_mixed = 0
        for result in results:
            total_shape += result[i][agent][0]
            total_mixed += result[i][agent][1]
        average_shape.append(total_shape / len(results))
        average_mixed.append(total_mixed / len(results))

    plt.plot(average_shape, color='orange', label='shape-different')
    plt.plot(average_mixed, color='green', label='mixed')
    plt.xlabel('generations')
    plt.ylabel('proportion')
    plt.ylim([-0.01,1.01])
    plt.legend()
    plt.grid()
    
def plot_success(results):
    
    average_success = []
    for i in range(len(results[0])):
        total_success = 0
        for result in results:
            total_success += result[i]
        average_success.append(total_success / len(results))
    plt.plot(average_success, color='purple', label='success ratio')
    plt.xlabel('generations')
    plt.ylabel('proportion')
    plt.ylim([-0.01,1.01])
    plt.legend()
    plt.grid()
    
def plot_success_rounds(results):
    
    average_success = []
    print(results)
    for i in range(len(results[0])):
        total_success = []
        for result in results:
            total_success.append(result[i])
        average_success.append(sum(total_success) / len(results))
    plt.plot(average_success, color='purple', label='success ratio')
    plt.xlabel('rounds')
    plt.ylabel('proportion')
    plt.ylim([-0.01,1.01])
    plt.legend()
    plt.grid()

def plot_batch2(results, avg=1):

    average_degenerate = []
    average_holistic = []
    average_other = []
    average_compositional = []
    average_one_value = []
    reset = avg

    total_degenerate = 0
    total_holistic = 0
    total_other = 0
    total_compositional = 0
    total_one_value = 0
    
    i = 0

    for result in results:
        total_degenerate += result[i][0]
        total_holistic += result[i][1]
        total_other += result[i][2]
        total_compositional += result[i][3]
        total_one_value += result[i][4]

    average_degenerate.append(total_degenerate / (len(results)))
    average_holistic.append(total_holistic / (len(results)))
    average_other.append(total_other / (len(results)))
    average_compositional.append(total_compositional / (len(results)))
    average_one_value.append(total_one_value / (len(results)))
        
    total_degenerate = 0
    total_holistic = 0
    total_other = 0
    total_compositional = 0
    total_one_value = 0

    for i in range(len(results[0])):
        for result in results:
            total_degenerate += result[i][0]
            total_holistic += result[i][1]
            total_other += result[i][2]
            total_compositional += result[i][3]
            total_one_value += result[i][4]
        reset -= 1
        if reset == 0:
            average_degenerate.append(total_degenerate / (len(results) * avg))
            average_holistic.append(total_holistic / (len(results) * avg))
            average_other.append(total_other / (len(results) * avg))
            average_compositional.append(total_compositional / (len(results) * avg))
            average_one_value.append(total_one_value / (len(results) * avg))
            reset = avg
            total_degenerate = 0
            total_holistic = 0
            total_other = 0
            total_compositional = 0
            total_one_value = 0

    plt.plot(average_degenerate, color='orange', label='degenerate')
    plt.plot(average_holistic, color='green', label='holistic')
    plt.plot(average_compositional, color='purple', label='compositional')
    plt.plot(average_other, color='grey', label='other')
    plt.plot(average_one_value, color='blue', label='one_feature_only')
    plt.xlabel('generations')
    plt.ylabel('proportion')
    plt.ylim([-0.01,1.01])
    plt.legend()
    plt.grid()
    
    
def plot_bar(results_l, vals, last=50):

    average_degenerate = []
    average_holistic = []
    average_other = []
    average_compositional = []
    average_one_value = []
    
    ind = list(map(lambda a: a[0], enumerate(vals)))
    
    for results in results_l:
        total_degenerate = 0
        total_holistic = 0
        total_other = 0
        total_compositional = 0
        total_one_value = 0

        for i in range(len(results[0])):
            if len(results[0]) - i > last:
                continue
            for result in results:
                total_degenerate += result[i][0]
                total_holistic += result[i][1]
                total_other += result[i][2]
                total_compositional += result[i][3]
                total_one_value += result[i][4]

        average_degenerate.append(total_degenerate / (len(results) * last))
        average_holistic.append(total_holistic / (len(results) * last))
        average_other.append(total_other / (len(results) * last))
        average_compositional.append(total_compositional / (len(results) * last))
        average_one_value.append(total_one_value / (len(results) * last))
    
    average_degenerate = np.array(average_degenerate)
    average_holistic = np.array(average_holistic)
    average_other = np.array(average_other)
    average_compositional = np.array(average_compositional)
    average_one_value = np.array(average_one_value)

    plt.bar(ind, average_degenerate, color='orange', label='degenerate')
    plt.bar(ind, average_holistic, color='green', label='holistic', bottom=average_compositional+average_other+average_one_value+average_degenerate)
    plt.bar(ind, average_compositional, color='purple', label='compositional', bottom=average_degenerate+average_one_value)
    plt.bar(ind, average_other, color='grey', label='other', bottom=average_one_value+average_degenerate+average_compositional)
    plt.bar(ind, average_one_value, color='blue', label='one-feature-only', bottom=average_degenerate)
    
    plt.xticks(ind, vals)

    plt.ylabel('proportion')
    plt.ylim([-0.01,1.01])
    plt.legend()
    plt.grid()
    


# In[202]:

def save_population(pop_t, name):
    pop = 'population_' + name
    
    with open(pop, 'wb') as fp:
        pickle.dump(pop_t, fp)
        
    return

def load_population(name):
    pop = 'population_' + name
    
    with open(pop, 'rb') as fp:
        pop_t = pickle.load(fp)
        
    return pop_t

def save_partial(ctx_t, name, step):
    ctx = 'ctx_' + name + str(step)
    
    with open(ctx, 'wb') as fp:
        pickle.dump(ctx_t, fp)
        
    return

def save_all(stats_t, ctx_t, success_t, name):
    ctx = 'ctx_' + name
    stats = 'stats_' + name
    success = 'success_' + name

    with open(ctx, 'wb') as fp:
        pickle.dump(ctx_t, fp)
        
    with open(stats, 'wb') as fp:
        pickle.dump(stats_t, fp)
        
    with open(success, 'wb') as fp:
        pickle.dump(success_t, fp)
        
    return
        
def load_all(name):
    ctx = 'ctx_' + name
    stats = 'stats_' + name
    success = 'success_' + name

    with open(ctx, 'rb') as fp:
        ctx_t = pickle.load(fp)
        
    with open(stats, 'rb') as fp:
        stats_t = pickle.load(fp)
        
    with open(success, 'rb') as fp:
        success_t = pickle.load(fp)

    return stats_t, ctx_t, success_t



# In[637]:


# In[ ]:



# In[203]:


#logprhier = [log(0.8), log(0.1), log(0.05), log(0.04), log(0.01)]
logprhier = [log(1/7), log(1/7), log(1/7), log(1/7), log(1/7), log(1/7), log(1/7)]
#logprhier = [log(1/4), log(1/4), log(1/4), log(1/4)]
#logprhier = [log(1/5), log(1/5), log(1/5), log(1/5), log(1/5)]
print(logprhier)


# In[204]:


H, possible_meanings, possible_signals, possible_contexts, contexts = setup_language_space(1.3,0.12)
#toy_priors = get_toy_priors()
#possiblelanguages1, logpriors1, languagetypes1 = prepare_languages_2_2(toy_priors)
#language_types_old = recalculate_language_types(possiblelanguages1)
#possible_languages, logpriors, language_types = prepare_context_aware_model(possiblelanguages1, logpriors1, languagetypes1,2)
#possible_joints, logpriors_alphas, language_types_alphas = prepare_context_aware_alpha(possiblelanguages1, 
#                                                                                logpriors1, languagetypes1,2)

error_probability = 0.06
fault_probability = 0.01
H_0_0_sum = sum(map(lambda x: x[1], H[(0,0)]))


# In[ ]:



theano.config.compute_test_value = 'ignore'
wipe_stored_results()
stats_t = []
ctx_stats_t = []
success_t = []
initial = [((0,0), 'a'), ((2,0), 'b'), ('emp', 'c')]
#initial = [('02', 'a'), ('03', 'null'), ('12', 'null'), ('13', 'b')]
#initial = [('03', 'aa'), ('04', 'ab'), ('05', 'ac'), ('13', 'bb'), ('14', 'ba'), ('15', 'bc'), ('23', 'cc'), ('24', 'cb'), ('25', 'ca')]
#initial = [('03', 'aa'), ('04', 'bc'), ('05', 'ca'), ('13', 'bb'), ('14', 'ba'), ('15', 'ab'), ('23', 'ac'), ('24', 'cb'), ('25', 'cc')]
#initial = [('02', 'aa'), ('03', 'ac'), ('04', 'ab'), ('12', 'ba'), ('13', 'bb'), ('14', 'bc')]
#initial = [('02', 'aa'), ('03', 'aa'), ('04', 'aa'), ('12', 'bb'), ('13', 'bb'), ('14', 'bb')]
#initial = [('02', 'aa'), ('03', 'ab'), ('04', 'ac'), ('12', 'ba'), ('13', 'bb'), ('14', 'bc')]
communication = True
turnover = True
condition = [0, 1, 2, 5]
load = False    
# difference between bottleneck and rounds may be important for inter-generational transmission stability
    
if load:
    (comm, delim) = join_pops(load_population('pop_trg_1'), load_population('pop_src_1'))

#lang_stats, ctx_stats, success, final_data = simulation(30, 30, 2, 65, 5, initial, condition)
lang_stats, ctx_stats, success, final_data = simulation(1, 40, 30, 4, initial, condition)
#lang_stats, ctx_stats, success, final_data = simulation_contact(0, 2, delim, 1, len(comm), initial, condition, popul=comm)
#lang_stats, ctx_stats, final_data = simulation(50, 50, 20, 2, initial, condition)

save_all(lang_stats, ctx_stats, success, sys.argv[1])


# In[ ]:





# In[ ]:




