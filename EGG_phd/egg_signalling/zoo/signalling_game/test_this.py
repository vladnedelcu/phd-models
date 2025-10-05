#!/usr/bin/env python
import random
import itertools
from itertools import combinations
import numpy as np

class graph:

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
                    ctxts.append([self.possible_meanings[i], self.possible_meanings[j]])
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
        g = graph(len(possible_meanings), possible_meanings)
        for context in partner:
            g.add_edge(possible_meanings.index(context[0]), possible_meanings.index(context[1]))

        g.mutate_symmetric(diff)
        others[i+1] = g.get_edges()
    return others

def generate_contexts_by_meanings(dimensions, needed):
    list_of_dims = [range(1, elem + 1) for elem in dimensions]
    all_meanings = list(itertools.product(*list_of_dims))
    meanings_g1 = all_meanings[:len(all_meanings)//4]
    meanings_g2 = all_meanings[3*len(all_meanings)//4:]
    select_ctxts = list(itertools.combinations(meanings_g1, 2)) + list(itertools.combinations(meanings_g2, 2))
    return random.sample(select_ctxts, k = needed)
    
partner = generate_contexts_by_meanings([20,20], 4000)

list_of_dims = [range(1, elem + 1) for elem in [20, 20]]
possible_meanings = list(itertools.product(*list_of_dims))

#partner = [[(1, 3), (2, 3)],[(1, 3), (2, 1)],[(2, 2), (2, 3)],[(2, 2), (2, 1)]]
#partner = [[(0, 3), (2, 3), 'nl'],[(0, 3), (2, 1), 'nl'],[(0, 1), (2, 3), 'nl'],[(0, 1), (2, 1), 'nl']]
contexts = generate_pseudorandom_contexts(partner, 2, 2000, possible_meanings)
print(np.array(contexts[0]))
print(len(contexts[0]), len(contexts[1]), len(contexts[2]))
print(311//2)
