# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional

import numpy as np
import torch
from collections import defaultdict
from functools import lru_cache
from scipy import ndimage
from math import log2, exp, sqrt

from egg.core.util import move_to


def compute_binomial(n, k):
    """
    A fast way to calculate binomial coefficients by Andrew Dalke.
    See http://stackoverflow.com/questions/3025162/statistics-combinations-in-python
    """
    if 0 <= k <= n:
        ntok = 1
        ktok = 1
        for t in range(1, min(k, n - k) + 1):
            ntok *= n
            ktok *= t
            n -= 1
        return ntok // ktok
    else:
        return 0


def compute_baseline_accuracy(num_dist, symbols, *dims):
    final = []
    for num_dim in dims:
        result = 0
        for j in range(num_dist + 1):
            probability = 1 / (j + 1)
            number_of_equal_dist = compute_binomial(num_dist, j)
            equal_dist = (1 / num_dim) ** (symbols * j)
            diff_dist = ((num_dim - 1) / num_dim) ** (symbols * (num_dist - j))
            result += probability * number_of_equal_dist * equal_dist * diff_dist
        final.append(result)

    return [round(elem, 4) * 100 for elem in final]


def entropy_dict(freq_table):
    H = 0
    n = sum(v for v in freq_table.values())

    for m, freq in freq_table.items():
        p = freq_table[m] / n
        H += -p * np.log(p)
    return H / np.log(2)


def entropy(elems):
    from collections import defaultdict

    freq_table = defaultdict(float)

    for m in elems:
        m = _hashable_tensor(m)
        freq_table[m] += 1.0

    return entropy_dict(freq_table)


def _hashable_tensor(t):
    if isinstance(t, tuple):
        return t
    if isinstance(t, int):
        return t

    try:
        t = t.item()
    except:
        t = tuple(t.view(-1).tolist())
    return t


def mutual_info(xs, ys):
    e_x = entropy(xs)
    e_y = entropy(ys)

    xys = []

    for x, y in zip(xs, ys):
        xy = (_hashable_tensor(x), _hashable_tensor(y))
        xys.append(xy)

    e_xy = entropy(xys)

    return e_x + e_y - e_xy


def compute_mi_input_msgs(sender_inputs, messages):
    num_dimensions = len(sender_inputs[0])
    each_dim = [[] for _ in range(num_dimensions)]
    result = []
    for i, _ in enumerate(each_dim):
        for vector in sender_inputs:
            each_dim[i].append(vector[i])  # only works for 1-D sender inputs

    for i, dim_list in enumerate(each_dim):
        result.append(round(mutual_info(messages, dim_list), 4))

    print(
        f"| Entropy for each dimension of the input vectors = {[entropy(elem) for elem in each_dim]}"
    )
    print(f"| H(msg) = {entropy(messages)}")
    print(f"| MI = {result}")


def dump_sender_receiver(
    game: torch.nn.Module,
    dataset: "torch.utils.data.DataLoader",
    gs: bool,
    mode: str,
    device: Optional[torch.device] = None,
):
    """
    A tool to dump the interaction between Sender and Receiver
    :param game: A Game instance
    :param dataset: Dataset of inputs to be used when analyzing the communication
    :param gs: whether Gumbel-Softmax relaxation was used during training
    :param variable_length: whether variable-length communication is used
    :param device: device (e.g. 'cuda') to be used
    :return:
    """
    train_state = game.training  # persist so we restore it back
    game.eval()

    device = device if device is not None else common_opts.device

    sender_inputs, messages, receiver_inputs, receiver_outputs = [], [], [], []
    labels = []

    with torch.no_grad():
        for batch in dataset:
            # by agreement, each batch is (sender_input, labels) plus optional (receiver_input)
            sender_input = move_to(batch[0], device)
            receiver_input = None if len(batch) == 2 else move_to(batch[2], device)
            aux_input = move_to(batch[3], device)

            message, _ = game.sender(sender_input)
            
            aux_list = aux_input.tolist()
            assert (
                len(set(aux_list)) == 1
            ), f"Data not equally divided between agents"
        

            # Under GS, the only output is a message; under Reinforce, two additional tensors are returned.
            # We don't need them.
            #if not gs:
            #    message = message[0]

            output = game.receivers[aux_list[0]](message, receiver_input)
            #if not gs:
            #    output = output[0]

            if batch[1] is not None:
                labels.extend(batch[1])

            if isinstance(sender_input, list) or isinstance(sender_input, tuple):
                sender_inputs.extend(zip(*sender_input))
            else:
                sender_inputs.extend(sender_input)

            if receiver_input is not None:
                receiver_inputs.extend(receiver_input)

            #if gs:
            message = message.argmax(
                dim=-1
            )  # actual symbols instead of one-hot encoded

            if mode != "gs":
                messages.extend(message)
                receiver_outputs.extend(output)
            else:
                # A trickier part is to handle EOS in the messages. It also might happen that not every message has EOS.
                # We cut messages at EOS if it is present or return the entire message otherwise. Note, EOS id is always
                # set to 0.

                for i in range(message.size(0)):
                    #print(message)
                    
                    eos_positions = (message[i, :] == 0).nonzero()
                    message_end = (
                        eos_positions[0].item() if eos_positions.size(0) > 0 else -1
                    )
                    assert message_end == -1 or message[i, message_end] == 0
                    
                    #message_end = -1
                    if message_end < 0:
                        messages.append(message[i, :])
                    else:
                        messages.append(message[i, : message_end + 1])

                    receiver_outputs.append(output[i, message_end, ...])

    game.train(mode=train_state)

    return sender_inputs, messages, receiver_inputs, receiver_outputs, labels

def get_word_labels(
    game: torch.nn.Module,
    dataset: "torch.utils.data.DataLoader",
    gs: bool,
    mode: str,
    device: Optional[torch.device] = None,
):
    """
    A tool to dump the interaction between Sender and Receiver
    :param game: A Game instance
    :param dataset: Dataset of inputs to be used when analyzing the communication
    :param gs: whether Gumbel-Softmax relaxation was used during training
    :param variable_length: whether variable-length communication is used
    :param device: device (e.g. 'cuda') to be used
    :return:
    """
    train_state = game.training  # persist so we restore it back
    game.eval()

    device = device if device is not None else common_opts.device

    messages = []
    messages_flat = []
    labels = []

    with torch.no_grad():
        for batch in dataset:
            # by agreement, each batch is (sender_input, labels) plus optional (receiver_input)
            sender_input = move_to(batch[0], device)
            receiver_input = None if len(batch) == 2 else move_to(batch[2], device)

            message, _ = game.sender(sender_input)

            # Under GS, the only output is a message; under Reinforce, two additional tensors are returned.
            # We don't need them.
            #if not gs:
            #    message = message[0]
            
            game.receivers[-1](message, receiver_input)

            if batch[1] is not None:
                labels.extend(batch[1])

            #if gs:
            message = message.argmax(
                dim=-1
            )  # actual symbols instead of one-hot encoded
            #print(message)

            if mode == "ffw" or mode == "sym" or mode == "otp":
                messages.extend(message)
            elif mode == "gs":
                for i in range(message.size(0)):
                    #print(message)
                    
                    eos_positions = (message[i, :] == 0).nonzero()
                    message_end = (
                        eos_positions[0].item() if eos_positions.size(0) > 0 else -1
                    )
                    assert message_end == -1 or message[i, message_end] == 0
                    
                    #message_end = -1
                    if message_end <= 0:
                        messages.append(message[i, :])
                    else:
                        messages.append(message[i, : message_end])

            else:
                # A trickier part is to handle EOS in the messages. It also might happen that not every message has EOS.
                # We cut messages at EOS if it is present or return the entire message otherwise. Note, EOS id is always
                # set to 0.

                for i in range(message.size(0)):
                    '''
                    eos_positions = (message[i, :] == 0).nonzero()
                    message_end = (
                        eos_positions[0].item() if eos_positions.size(0) > 0 else -1
                    )
                    '''
                    message_end = -1
                    if message_end < 0:
                        messages.append(message[i, :])
                    elif message_end == 0:
                        messages.append(message[i, :])
                    else:
                        messages.append(message[i, : message_end])
                    messages_flat.append(messages[-1][0].item())

    game.train(mode=train_state)

    return messages
    
CACHE_SIZE = 2**23 # 2**23 requires up to 5 - 10 GB RAM

class Space:

    '''
    A Space object is initialized with the following arguments:

    shape (tuple) : The height and width of the space.

    rotational_invariance (bool) : Codelengths are calculated based
    on the number of possible positions a rectangle can take in the
    space. This setting determines whether or not rotations are
    included in that calculation. The original Fass & Feldmen
    method sets this to True.
    
    max_exhaustive_size (int) : The maximum chunk size that will be
    evaluated exhaustively. Larger chunks will be evaluated by beam
    search. The chunk size is the number of rectangles that a chunk
    (contiguous region) is composed of after initial dissection.
    
    max_beam_width (int) : The width of the beam used in beam
    searches. Larger values are more likely to find the optimal
    solution but take longer to run.
    '''

    hole_struct = np.ones((3, 3), dtype=int)

    def __init__(self, shape, rotational_invariance=True, max_exhaustive_size=16, max_beam_width=2, solutions_file=None):
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise ValueError('shape should be a tuple containing the height and width')
        if not isinstance(shape[0], int) or shape[0] < 1:
            raise ValueError('height must be positive integer')
        self.height = shape[0]
        
        if not isinstance(shape[1], int) or shape[1] < 1:
            raise ValueError('width must be postive integer')
        self.width = shape[1]
        self.shape = (self.height, self.width)
        self.size = self.height * self.width
        
        if not isinstance(rotational_invariance, bool):
            raise ValueError('rotational_invariance must be boolean')
        self.rotational_invariance = rotational_invariance
        
        if max_exhaustive_size is not None:
            if not isinstance(max_exhaustive_size, int) or max_exhaustive_size < 0 or max_exhaustive_size > self.size:
                raise ValueError('max_exhaustive_size must be integer between 0 and %i' % self.size)
            self.max_exhaustive_size = max_exhaustive_size
        else:
            self.max_exhaustive_size = self.size
        
        if not isinstance(max_beam_width, int) or max_beam_width < 1:
            raise ValueError('max_beam_width must be integer greater than 0')
        self.max_beam_width = max_beam_width

        if solutions_file is not None:
            with open(solutions_file, mode='r') as file:
                self._precomputed_solutions = eval(file.read())
        else:
            self._precomputed_solutions = None

        self._rectangle_shapes()
        self._rectangle_symbols()
        self._codelength_lookup()
        self._shannon_fano_code()

    ##################
    #  INIT METHODS  #
    ##################

    def _rectangle_shapes(self):
        '''
        Returns a list of rectangle shapes for the given space.
        '''
        if self.rotational_invariance:
            if self.height > self.width:
                self.rectangle_shapes = [(m, n) for n in range(1, self.width+1) for m in range(n, self.height+1)]
            else:
                self.rectangle_shapes = [(m, n) for m in range(1, self.height+1) for n in range(m, self.width+1)]
        else:
            self.rectangle_shapes = [(m, n) for m in range(1, self.height+1) for n in range(1, self.width+1)]

    def _rectangle_symbols(self):
        '''
        Returns a dictionary mapping shapes to particular rectangle
        symbols.
        '''
        self.rectangle_symbols = {}
        for m, n in self.rectangle_shapes:
            self.rectangle_symbols[m, n] = []
            for y in range(self.height + 1 - m):
                for x in range(self.width + 1 - n):
                    self.rectangle_symbols[m, n].append((m, n, y, x))
            if self.rotational_invariance and m != n:
                for y in range(self.height + 1 - n):
                    for x in range(self.width + 1 - m):
                        self.rectangle_symbols[m, n].append((n, m, y, x))

    def _codelength_lookup(self):
        '''
        Creates a lookup table so that the rectangularize_ methods
        can quickly retrieve the coding length of a particular class.
        '''
        self.codelength_lookup = {}
        for m, n in self.rectangle_shapes:
            codelength = np.log2(len(self.rectangle_shapes) * len(self.rectangle_symbols[m, n]))
            self.codelength_lookup[m, n] = codelength
            if self.rotational_invariance and m != n:
                if m <= self.width and n <= self.height:
                    self.codelength_lookup[n, m] = codelength

    def _shannon_fano_code(self):
        '''
        Gets the set of possible symbols in the rectangle language,
        calculates their probabilities, and derives the (non-optimal)
        Shannon-Fano codewords for those symbols.
        '''
        symbol_probabilities = []
        for shape in self.rectangle_shapes:
            probability = 2 ** -self.codelength_lookup[shape]
            symbol_probabilities.extend([(probability, symbol) for symbol in self.rectangle_symbols[shape]])
        symbol_probabilities.sort(reverse=False)
        probabilities, symbols = zip(*symbol_probabilities)
        self.symbol_to_string, self.string_to_symbol = {}, {}
        self._shannon_fano(list(symbols), list(probabilities))

    def _shannon_fano(self, symbols, probabilities, codeword=''):
        '''
        Recursive implementation of the Shannon-Fano algorithm.
        '''
        if len(symbols) == 1:
            self.symbol_to_string[symbols[0]] = codeword
            self.string_to_symbol[codeword] = symbols[0]
            return
        previous_difference = 1.0
        for bifurcation in range(1, len(symbols)):
            difference = abs(sum(probabilities[:bifurcation]) - sum(probabilities[bifurcation:]))
            if difference > previous_difference:
                bifurcation -= 1
                break
            previous_difference = difference
        self._shannon_fano(symbols[:bifurcation], probabilities[:bifurcation], codeword+'0')
        self._shannon_fano(symbols[bifurcation:], probabilities[bifurcation:], codeword+'1')

    ##################
    # HELPER METHODS #
    ##################

    def _sum_codelength(self, rects):
        '''
        Takes a set of rectangles and returns the sum coding length.
        '''
        codelength = 0.0
        for rect in rects:
            codelength += self.codelength_lookup[rect[4]] # 4th element is the rect's size
        return codelength

    def _check_for_precomputed_solution(self, chunk_array):
        '''
        Checks to see if the solution to a given chunk has already
        been preloaded from a precomputed solutions file. This is
        done by hashing the chunk and looking for a match in the
        Grid._precomputed_solutions dictionary. If a match is found,
        the coding length and rectangles are returned.
        '''
        if self._precomputed_solutions:
            chunk_hash = '-'.join([''.join(['1' if cell == True else '0' for cell in row]) for row in chunk_array])
            if chunk_hash in self._precomputed_solutions:
                solution = np.array(self._precomputed_solutions[chunk_hash], dtype=int)
                codelength = 0.0
                rectangles = []
                for rect_i in range(1, solution.max()+1):
                    rmin, rmax, cmin, cmax = self._get_chunk_bounding_box(solution == rect_i)
                    rectangle = ((rmin, cmin), (rmax, cmin), (rmin, cmax), (rmax, cmax), (rmax-rmin, cmax-cmin))
                    codelength += self.codelength_lookup[rectangle[4]]
                    rectangles.append(rectangle)
                return codelength, tuple(rectangles)
        return False

    def _get_chunk_bounding_box(self, chunk_array):
        '''
        Returns the bounding box around a chunk.
        '''
        rmin, rmax = np.where(np.any(chunk_array, axis=1))[0][[0, -1]]
        cmin, cmax = np.where(np.any(chunk_array, axis=0))[0][[0, -1]]
        return rmin, rmax+1, cmin, cmax+1

    def _clip_chunk(self, chunk_array):
        '''
        Clips a chunk to its bounding box, and returns rmin and cmin
        so that the chunk can later be unclipped.
        '''
        rmin, rmax, cmin, cmax = self._get_chunk_bounding_box(chunk_array)
        clipped_chunk_array = chunk_array[rmin:rmax+1, cmin:cmax+1]
        return clipped_chunk_array, rmin, cmin

    def _unclip_chunk(self, rects, rmin, cmin):
        '''
        Given rmin and cmin, move the rectangles back to their
        original locations prior to clipping.
        '''
        chunk_rectangles = []
        for rect in rects:
            rect = ((rect[0][0]+rmin, rect[0][1]+cmin), 
                    (rect[1][0]+rmin, rect[1][1]+cmin),
                    (rect[2][0]+rmin, rect[2][1]+cmin),
                    (rect[3][0]+rmin, rect[3][1]+cmin),
                    rect[4])
            chunk_rectangles.append(rect)
        return chunk_rectangles

    def _identify_concave_vertices(self, array, hole=False):
        '''
        Scans an array looking for adjacent cells that are unequal to
        find the set of vertices that circumscribe the chunk. It then
        iterates over these vertices to identify those that are
        concave.
        '''
        height, width = array.shape
        array_no_holes = ndimage.morphology.binary_fill_holes(array, self.hole_struct)
        padded_array = np.zeros((height+2, width+2))
        padded_array[1:height+1, 1:width+1] = array_no_holes
        vertex_map = defaultdict(list)
        for y in range(padded_array.shape[0]-1):
            for x in range(padded_array.shape[1]-1):
                if padded_array[y,x] != padded_array[y+1,x]:
                    vertex_map[(y, x-1)].append((y, x))
                    vertex_map[(y, x)].append((y, x-1))
                if padded_array[y,x] != padded_array[y,x+1]:
                    vertex_map[(y-1, x)].append((y, x))
                    vertex_map[(y, x)].append((y-1, x))
        vertices = sorted(vertex_map.keys())
        vertices = [vertices[1], vertices[0]]
        concave_vertices = []
        while vertices[0] != vertices[-1]:
            cur = vertices[-1]
            prv = vertices[-2]
            if cur[1] < prv[1]: #left
                nxt = cur[0]+1, cur[1] #down
                if nxt in vertex_map[cur]:
                    if hole:
                        concave_vertices.append(vertices[-1])
                    vertices.append(nxt)
                    continue
                nxt = cur[0], cur[1]-1 #left
                if nxt in vertex_map[cur]:
                    vertices.append(nxt)
                    continue
                nxt = cur[0]-1, cur[1] #up
                if nxt in vertex_map[cur]:
                    if not hole:
                        concave_vertices.append(vertices[-1])
                    vertices.append(nxt)
                    continue
            if cur[0] > prv[0]: #down
                nxt = cur[0], cur[1]+1 #right
                if nxt in vertex_map[cur]:
                    if hole:
                        concave_vertices.append(vertices[-1])
                    vertices.append(nxt)
                    continue
                nxt = cur[0]+1, cur[1] #down
                if nxt in vertex_map[cur]:
                    vertices.append(nxt)
                    continue
                nxt = cur[0], cur[1]-1 #left
                if nxt in vertex_map[cur]:
                    if not hole:
                        concave_vertices.append(vertices[-1])
                    vertices.append(nxt)
                    continue
            if cur[1] > prv[1]: #right
                nxt = cur[0]-1, cur[1] #up
                if nxt in vertex_map[cur]:
                    if hole:
                        concave_vertices.append(vertices[-1])
                    vertices.append(nxt)
                    continue
                nxt = cur[0], cur[1]+1 #right
                if nxt in vertex_map[cur]:
                    vertices.append(nxt)
                    continue
                nxt = cur[0]+1, cur[1] #down
                if nxt in vertex_map[cur]:
                    if not hole:
                        concave_vertices.append(vertices[-1])
                    vertices.append(nxt)
                    continue
            if cur[0] < prv[0]: #up
                nxt = cur[0], cur[1]-1 #left
                if nxt in vertex_map[cur]:
                    if hole:
                        concave_vertices.append(vertices[-1])
                    vertices.append(nxt)
                    continue
                nxt = cur[0]-1, cur[1] #up
                if nxt in vertex_map[cur]:
                    vertices.append(nxt)
                    continue
                nxt = cur[0], cur[1]+1 #right
                if nxt in vertex_map[cur]:
                    if not hole:
                        concave_vertices.append(vertices[-1])
                    vertices.append(nxt)
                    continue
        return concave_vertices

    def _initial_dissection(self, chunk_array):
        '''
        Identifies all concave vertices in a chunk and uses these to
        dissect the array into an initial set of rectangles. In many
        cases, this allows the merge process to begin from a smaller
        set than all the individual 1x1 cells.
        '''
        concave_vertices = self._identify_concave_vertices(chunk_array, hole=False)
        holes, n_holes = ndimage.label(ndimage.morphology.binary_fill_holes(chunk_array, self.hole_struct) ^ chunk_array)
        for hole_label in range(1, n_holes+1):
            hole_array = holes == hole_label
            concave_vertices.extend(self._identify_concave_vertices(hole_array, hole=True))
        h_splits, v_splits = set(), set()
        for vertex in set(concave_vertices):
            h_splits.add(vertex[0])
            v_splits.add(vertex[1])
        h_splits, v_splits = sorted(list(h_splits)), sorted(list(v_splits))
        h_iterator = list(zip([0]+h_splits, h_splits+[chunk_array.shape[0]]))
        v_iterator = list(zip([0]+v_splits, v_splits+[chunk_array.shape[1]]))
        rects = []
        for start_h, end_h in h_iterator:
            for start_v, end_v in v_iterator:
                box = chunk_array[start_h:end_h, start_v:end_v]
                if box.all():
                    height, width = box.shape
                    rect = ((start_h, start_v), (start_h, start_v+width), (start_h+height, start_v), (start_h+height, start_v+width), (height, width))
                    rects.append(rect)
                elif box.any():
                    subparts, n_subparts = ndimage.label(box)
                    for subpart_label in range(1, n_subparts+1):
                        subpart = subparts == subpart_label
                        rmin, rmax, cmin, cmax = self._get_chunk_bounding_box(subpart)
                        rect = ((start_h+rmin, start_v+cmin), (start_h+rmin, start_v+cmax), (start_h+rmax, start_v+cmin), (start_h+rmax, start_v+cmax), (rmax-rmin, cmax-cmin))
                        rects.append(rect)
        return tuple(sorted(rects))

    @lru_cache(maxsize=CACHE_SIZE)
    def _exhaustive_merge(self, rects):
        '''
        Takes a set of rectangles (ordered rightwards and downwards)
        and attempts to merge them together recursively until no more
        mergers are possible. The search space of possible merge
        sequences is explored exhaustively to find the set of
        rectangles with the minimum total coding length.
        '''
        n_rects = len(rects)
        for i in range(n_rects):
            for j in range(i+1, n_rects):
                if rects[i][1] == rects[j][0] and rects[i][3] == rects[j][2]: # horizontal merger
                    merged_rect = (rects[i][0], rects[j][1], rects[i][2], rects[j][3], (rects[i][2][0]-rects[i][0][0], rects[j][1][1]-rects[i][0][1]))
                elif rects[i][2] == rects[j][0] and rects[i][3] == rects[j][1]: # vertical merger
                    merged_rect = (rects[i][0], rects[i][1], rects[j][2], rects[j][3], (rects[j][2][0]-rects[i][0][0], rects[i][1][1]-rects[i][0][1]))
                else: # no merger is possible, so skip ahead to next j
                    continue
                next_rects = rects[:i] + (merged_rect,) + rects[i+1:j] + rects[j+1:] # remove rects i and j and insert the merged rect
                codelength = self._sum_codelength(next_rects)
                if codelength < self._best_merge_codelength:
                    self._best_merge_codelength = codelength
                    self._best_merge_rectangles = next_rects
                self._exhaustive_merge(next_rects)

    @lru_cache(maxsize=CACHE_SIZE)
    def _beam_merge(self, rects):
        '''
        Beam search version of the exhaustive algorithm above. Rather
        than recurse on every branch, select the n most promising
        branches (based on total coding length) and recurse on those,
        where n is the class-level attribute Space.max_beam_width.
        This is significantly faster for larger chunk sizes, but is
        not guaranteed to yield the best possible rectangularization.
        '''
        beam = []
        n_rects = len(rects)
        for i in range(n_rects):
            for j in range(i+1, n_rects):
                if rects[i][1] == rects[j][0] and rects[i][3] == rects[j][2]: # horizontal merger
                    merged_rect = (rects[i][0], rects[j][1], rects[i][2], rects[j][3], (rects[i][2][0]-rects[i][0][0], rects[j][1][1]-rects[i][0][1]))
                elif rects[i][2] == rects[j][0] and rects[i][3] == rects[j][1]: # vertical merger
                    merged_rect = (rects[i][0], rects[i][1], rects[j][2], rects[j][3], (rects[j][2][0]-rects[i][0][0], rects[i][1][1]-rects[i][0][1]))
                else: # no merger is possible, so skip ahead to next j
                    continue
                next_rects = rects[:i] + (merged_rect,) + rects[i+1:j] + rects[j+1:] # remove rects i and j and insert the merged rect
                codelength = self._sum_codelength(next_rects)
                beam.append((codelength, next_rects))
        if len(beam) > 0:
            beam.sort() # sort the beam by coding length
            beam = beam[:self.max_beam_width] # take the most promising branches
            best_beam_codelength, best_beam_rectangles = beam[0]
            if best_beam_codelength < self._best_merge_codelength:
                self._best_merge_codelength = best_beam_codelength
                self._best_merge_rectangles = best_beam_rectangles
            for codelength, next_rects in beam:
                self._beam_merge(next_rects)

    @lru_cache(maxsize=CACHE_SIZE)
    def _rectangularize(self, chunk_array):
        '''
        Takes a tuple-ified chunk array and dissects the chunk into an
        initial set of rectangles based on the chords eminating from
        concave vertices. These rectangles are then merged using
        _exhaustive_merge() (or _beam_merge() if the number of
        rectangles is greater than Space.max_exhaustive_size). Returns
        the minimum codelength and minimum set of rectangles.
        '''
        chunk_array = np.array(chunk_array, dtype=bool) # untuple the array
        rectangles = self._initial_dissection(chunk_array)
        self._best_merge_codelength = self._sum_codelength(rectangles)
        self._best_merge_rectangles = rectangles
        if len(rectangles) <= self.max_exhaustive_size:
            self._exhaustive_merge(rectangles)
            self._exhaustive_merge.cache_clear()
        else:
            self._beam_merge(rectangles)
            self._beam_merge.cache_clear()
        return self._best_merge_codelength, self._best_merge_rectangles

    def _compress_chunk(self, chunk_array, return_rectangles=True):
        '''
        Takes a chunk in the form of a 2D Boolean array describing
        where the members of the chunk are. Returns the minimum
        coding length and the set of rectangles that were found to
        minimize the coding length. A chunk is a set of items that
        are connected vertically or horizontally. For example, a
        chunk made up of five units in a 3x3 space might look like
        this:

          [[True,  True,  True],       0 0 0
           [False, False, True],   =   - - 0
           [False, False, True]]       - - 0

        The method first checks for a trivial solution (the chunk
        already forms a rectangle). Otherwise, the chunk is passed
        over to the _rectangularize() method for rectangularization.
        Passing the clipped chunk to _rectangularize() increases the
        chance of a hit on the cache.
        '''
        clipped_chunk_array, rmin, cmin = self._clip_chunk(chunk_array)
        if clipped_chunk_array.all(): # the chunk already forms a rectangle
            size = clipped_chunk_array.shape
            chunk_codelength = self.codelength_lookup[size]
            chunk_rectangles = [((0, 0), (0, size[1]), (size[0], 0), size, size)]
        else:
            precomputed_solution = self._check_for_precomputed_solution(clipped_chunk_array)
            if precomputed_solution:
                chunk_codelength, chunk_rectangles = precomputed_solution
            else:
                # Chunk is first tuple-ified to allow for cacheing
                clipped_chunk_tuple = tuple([tuple(row) for row in clipped_chunk_array])
                chunk_codelength, chunk_rectangles = self._rectangularize(clipped_chunk_tuple)
        if return_rectangles:
            return chunk_codelength, self._unclip_chunk(chunk_rectangles, rmin, cmin)
        return chunk_codelength

    ##################
    # PUBLIC METHODS #
    ##################
    
    def count_chunks(self, language_array):
        '''
        Takes a language in the form of a 2D int array, where each
        integer represents the members of a concept. For example, a
        three-concept language in a 3x3 space might look like this:

          [[0, 0, 0],       0 0 0
           [1, 1, 0],   =   1 1 0
           [0, 2, 0]]       0 2 0

        Returns the number of chunks
        of that language.
        '''
        if not isinstance(language_array, np.ndarray):
            raise ValueError('language_array should be Numpy array')
        if language_array.shape != self.shape:
            raise ValueError('language_array shape %s does not match space shape %s' % (str(language_array.shape), str(self.shape)))
        chunks = []
        for concept_label in np.unique(language_array):
            concept_array = language_array == concept_label
            _, n_chunks = ndimage.label(concept_array)
            chunks.append(n_chunks)
        return chunks
        
    def complexity(self, language_array):
        '''
        Takes a language in the form of a 2D int array, where each
        integer represents the members of a concept. For example, a
        three-concept language in a 3x3 space might look like this:

          [[0, 0, 0],       0 0 0
           [1, 1, 0],   =   1 1 0
           [0, 2, 0]]       0 2 0

        Returns the minimum codelength (complexity/compressibility)
        of that language.
        '''
        if not isinstance(language_array, np.ndarray):
            raise ValueError('language_array should be Numpy array')
        if language_array.shape != self.shape:
            raise ValueError('language_array shape %s does not match space shape %s' % (str(language_array.shape), str(self.shape)))
        codelength = 0.0
        for concept_label in np.unique(language_array):
            concept_array = language_array == concept_label
            chunkatory, n_chunks = ndimage.label(concept_array)
            for chunk_label in range(1, n_chunks+1):
                chunk_array = chunkatory == chunk_label
                codelength += self._compress_chunk(chunk_array, False)
        return codelength

    def compress_concept(self, concept_array):
        '''
        Takes a concept in the form of a 2D Boolean array describing
        where the members of the concept are. For example, a concept
        consisting of six members in a 3x3 space might look like this:

          [[True,  True,  True],       1 1 1
           [False, False, True],   =   0 0 1
           [True,  False, True]]       1 0 1

        Returns the minimum coding length and the set of rectangles
        that were found to minimize the coding length.
        '''
        if not isinstance(concept_array, np.ndarray) or concept_array.dtype != bool:
            raise ValueError('concept_array should be Boolean Numpy array')
        if concept_array.shape != self.shape:
            raise ValueError('concept_array shape %s does not match space shape %s' % (str(concept_array.shape), str(self.shape)))
        concept_codelength = 0.0
        concept_rectangles = []
        chunkatory, n_chunks = ndimage.label(concept_array)
        for chunk_label in range(1, n_chunks+1):
            chunk_array = chunkatory == chunk_label
            chunk_codelength, chunk_rectangles = self._compress_chunk(chunk_array, True)
            concept_codelength += chunk_codelength
            concept_rectangles.extend(chunk_rectangles)
        return concept_codelength, concept_rectangles

    def compress_language(self, language_array):
        '''
        Takes a language in the form of a 2D int array, where each
        integer represents the members of a concept. For example, a
        three-concept language in a 3x3 space might look like this:

          [[0, 0, 0],       0 0 0
           [1, 1, 0],   =   1 1 0
           [0, 2, 0]]       0 2 0

        Returns the minimum coding length and the set of rectangles
        that were found to minimize the coding length.
        '''
        if not isinstance(language_array, np.ndarray):
            raise ValueError('language_array should be Numpy array')
        if language_array.shape != self.shape:
            raise ValueError('language_array shape %s does not match space shape %s' % (str(language_array.shape), str(self.shape)))
        language_codelength = 0.0
        language_rectangles = []
        for concept_label in np.unique(language_array):
            concept_array = language_array == concept_label
            concept_codelength, concept_rectangles = self.compress_concept(concept_array)
            language_codelength += concept_codelength
            language_rectangles.append(concept_rectangles)
        return language_codelength, language_rectangles

    def encode_concept(self, concept_array):
        '''
        Takes a concept in the form of a 2D Boolean array and returns
        a binary string representing that concept.
        '''
        if not isinstance(concept_array, np.ndarray) or concept_array.dtype != bool:
            raise ValueError('concept_array should be Boolean Numpy array')
        if concept_array.shape != self.shape:
            raise ValueError('concept_array shape %s does not match space shape %s' % (str(concept_array.shape), str(self.shape)))
        _, concept_rectangles = self.compress_concept(concept_array)
        binary_string = ''
        for rect in concept_rectangles:
            binary_string += self.symbol_to_string[rect[4][0], rect[4][1], rect[0][0], rect[0][1]]
        return binary_string

    def decode_concept(self, binary_string):
        '''
        Takes a binary string and resolves it into a 2D Boolean array
        representing the concept described by that binary string.
        '''
        if not isinstance(binary_string, str) or not all(digit in ['0','1'] for digit in binary_string):
            raise ValueError('binary_string should be a string of 0s and 1s')
        concept_array = np.zeros(self.shape, dtype=bool)
        last_split_point = 0
        for split_point in range(1, len(binary_string)+1):
            substring = binary_string[last_split_point:split_point]
            if substring in self.string_to_symbol:
                rect = self.string_to_symbol[substring]
                y_start, y_end = rect[2], rect[2]+rect[0]
                x_start, x_end = rect[3], rect[3]+rect[1]
                if concept_array[y_start:y_end, x_start:x_end].any() == True:
                    raise ValueError('Invalid binary string: The substring %s results in rectangular overlap' % substring)
                concept_array[y_start:y_end, x_start:x_end] = True
                last_split_point = split_point
        if last_split_point != len(binary_string):
            raise ValueError('Cannot resolve binary string: %s![%s]' % (binary_string[:last_split_point], binary_string[last_split_point:]))
        return concept_array

    def encode_language(self, language_array):
        '''
        Takes a language in the form of a 2D int array and returns a
        set of binary strings, each representing one of the concepts
        in the language.
        '''
        if not isinstance(language_array, np.ndarray):
            raise ValueError('language_array should be Numpy array')
        if language_array.shape != self.shape:
            raise ValueError('language_array shape %s does not match space shape %s' % (str(language_array.shape), str(self.shape)))
        binary_strings = []
        for concept_label in np.unique(language_array):
            concept_array = language_array == concept_label
            binary_string = self.encode_concept(concept_array)
            binary_strings.append(binary_string)
        return binary_strings

    def decode_language(self, binary_strings):
        '''
        Takes a list of binary strings and returns a 2D int array
        representing the language (set of concepts) described by
        those binary strings.
        '''
        if not isinstance(binary_strings, list):
            raise ValueError('binary_strings should be a list of binary strings')
        language_array = np.full(self.shape, -1, dtype=int)
        for concept_i, binary_string in enumerate(binary_strings):
            concept_array = self.decode_concept(binary_string)
            language_array[np.where(concept_array == True)] = concept_i
        if language_array.min() == -1:
            raise ValueError('These binary strings do not resolve to a complete language')
        return language_array

def compute_distortion(c, z, m_c, mhat_z):
        # assert m_c[c].keys()==mhat_z[z].keys()
        distortion = 0
        for key, value in m_c[c].items():
            if mhat_z[z][key]==0 and m_c[c][key] > 0:
                distortion = 2**13 # Inf
                return distortion
            elif mhat_z[z][key]==0 and m_c[c][key] == 0:
                distortion += 0
            else:
                div = m_c[c][key]/mhat_z[z][key]
                distortion += value*log2(div) if div > 0 else 0
        return distortion
        
def compute_I_MU(m_c, C, pC):
        # assert m_c[c].keys()==mhat_z[z].keys()
        information = 0
        for c in C:
            #print(m_c[c].items())
            for key, value in m_c[c].items():
                #print(m_c[c][key], value)
                if m_c[c][key] == 0:
                    information += 0
                else:
                    num = 0
                    for d in C:
                        num += pC[d]*m_c[d][key]
                    div = m_c[c][key]/num
                    information += pC[c]*m_c[c][key]*log2(div) if div > 0 else 0
        return information

def compute_F(pZ, pZ_condC, mhat_z, pC, m_c, Z, C):
    complexity = 0
    for z in Z:
        for c in C:
            if pZ_condC[c][z]!=0:
                div = pZ_condC[c][z]/pZ[z]
                complexity += pC[c]*pZ_condC[c][z]*log2(div)

    avg_distortion = 0
    for z in Z:
        for c in C:
            distortion = compute_distortion(c, z, m_c, mhat_z)
            #if pZ_condC[c][z] == 1.:
            #    print(distortion, c, z)
            avg_distortion += pC[c]*pZ_condC[c][z]*distortion
            
    #information = compute_I_MU(m_c, C, pC)
    information = 9.415751345610444
    print(information)

    return (complexity, information - avg_distortion)
    
def best_by_gamma():
    space_size = 20 * 20
    C = range(space_size)
    pC = [1/float(space_size)]*space_size
    gammas = [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    #gammas=[1.5,2,3]
    for gamma in gammas:
        m_c = compute_similarity_matrix(define_points_eqd(20, 20), gamma)
        best = compute_I_MU(m_c, C, pC)
        print(gamma, best)
    return
        
           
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
    return dist

def similarity(p1, p2, w, c):
    return exp(-c * distance_ecl(p1, p2, w))

def compute_similarity_matrix(p_list, c):
    sim_mat = {}
    for p1 in range(len(p_list)):
        sim_mat[p1] = {}
        for p2 in range(len(p_list)):
            sim_mat[p1][p2] = similarity(p_list[p1], p_list[p2], [1,1], c)
    return sim_mat
        
def get_F(simple_labels):
    space_size = 20 * 20
    set_labels = set(simple_labels)
    list_labels = list(set_labels)
        
    C = range(space_size)
    Z = range(len(set_labels))
    pC = [1/float(space_size)]*space_size
    m_c_eye = np.eye(space_size)
    pZ_condC = np.zeros([len(C),len(Z)])

    #m_c = {}
    #for meaning_i in range(space_size):
    #    m_c[meaning_i] = {}
    #    for meaning_j in range(space_size):
    #        m_c[meaning_i][meaning_j] = m_c_eye[meaning_i][meaning_j]
    m_c = compute_similarity_matrix(define_points_eqd(20, 20), 0.05)
    #m_c = compute_similarity_matrix(define_points_eqd(20, 20), 0.5)
        
    for label in range(space_size):
        idx = list_labels.index(simple_labels[label])
        pZ_condC[label][idx] = 1.
        #print(pZ_condC[label])
            
    pZ = [0]*len(Z)
    for z in Z:
        for c in C:
            pZ[z] += pZ_condC[c][z]*pC[c]
    #print(pZ)

    mhat_z = {}
    for z in Z:
        mhat_z[z] = {}
        for key in m_c[0].keys():
            mhat_z[z][key] = 0
            for c in C:
                mhat_z[z][key] += m_c[c][key]*((pZ_condC[c][z]*pC[c])/pZ[z])
        #print(mhat_z[z])
                    
    return compute_F(pZ, pZ_condC, mhat_z, pC, m_c, Z, C)
        

def get_carr_score(size, categ_mat):
    carr_sp = Space(size)
    carr_sc = carr_sp.complexity(np.array(categ_mat))
    #carr_sc = carr_sp.count_chunks(np.array(categ_mat))
    #print(carr_sc)

    return carr_sc
    #return sum(carr_sc)/len(carr_sc)
    
def read_res(filename):
    res_l = []
    with open(filename) as file:
        for line in file:
            res_l.append(float(line.rstrip))
    return res_l

