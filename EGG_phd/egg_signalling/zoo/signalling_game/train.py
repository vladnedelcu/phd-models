# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import print_function

import argparse
import operator
import pathlib
import signal
import os
from contextlib import contextmanager

import numpy as np
import torch.nn.functional as F
import torch.utils.data

import egg.core as core
from egg.core.util import move_to
from egg.zoo.context_game2.archs import Receiver, Sender, Sender2
from egg.zoo.context_game2.features import VectorsLoader
from egg.zoo.context_game2.eval import Evaluator
from egg.zoo.context_game2.preprocess import Preprocesser
from egg.zoo.context_game2.util import (
    compute_baseline_accuracy,
    compute_mi_input_msgs,
    dump_sender_receiver,
    get_word_labels,
    entropy,
    mutual_info,
    get_carr_score,
    get_complexity,
)


def get_params(params):
    parser = argparse.ArgumentParser()

    input_data = parser.add_mutually_exclusive_group()
    input_data.add_argument(
        "--perceptual_dimensions",
        type=str,
        default="[4, 4, 4, 4, 4]",
        help="Number of features for every perceptual dimension",
    )

    input_data.add_argument(
        "--load_data_path",
        type=str,
        default=None,
        help="Path to .npz data file to load",
    )

    parser.add_argument(
        "--heterog_value",
        type=int,
        default=0,
        help="Distance for generating context sets of partners",
    )
    
    parser.add_argument(
        "--checkpoint_idx",
        type=int,
        default=0,
        help="Index of chekpoint",
    )

    parser.add_argument(
        "--n_distractors",
        type=int,
        default=3,
        help="Number of distractor objects for the receiver (default: 3)",
    )
    parser.add_argument(
        "--n_agents",
        type=int,
        default=1,
        help="Number of listener agents (default: 1)",
    )
    parser.add_argument(
        "--run_idx",
        type=int,
        default=1,
        help="Index of run (default: 1)",
    )
    parser.add_argument(
        "--run_stats",
        type=int,
        default=0,
        help="Whether to run stats or model (default: 0)",
    )
    parser.add_argument(
        "--task_no",
        type=int,
        default=0,
        help="Which task should be run 0/1 (default: 0)",
    )
    parser.add_argument(
        "--sender_ent",
        type=float,
        default=0.0,
        help="Entropy of sender (default: 0.0)",
    )
    parser.add_argument(
        "--train_samples",
        type=int,
        default=80,
        help="Number of tuples in training data (default: 1e6)",
    )
    parser.add_argument(
        "--validation_samples",
        type=int,
        default=15,
        help="Number of tuples in validation data (default: 1e4)",
    )
    parser.add_argument(
        "--test_samples",
        type=int,
        default=5,
        help="Number of tuples in test data (default: 1e3)",
    )
    parser.add_argument(
        "--data_seed",
        type=int,
        default=111,
        help="Seed for random creation of train, validation and test tuples (default: 111)",
    )
    parser.add_argument(
        "--shuffle_train_data",
        action="store_true",
        default=False,
        help="Shuffle train data before every epoch (default: False)",
    )

    parser.add_argument(
        "--sender_hidden",
        type=int,
        default=50,
        help="Size of the hidden layer of Sender (default: 50)",
    )
    parser.add_argument(
        "--sender_layers",
        type=int,
        default=3,
        help="No of layers (default: 3)",
    )
    parser.add_argument(
        "--receiver_hidden",
        type=int,
        default=50,
        help="Size of the hidden layer of Receiver (default: 50)",
    )

    parser.add_argument(
        "--sender_embedding",
        type=int,
        default=10,
        help="Dimensionality of the embedding hidden layer for Sender (default: 10)",
    )
    parser.add_argument(
        "--receiver_embedding",
        type=int,
        default=10,
        help="Dimensionality of the embedding hidden layer for Receiver (default: 10)",
    )

    parser.add_argument(
        "--sender_cell",
        type=str,
        default="rnn",
        help="Type of the cell used for Sender {rnn, gru, lstm} (default: rnn)",
    )
    parser.add_argument(
        "--receiver_cell",
        type=str,
        default="rnn",
        help="Type of the cell used for Receiver {rnn, gru, lstm} (default: rnn)",
    )

    parser.add_argument(
        "--sender_lr",
        type=float,
        default=1e-1,
        help="Learning rate for Sender's parameters (default: 1e-1)",
    )
    parser.add_argument(
        "--receiver_lr",
        type=float,
        default=1e-1,
        help="Learning rate for Receiver's parameters (default: 1e-1)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="GS temperature for the sender (default: 1.0)",
    )
    parser.add_argument(
        "--kl_incr",
        type=float,
        default=0.1,
        help="Increment for complexity penalty weight (default: 0.1)",
    )
    parser.add_argument(
        "--length_cost",
        type=float,
        default=0.0,
        help="Increment for signal length penalty weight (default: 0.0)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="gs",
        help="Selects whether Reinforce or GumbelSoftmax relaxation is used for training {gs only at the moment}"
        "(default: rf)",
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default="1h",
        help="Selects type of vector embeddings"
        "(default: 1h)",
    )

    parser.add_argument(
        "--output_json",
        action="store_true",
        default=False,
        help="If set, egg will output validation stats in json format (default: False)",
    )

    parser.add_argument(
        "--evaluate",
        action="store_true",
        default=False,
        help="Evaluate trained model on test data",
    )

    parser.add_argument(
        "--dump_data_folder",
        type=str,
        default=None,
        help="Folder where file with dumped data will be created",
    )
    parser.add_argument(
        "--dump_msg_folder",
        type=str,
        default=None,
        help="Folder where file with dumped messages will be created",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Run egg/objects_game with pdb enabled",
    )

    args = core.init(parser, params)

    check_args(args)
    print(args)

    return args


class TimeoutException(Exception): pass

@contextmanager
def time_limit(seconds):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)

def check_args(args):
    args.train_samples, args.validation_samples, args.test_samples = (
        int(args.train_samples),
        int(args.validation_samples),
        int(args.test_samples),
    )

    try:
        args.perceptual_dimensions = eval(args.perceptual_dimensions)
    except SyntaxError:
        print(
            "The format of the # of perceptual dimensions param is not correct. Please change it to string representing a list of int. Correct format: '[int, ..., int]' "
        )
        exit(1)

    if args.debug:
        import pdb

        pdb.set_trace()

    args.n_features = len(args.perceptual_dimensions)

    # can't set data loading and data dumping at the same time
    assert not (
        args.load_data_path and args.dump_data_folder
    ), "Cannot set folder to dump data while setting path to vectors to be loaded. Are you trying to dump the same vectors that you are loading?"

    args.dump_msg_folder = (
        pathlib.Path(args.dump_msg_folder) if args.dump_msg_folder is not None else None
    )

    if (not args.evaluate) and args.dump_msg_folder:
        print(
            "| WARNING --dump_msg_folder was set without --evaluate. Evaluation will not be performed nor any results will be dumped. Please set --evaluate"
        )


def loss(
    _sender_input, _message, _receiver_input, receiver_output, _labels, _aux_input
):
    acc = (receiver_output.argmax(dim=1) == _labels).detach().float()
    loss = F.cross_entropy(receiver_output, _labels, reduction="none")
    return loss, {"acc": acc}
    
def loss_rf(
    _sender_input, _message, _receiver_input, receiver_output, _labels, _aux_input
):
    #_labels = _labels.squeeze(1)
    acc = (receiver_output == _labels).detach().float()
    return -acc, {"acc": acc}

def compute_carr_file(opts):
    pref = (
                f"p_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}"
                f"_{opts.checkpoint_idx}.msg"
            )
    path = opts.dump_msg_folder / pref
    with open(path, "r") as f:
        to_print = ""
        print_mat = []
        counter = 0
        content = f.readline().strip()
        while content != "":
            if counter == 0:
                content = content[2:-1]
            elif counter == opts.perceptual_dimensions[0] - 1:
                content = content[1:-2]
            else:
                content = content[1:-1]
            curr_line = []
            for number in content.split():
                curr_line.append(int(number))
            print_mat.append(np.array(curr_line))
            content = f.readline().strip()
            counter += 1
    print_mat = np.array(print_mat)
    no_categs = len(set([y for x in print_mat for y in x]))
    
    try:
        with time_limit(2400):
            carr_sc = get_carr_score(tuple(opts.perceptual_dimensions), print_mat)
    except TimeoutException as e:
        print("Timed out!")
        return
    
    output_msg = (
                    f"carr_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                    f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}"
                    f"_{opts.run_idx}_{opts.checkpoint_idx}.msg"
                )
    output_file = opts.dump_msg_folder / output_msg
    with open(output_file, "w") as g:
        g.write(f"{carr_sc}\n")
        g.write(f"{no_categs}\n")
        g.write(f"{carr_sc/no_categs}\n")
        
def compute_carr_file_list(opts):
    #for idx in range(62, 100, opts.checkpoint_idx):
    for idx in range(30, 80, opts.checkpoint_idx):
        pref2 = (
                    f"p2_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                    f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}"
                    f"_{idx}.msg"
                )
        pref = (
                    f"p2_task_no_{opts.task_no}_bsize_{opts.batch_size}_vcb_{opts.vocab_size}"
                    f"_heterog_value_{opts.heterog_value}_distr_{opts.n_distractors}"
                    f"_shidden_{opts.sender_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}"
                    f"_{idx}.msg"
                )
        path = opts.dump_msg_folder / pref
        with open(path, "r") as f:
            to_print = ""
            print_mat = []
            counter = 0
            content = f.readline().strip()
            while content != "":
                if counter == 0:
                    content = content[2:-1]
                elif counter == opts.perceptual_dimensions[0] - 1:
                    content = content[1:-2]
                else:
                    content = content[1:-1]
                curr_line = []
                for number in content.split():
                    curr_line.append(int(number))
                print_mat.append(np.array(curr_line))
                content = f.readline().strip()
                counter += 1
        print_mat = np.array(print_mat)
        no_categs = len(set([y for x in print_mat for y in x]))
        
        try:
            with time_limit(2400):
                carr_sc = get_carr_score(tuple(opts.perceptual_dimensions), print_mat)
        except TimeoutException as e:
            print("Timed out!")
            continue
        
        print(carr_sc, no_categs)
        output_msg = (
                        f"carr1_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                        f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}"
                        f"_{opts.run_idx}_{idx}.msg"
                    )
        output_file = opts.dump_msg_folder / output_msg
        with open(output_file, "w") as g:
            g.write(f"{carr_sc}\n")
            g.write(f"{no_categs}\n")
            #g.write(f"{sum(carr_sc)/len(carr_sc)}\n")
            g.write(f"{carr_sc/no_categs}\n")

def compute_acc_file_list(opts):
    output_msg = (
                    f"accs_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                    f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}"
                    f"_{opts.run_idx}.msg"
                    )
    output_file = opts.dump_msg_folder / output_msg
    for idx in range(50, 120, opts.checkpoint_idx):
        pref = (
                    f"p_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                    f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}"
                    f"_{idx}.msg"
                )
        path = opts.dump_msg_folder / pref
        try:
            with open(path, "r") as f:
                to_print = ""
                print_mat = []
                counter = 0
                content = f.readline().strip()
                while content != "":
                    if counter == 0:
                        content = content[2:-1]
                    elif counter == opts.perceptual_dimensions[0] - 1:
                        content = content[1:-2]
                    else:
                        content = content[1:-1]
                    curr_line = []
                    for number in content.split():
                        curr_line.append(int(number))
                    print_mat.append(np.array(curr_line))
                    content = f.readline().strip()
                    counter += 1
                f.readline().strip()
                f.readline().strip()
                content = f.readline().strip()
            print_mat = np.array(print_mat)
            no_categs = len(set([y for x in print_mat for y in x]))
        except Exception as e:
            continue
       
        with open(output_file, "a") as g:
            g.write(f"{content}\n")

def compute_comp_file_list(opts, task):
    accs,cmps=[],[]
    for idx in range(22, 52, 2):
        pref = (
                    f"p3_task_no_{opts.task_no}_bsize_{opts.batch_size}_vcb_30_heterog_value_{opts.heterog_value}_distr_2"
                    f"_shidden_{opts.sender_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{task}"
                    f"_{idx}.msg"
                )
        path = opts.dump_msg_folder / pref
        with open(path, "r") as f:
            to_print = ""
            print_mat = []
            print_mat2 = []
            counter = 0
            content = f.readline().strip()
            while content != "":
                if counter == 0:
                    content = content[2:-1]
                elif counter == opts.perceptual_dimensions[0] - 1:
                    content = content[1:-2]
                else:
                    content = content[1:-1]
                for number in content.split():
                    print_mat.append(number[1:-1])
                    to_add = []
                    for nmb in number[1:-1].split("-"):
                        to_add.append(int(nmb))
                    print_mat2.append(to_add)
                content = f.readline().strip()
                counter += 1
            content = f.readline().strip()
            content = f.readline().strip()
            content = f.readline().strip()
            acc = (float(content))
            accs.append(acc)
        #print(print_mat2)
        #print(len(print_mat))
        comp = get_complexity(print_mat)
        cmps.append(comp)
    print(cmps)
    print(accs)
    
def compute_comp_file_list_test(opts, task, pref):
    accs,cmps=[],[]
    for idx in range(0, 2, 2):
        path = opts.dump_msg_folder / pref
        with open(path, "r") as f:
            to_print = ""
            print_mat = []
            print_mat2 = []
            counter = 0
            content = f.readline().strip()
            while content != "":
                if counter == 0:
                    content = content[2:-1]
                elif counter == opts.perceptual_dimensions[0] - 1:
                    content = content[1:-2]
                else:
                    content = content[1:-1]
                for number in content.split():
                    print_mat.append(number[1:-1])
                    to_add = []
                    for nmb in number[1:-1].split("-"):
                        to_add.append(int(nmb))
                    print_mat2.append(to_add)
                content = f.readline().strip()
                counter += 1
            content = f.readline().strip()
            content = f.readline().strip()
            content = f.readline().strip()
            acc = (float(content))
            accs.append(acc)
        #print(print_mat2)
        #print(len(print_mat))
        comp = get_complexity(print_mat)
        cmps.append(comp)
    print(cmps)
    print(accs)

def compute_signals_list(opts, pref):
    accs,cmps=[],[]
    for idx in range(0, 2, 2):
        path = opts.dump_msg_folder / pref
        with open(path, "r") as f:
            to_print = ""
            print_mat = []
            print_mat2 = []
            counter = 0
            content = f.readline().strip()
            while content != "":
                if counter == 0:
                    content = content[2:-1]
                elif counter == opts.perceptual_dimensions[0] - 1:
                    content = content[1:-2]
                else:
                    content = content[1:-1]
                for number in content.split():
                    print_mat.append(number[1:-1])
                    to_add = []
                    for nmb in number[1:-1].split("-"):
                        to_add.append(int(nmb))
                    to_add.append(0)
                    print_mat2.append(to_add)
                content = f.readline().strip()
                counter += 1
            content = f.readline().strip()
            content = f.readline().strip()
            content = f.readline().strip()
            acc = (float(content))
            accs.append(acc)
        #print(print_mat2)
        #print(len(print_mat))
        comp = get_complexity(print_mat)
        cmps.append(comp)
    return (print_mat, print_mat2)

def plot_stats(opts):
    pref = (
                f"carr1_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_2"
                f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_481"
            )
    preff = (
                f"carr1_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_2"
                f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_1481"
            )
    suf = (f"_{opts.run_idx}_{opts.checkpoint_idx}.msg")
    cmplxs0, elems0, cmplxs_elems0 = [], [], []
    for path in os.listdir(opts.dump_msg_folder):
        if not path.startswith(pref) and not path.startswith(preff):
            continue
        path = opts.dump_msg_folder / path
        with open(path, "r") as f:
            this_cmplx0 = eval(f.readline().strip())
            this_elem0 = eval(f.readline().strip())
            this_cmplx_elem0 = eval(f.readline().strip())
            if this_elem0 > 1:
                cmplxs0.append(this_cmplx0)
                elems0.append(this_elem0)
                cmplxs_elems0.append(this_cmplx_elem0)
            
    pref = (
                f"carr1_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_3"
                f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_481"
            )
    preff = (
                f"carr1_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_3"
                f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_1481"
            )
    suf = (f"_{opts.run_idx}_{opts.checkpoint_idx}.msg")
    cmplxs1, elems1, cmplxs_elems1 = [], [], []
    for path in os.listdir(opts.dump_msg_folder):
        if not path.startswith(pref) and not path.startswith(preff):
            continue
        path = opts.dump_msg_folder / path
        with open(path, "r") as f:
            this_cmplx1 = eval(f.readline().strip())
            this_elem1 = eval(f.readline().strip())
            this_cmplx_elem1 = eval(f.readline().strip())
            if this_elem1 > 1:
                cmplxs1.append(this_cmplx1)
                elems1.append(this_elem1)
                cmplxs_elems1.append(this_cmplx_elem1)
        
    print(cmplxs0, cmplxs1)
    print(elems0, elems1)
    print(cmplxs_elems0, cmplxs_elems1)
    return

def eval_multip(opts, s_seed, mode=1):
    data_loader = VectorsLoader(
        perceptual_dimensions=opts.perceptual_dimensions,
        n_distractors=opts.n_distractors,
        batch_size=opts.batch_size,
        train_samples=opts.train_samples,
        validation_samples=opts.validation_samples,
        test_samples=opts.test_samples,
        n_agents=opts.n_agents,
        task_no=opts.task_no,
        shuffle_train_data=opts.shuffle_train_data,
        dump_data_folder=opts.dump_data_folder,
        load_data_path=opts.load_data_path,
        seed=s_seed,
        heterog_value=opts.heterog_value,
        mode=opts.mode,
        embeddings=opts.embeddings,
    )

    all_preproc = Preprocesser(opts.perceptual_dimensions)
    all_preproc.save_preprocess()
    #train_data, validation_data, test_data, quary_data = data_loader.get_iterators()
    train_data, validation_data, test_data, quary_data, evlt_data, eval_data, testf_data = data_loader.get_iterators()

    data_loader.upd_cl_options(opts)
    sender = Sender2(n_features=data_loader.n_features*opts.perceptual_dimensions[0], n_hidden=opts.sender_hidden,
                        n_layers=opts.sender_layers)
        
    sender = core.RnnSenderGS(
        sender,
        opts.vocab_size,
        opts.sender_embedding,
        opts.sender_hidden,
        cell=opts.sender_cell,
        max_len=opts.max_len,
        temperature=opts.temperature,
    )
    receivers = []
    receiver_i = []
    for i in range(opts.n_agents):
        receiver_i.append(Receiver(n_features=data_loader.n_features*opts.perceptual_dimensions[0], n_hidden=opts.receiver_hidden))

        receivers.append(core.RnnReceiverGS(
            receiver_i[-1],
            opts.vocab_size,
            opts.receiver_embedding,
            opts.receiver_hidden,
            cell=opts.receiver_cell,
        ))

    if opts.n_agents == 3:
        game = core.SenderReceiverRnnGS(sender,receivers[0],receivers[1],receivers[2],None,loss,
                                            length_cost=opts.length_cost)
    elif opts.n_agents == 4:
        game = core.SenderReceiverRnnGS(sender,receivers[0],receivers[1],receivers[2],receivers[3],loss,
                                            length_cost=opts.length_cost)
    else:
        return
    evaler = Evaluator(opts = opts, game = game, eval_data = eval_data, inter_data = evlt_data, test_data = test_data, testf_data = testf_data, s_seed = s_seed, write = False)
    evals,comps = [], []
    
    if mode == 1:
        return evaler.eval()
    else:
        for idx in range(30, 32, 2):
            pref = (
                    f"p3_task_no_{opts.task_no}_bsize_{opts.batch_size}_vcb_30_heterog_value_{opts.heterog_value}_distr_2"
                    f"_shidden_{opts.sender_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{s_seed}"
                    f"_{idx}.msg"
                   )
            (signals_comp, signals_eval) = compute_signals_list(opts,pref)
            this_eval = evaler.eval_direct(signals_eval)
            this_eval[f'comp'] = get_complexity(signals_comp)
            evals.append(this_eval)

        return evals

def main(params):
    opts = get_params(params)

    if opts.run_stats == 1:
        #compute_carr_file(opts)
        compute_carr_file_list(opts)
        return
        
    if opts.run_stats == 2:
        plot_stats(opts)
        return
        
    if opts.run_stats == 3:
        compute_acc_file_list(opts)
        return

    if opts.run_stats == 6:
        for s_seed in [1736,1738,1739,1740,1741,1746,1747,1748,1749,1751,1752,1753,1754,1755,1756]: #1
        #for s_seed in [1738,1741,1746,1748,1749,1754,1755,1756,1757,1758]: #0
            compute_comp_file_list(opts,s_seed)
        return
        
    if opts.run_stats == 7:
        compute_comp_file_list_test(opts,0,'comp_lang.msg')
        return
        
    if opts.run_stats == 5:
        res = []
        res2 = []
        comps = []
        #for s_seed in [1936,1937,1938,1939,1940,1941,1946,1947,1948,1949,1951,1952,1953,1954,1955,1956]:
        #for s_seed in [1936,1937,1938,1939,1940,1951,1952,1953,1954,1955,1956,1957]:
        #for s_seed in [1938,1941,1946,1948,1949,1954,1955,1956,1957,1958]:
        #for s_seed in [1937,1938,1939,1941,1946,1948,1949,1954,1955]:
        for s_seed in [1938,1941,1946,1948,1949,1954,1955,1956,1957,1958,1960,1961,1962,1963,1964]: #0
        #for s_seed in [1936,1937,1938,1939,1940,1941,1946,1947,1948,1949,1951,1952,1953,1954,1955,1956]: #1
        #for s_seed in [1736,1738,1739,1740,1741,1746,1747,1748,1749,1751,1752,1753,1754,1755,1756]: #1
        #for s_seed in [1738,1741,1746,1748,1749,1754,1755,1756,1757,1758]: #0
            eval_r = eval_multip(opts, s_seed,1)
            res.extend(eval_r)
            res2.append(eval_r)
        print(res)
        print(res2)
        res_best = []
        avg08, avg085, avg09 = {}, {}, {}
        measures = ['freedom', 'homonomy', 'synonymy', 'entanglement']
        avg_b = {}
        for avg in [avg08, avg085, avg09, avg_b]:
            avg[f'nr'] = 0
            avg[f'acc'] = 0
            avg[f'topsim'] = 0
            avg[f'topsim_m'] = 1
            avg[f'topsim_M'] = 0
            for measure in measures:
                avg[f'eval_{measure}'] = 0
                avg[f'eval_{measure}_m'] = 1
                avg[f'eval_{measure}_M'] = 0
        for run_res in res2:
            best_acc = 0
            best_ep = -1
            for ep in range(len(run_res)):
                if run_res[ep]['acc'] >= best_acc:
                    best_acc = run_res[ep]['acc']
                    best_ep = ep
            
            res_best.append(run_res[best_ep])
            avg_b['nr'] += 1
            avg_b['topsim'] += run_res[best_ep]['topsim']
            avg_b['acc'] += run_res[best_ep]['acc']
            if run_res[best_ep][f'topsim'] < avg_b[f'topsim_m']:
                avg_b[f'topsim_m'] = run_res[best_ep][f'topsim']
            if run_res[best_ep][f'topsim'] > avg_b[f'topsim_M']:
                avg_b[f'topsim_M'] = run_res[best_ep][f'topsim']   
            for measure in measures:
                avg_b[f'eval_{measure}'] += run_res[best_ep][f'eval_{measure}']
                if run_res[best_ep][f'eval_{measure}'] < avg_b[f'eval_{measure}_m']:
                    avg_b[f'eval_{measure}_m'] = run_res[best_ep][f'eval_{measure}']
                if run_res[best_ep][f'eval_{measure}'] > avg_b[f'eval_{measure}_M']:
                    avg_b[f'eval_{measure}_M'] = run_res[best_ep][f'eval_{measure}']
        for one_res in res:
            if one_res['acc'] > 0.8:
                avg08['nr'] += 1
                avg08[f'topsim'] += one_res[f'topsim']
                avg08[f'acc'] += one_res[f'acc']
                for measure in measures:
                    avg08[f'eval_{measure}'] += one_res[f'eval_{measure}']
                    if one_res[f'eval_{measure}'] < avg08[f'eval_{measure}_m']:
                        avg08[f'eval_{measure}_m'] = one_res[f'eval_{measure}']
                    if one_res[f'eval_{measure}'] > avg08[f'eval_{measure}_M']:
                        avg08[f'eval_{measure}_M'] = one_res[f'eval_{measure}']
            if one_res['acc'] > 0.85:
                avg085['nr'] += 1
                avg085[f'topsim'] += one_res[f'topsim']
                avg085[f'acc'] += one_res[f'acc']
                for measure in measures:
                    avg085[f'eval_{measure}'] += one_res[f'eval_{measure}']
                    if one_res[f'eval_{measure}'] < avg085[f'eval_{measure}_m']:
                        avg085[f'eval_{measure}_m'] = one_res[f'eval_{measure}']
                    if one_res[f'eval_{measure}'] > avg085[f'eval_{measure}_M']:
                        avg085[f'eval_{measure}_M'] = one_res[f'eval_{measure}']
            if one_res['acc'] > 0.9:
                avg09['nr'] += 1
                avg09[f'topsim'] += one_res[f'topsim']
                avg09[f'acc'] += one_res[f'acc']
                for measure in measures:
                    avg09[f'eval_{measure}'] += one_res[f'eval_{measure}']
                    if one_res[f'eval_{measure}'] < avg09[f'eval_{measure}_m']:
                        avg09[f'eval_{measure}_m'] = one_res[f'eval_{measure}']
                    if one_res[f'eval_{measure}'] > avg09[f'eval_{measure}_M']:
                        avg09[f'eval_{measure}_M'] = one_res[f'eval_{measure}']
        for avg in [avg08, avg085, avg09, avg_b]:
            for measure in measures:
                avg[f'eval_{measure}'] /= avg['nr']
            avg[f'topsim'] /= avg[f'nr']
            avg[f'acc'] /= avg[f'nr']
        print(avg08)
        print(avg085)
        print(avg09)
        print(avg_b)
        print(res_best)
        return
    device = torch.device("cuda" if opts.cuda else "cpu")

    data_loader = VectorsLoader(
        perceptual_dimensions=opts.perceptual_dimensions,
        n_distractors=opts.n_distractors,
        batch_size=opts.batch_size,
        train_samples=opts.train_samples,
        validation_samples=opts.validation_samples,
        test_samples=opts.test_samples,
        n_agents=opts.n_agents,
        task_no=opts.task_no,
        shuffle_train_data=opts.shuffle_train_data,
        dump_data_folder=opts.dump_data_folder,
        load_data_path=opts.load_data_path,
        seed=opts.data_seed,
        heterog_value=opts.heterog_value,
        mode=opts.mode,
        embeddings=opts.embeddings,
    )

    all_preproc = Preprocesser(opts.perceptual_dimensions)
    all_preproc.save_preprocess()
    #train_data, validation_data, test_data, quary_data = data_loader.get_iterators()
    train_data, validation_data, test_data, quary_data, evlt_data, eval_data, testf_data = data_loader.get_iterators()

    data_loader.upd_cl_options(opts)

    if opts.max_len > 1:
        baseline_msg = 'Cannot yet compute "smart" baseline value for messages of length greater than 1'
    else:
        baseline_msg = (
            f"\n| Baselines measures with {opts.n_distractors} distractors and messages of max_len = {opts.max_len}:\n"
            f"| Dummy random baseline: accuracy = {1 / (opts.n_distractors + 1)}\n"
        )
        if -1 not in opts.perceptual_dimensions:
            baseline_msg += f'| "Smart" baseline with perceptual_dimensions {opts.perceptual_dimensions} = {compute_baseline_accuracy(opts.n_distractors, opts.max_len, *opts.perceptual_dimensions)}\n'
        else:
            baseline_msg += f'| Data was loaded froman external file, thus no perceptual_dimension vector was provided, "smart baseline" cannot be computed\n'

    print(baseline_msg)

    if opts.mode.lower() == "gs":
        #sender = Sender2(n_features=data_loader.n_features, n_hidden=opts.sender_hidden)
        #sender = Sender2(n_features=opts.perceptual_dimensions[0], n_hidden=opts.sender_hidden)
        #sender = Sender2(n_features=opts.perceptual_dimensions[0]*opts.perceptual_dimensions[1], n_hidden=opts.sender_hidden)
        sender = Sender2(n_features=data_loader.n_features*opts.perceptual_dimensions[0], n_hidden=opts.sender_hidden,
                        n_layers=opts.sender_layers)
        #sender = Sender(n_features=data_loader.n_features, n_hidden=opts.sender_hidden, vocab_size=opts.vocab_size)
        
        sender = core.RnnSenderGS(
            sender,
            opts.vocab_size,
            opts.sender_embedding,
            opts.sender_hidden,
            cell=opts.sender_cell,
            max_len=opts.max_len,
            temperature=opts.temperature,
        )
        receivers = []
        receiver_i = []
        for i in range(opts.n_agents):
            #receiver_i.append(Receiver(n_features=data_loader.n_features, n_hidden=opts.receiver_hidden))
            #receiver_i.append(Receiver(n_features=opts.perceptual_dimensions[0], n_hidden=opts.receiver_hidden))
            #receiver_i.append(Receiver(n_features=opts.perceptual_dimensions[0]*opts.perceptual_dimensions[1], n_hidden=opts.receiver_hidden))
            receiver_i.append(Receiver(n_features=data_loader.n_features*opts.perceptual_dimensions[0], n_hidden=opts.receiver_hidden))

            receivers.append(core.RnnReceiverGS(
                receiver_i[-1],
                opts.vocab_size,
                opts.receiver_embedding,
                opts.receiver_hidden,
                cell=opts.receiver_cell,
            ))

        if opts.n_agents == 3:
            game = core.SenderReceiverRnnGS(sender,receivers[0],receivers[1],receivers[2],None,loss,
                                            length_cost=opts.length_cost)
        elif opts.n_agents == 4:
            game = core.SenderReceiverRnnGS(sender,receivers[0],receivers[1],receivers[2],receivers[3],loss,
                                            length_cost=opts.length_cost)
        else:
            return
           
        #sampler = core.FullSweepAgentSampler(sender, receivers, loss)
        #game = core.PopulationGame(core.SenderReceiverRnnGS, sampler)
    elif opts.mode.lower() == "sym":
        sender = Sender(n_features=data_loader.n_features*opts.perceptual_dimensions[0], vocab_size=opts.vocab_size, n_hidden=opts.sender_hidden)

        receivers = []
        receiver_i = []
        for i in range(opts.n_agents):
            receiver_i.append(Receiver(
                n_features=data_loader.n_features*opts.perceptual_dimensions[0],
                n_hidden=opts.receiver_hidden
            ))

            receivers.append(core.SymbolReceiverWrapper(
                receiver_i[-1],
                vocab_size=opts.vocab_size,
                agent_input_size=opts.receiver_hidden
            ))
 
        sender = core.GumbelSoftmaxWrapper(sender, temperature=opts.temperature)
        game = core.SymbolGameGS(sender, receivers, loss)
    elif opts.mode.lower() == "otp":
        sender = Sender(n_features=opts.perceptual_dimensions[0]*opts.perceptual_dimensions[1], vocab_size=opts.vocab_size, n_hidden=opts.sender_hidden)

        receivers = []
        receiver_i = []
        for i in range(opts.n_agents):
            receiver_i.append(Receiver(
                n_features=opts.perceptual_dimensions[0]*opts.perceptual_dimensions[1],
                n_hidden=opts.receiver_hidden
            ))

            receivers.append(core.SymbolReceiverWrapper(
                receiver_i[-1],
                vocab_size=opts.vocab_size,
                agent_input_size=opts.receiver_hidden
            ))
 
        sender = core.GumbelSoftmaxWrapper(sender, temperature=opts.temperature)
        game = core.SymbolGameGS(sender, receivers, loss)
    elif opts.mode.lower() == "otp_rf":
        sender = Sender(n_features=opts.perceptual_dimensions[0]*opts.perceptual_dimensions[1], vocab_size=opts.vocab_size, n_hidden=opts.sender_hidden)

        receivers = []
        receiver_i = []
        receiver_ii = []
        for i in range(opts.n_agents):
            receiver_i.append(Receiver(
                n_features=opts.perceptual_dimensions[0]*opts.perceptual_dimensions[1],
                n_hidden=opts.receiver_hidden
            ))

            receiver_ii.append(core.SymbolReceiverWrapper(
                receiver_i[-1],
                vocab_size=opts.vocab_size,
                agent_input_size=opts.receiver_hidden
            ))
            
            receivers.append(core.ReinforceWrapper(receiver_ii[-1]))
 
        sender = core.ReinforceWrapper(sender)
        game = core.SymbolGameReinforce(sender, receivers, loss_rf, sender_entropy_coeff=opts.sender_ent, receiver_entropy_coeff=0.0)
    
    elif opts.mode.lower() == "ffw":
        sender = Sender(n_features=data_loader.n_features, vocab_size=opts.vocab_size, n_hidden=opts.sender_hidden)

        receivers = []
        receiver_i = []
        for i in range(opts.n_agents):
            receiver_i.append(Receiver(n_features=data_loader.n_features, n_hidden=opts.receiver_hidden))
            receivers.append(core.SymbolReceiverWrapper(
                receiver_i[-1],
                vocab_size=opts.vocab_size,
                agent_input_size=opts.receiver_hidden
            ))

        
        sender = core.GumbelSoftmaxWrapper(sender, temperature=opts.temperature)
        game = core.SymbolGameGS(sender, receivers, loss)
    else:
        raise NotImplementedError(f"Unknown training mode, {opts.mode}")

    if len(receivers) == 1:
        optimizer = torch.optim.Adam(
            [
                {"params": sender.parameters(), "lr": opts.sender_lr},
                {"params": receivers[0].parameters(), "lr": opts.receiver_lr},
            ]
        )
    elif len(receivers) == 2:
        optimizer = torch.optim.Adam(
            [
                {"params": sender.parameters(), "lr": opts.sender_lr},
                {"params": receivers[0].parameters(), "lr": opts.receiver_lr},
                {"params": receivers[1].parameters(), "lr": opts.receiver_lr},
            ]
        )
    elif len(receivers) == 3:
        optimizer = torch.optim.Adam(
            [
                {"params": sender.parameters(), "lr": opts.sender_lr},
                {"params": receivers[0].parameters(), "lr": opts.receiver_lr},
                {"params": receivers[1].parameters(), "lr": opts.receiver_lr},
                {"params": receivers[2].parameters(), "lr": opts.receiver_lr},
            ]
        )
    else:
        optimizer = torch.optim.Adam(
            [
                {"params": sender.parameters(), "lr": opts.sender_lr},
                {"params": receivers[0].parameters(), "lr": opts.receiver_lr},
                {"params": receivers[1].parameters(), "lr": opts.receiver_lr},
                {"params": receivers[2].parameters(), "lr": opts.receiver_lr},
                {"params": receivers[3].parameters(), "lr": opts.receiver_lr},
            ]
        )
    pref = (
                f"p3_task_no_{opts.task_no}_bsize_{opts.batch_size}_vcb_{opts.vocab_size}_heterog_value_{opts.heterog_value}"
                f"_distr_{opts.n_distractors}_shidden_{opts.sender_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}"
            )
    
    checkpoint_pref = ('task_no_{}_bsize_{}_heterog_value_{}_sender_hidden_{}_'
                                  'n_agents_{}_n_distractors_{}_vocab_size_{}_embeddings_{}_'
                                  'temperature_{}_mode_{}_max_len_{}_lays_{}_seed_{}').format(
            opts.task_no,
            opts.batch_size,
            opts.heterog_value,
            opts.sender_hidden,
            opts.n_agents,
            opts.n_distractors,
            opts.vocab_size,
            opts.embeddings,
            opts.temperature,
            opts.mode,
            opts.max_len,
            opts.sender_layers,
            opts.data_seed,
        )
        
    checkpoint_pref_old = ('task_no_{}_bsize_{}_heterog_value_{}_'
                                  'temperature_{}_mode_{}_max_len_2_seed_{}').format(
            opts.task_no,
            opts.batch_size,
            opts.heterog_value,
            opts.temperature,
            opts.mode,
            opts.data_seed,
        )
        
    if opts.run_stats == 4:
        #print(compute_signals_list(opts))
        evaler = Evaluator(opts = opts, game = game, eval_data = eval_data, inter_data = evlt_data, test_data = test_data)
        evaler.eval()
        return
        
    if opts.run_stats == 8:
        (signals_comp, signals_eval) = compute_signals_list(opts,'one_lang.msg')
        evaler = Evaluator(opts = opts, game = game, eval_data = eval_data, inter_data = evlt_data, test_data = test_data, testf_data = testf_data)
        evaler.eval_direct(signals_eval)
        return

    #callbacks = [core.ConsoleLogger(as_json=True), core.CheckpointSaver(checkpoint_path=opts.dump_msg_folder,prefix=pref)]
    callbacks = [core.ConsoleLogger(as_json=True), core.CheckpointPrinter(checkpoint_path=opts.dump_msg_folder,
                 checkpoint_start=20, checkpoint_freq=2, prefix=pref, dataset=quary_data, opts=opts), core.CheckpointSaver(
                 checkpoint_path=opts.dump_data_folder, checkpoint_freq=10, checkpoint_start=0, prefix=checkpoint_pref)]
    #callbacks = [core.ConsoleLogger(as_json=True), core.CheckpointPrinter(checkpoint_path=opts.dump_msg_folder,
    #             checkpoint_start=0, checkpoint_freq=2, prefix=pref, dataset=quary_data, opts=opts)]
    #callbacks = [core.ConsoleLogger(as_json=True)]
    #if opts.mode.lower() == "gs":
    #callbacks.append(core.TemperatureUpdater(agent=sender, decay=0.9, minimum=0.1))
    trainer = core.Trainer(
        game=game,
        optimizer=optimizer,
        train_data=train_data,
        validation_data=validation_data,
        callbacks=callbacks,
        kl_incr=opts.kl_incr,
    )
    trainer.train(n_epochs=opts.n_epochs)

    if opts.evaluate:
        is_gs = opts.mode == "gs"
        (
            sender_inputs,
            messages,
            receiver_inputs,
            receiver_outputs,
            labels,
        ) = dump_sender_receiver(
            game, test_data, is_gs, mode=opts.mode, device=device
        )
        #print(messages)

        receiver_outputs = move_to(receiver_outputs, device)
        labels = move_to(labels, device)

        receiver_outputs = torch.stack(receiver_outputs)
        labels = torch.stack(labels)

        tensor_accuracy = receiver_outputs.argmax(dim=1) == labels
        accuracy = torch.mean(tensor_accuracy.float()).item()
        
        split_point = len(tensor_accuracy.float())//opts.n_agents
        accuracy_ags = []
        for agn in range(opts.n_agents):
            accuracy_ags.append(torch.mean(tensor_accuracy.float()[agn*split_point:(agn+1)*split_point]).item())

        unique_dict = {}

        for elem in sender_inputs:
            target = ""
            for dim in elem:
                target += f"{str(int(dim.item()))}-"
            target = target[:-1]
            if target not in unique_dict:
                unique_dict[target] = True

        print(f"| Accuracy on test set: {accuracy}")

        compute_mi_input_msgs(sender_inputs, messages)
        print_all = True
        multi_f = False

        print(f"entropy sender inputs {entropy(sender_inputs)}")
        print(f"mi sender inputs msgs {mutual_info(sender_inputs, messages)}")

        word_labels = get_word_labels(
            game, quary_data, is_gs, mode=opts.mode, device=device
        )
        #print(word_labels)
        #print("Number of word_labels, ", len(word_labels))

        if opts.dump_msg_folder:
            opts.dump_msg_folder.mkdir(exist_ok=True)
            msg_dict = {}

            output_msg = (
                f"messages_{opts.perceptual_dimensions}_vocab_{opts.vocab_size}_task_no_{opts.task_no}"
                f"_maxlen_{opts.max_len}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                f"_random_seed_{opts.random_seed}_data_seed_{opts.data_seed}_n_agents_{opts.n_agents}"
                f"_n_distractors_{opts.n_distractors}_train_size_{opts.train_samples}"
                f"_slr_{opts.sender_lr}_rlr_{opts.receiver_lr}_shidden_{opts.sender_hidden}"
                f"_rhidden_{opts.receiver_hidden}_semb_{opts.sender_embedding}"
                f"_remb_{opts.receiver_embedding}_mode_{opts.mode}"
                f"_temperature_{opts.temperature}_{opts.run_idx}.msg"
            )
            output_msg2 = (
                f"res_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}.msg"
            )
            output_file = opts.dump_msg_folder / output_msg
            output_file2 = opts.dump_msg_folder / output_msg2
                
            with open(output_file, "w") as f:
                f.write(f"{opts}\n")
                for (
                    sender_input,
                    message,
                    receiver_input,
                    receiver_output,
                    label,
                ) in zip(
                    sender_inputs, messages, receiver_inputs, receiver_outputs, labels
                ):
                    if (opts.mode == "gs" and opts.max_len == 1) or opts.mode == "ffw":
                        #sender_input = ",".join(map(str, sender_input.item()))
                        sender_input = ",".join(map(str, sender_input.tolist()))
                        distractors_list = receiver_input.tolist()
                        receiver_input = "; ".join(
                            [",".join(map(str, elem)) for elem in distractors_list]
                        )
                    elif opts.mode == "sym":
                        v_dict = np.eye(opts.perceptual_dimensions[0])
                        i_p, i_s = -1, -1
                        i_p1, i_p0, i_s1, i_s0 = -1, -1, -1, -1
                        for itr in range(len(v_dict)):
                            if v_dict[itr].tolist() == sender_input.tolist()[:opts.perceptual_dimensions[0]]:
                                i_p = itr
                            if v_dict[itr].tolist() == sender_input.tolist()[opts.perceptual_dimensions[0]:]:
                                i_s = itr
                            if v_dict[itr].tolist() == receiver_input[0].tolist()[:opts.perceptual_dimensions[0]]:
                                i_p0 = itr
                            if v_dict[itr].tolist() == receiver_input[0].tolist()[opts.perceptual_dimensions[0]:]:
                                i_s0 = itr
                            if v_dict[itr].tolist() == receiver_input[1].tolist()[:opts.perceptual_dimensions[0]]:
                                i_p1 = itr
                            if v_dict[itr].tolist() == receiver_input[1].tolist()[opts.perceptual_dimensions[0]:]:
                                i_s1 = itr
                        sender_input = "[" + str(i_p) + ", " + str(i_s) + "]"
                        receiver_input = "[[" + str(i_p0) + ", " + str(i_s0) + "]" + ", [" + str(i_p1) + ", " + str(i_s1) + "]]"
                    elif opts.mode == "gs" and print_all:
                        input_pairs = []
                        corresps = {}
                        for indx_1 in range(len(data_loader.s_matx[0])):
                            input_1 = data_loader.s_matx[0][indx_1]
                            for indx_2 in range(len(data_loader.s_matx[1])):
                                input_2 = data_loader.s_matx[1][indx_2]
                                this_val = np.concatenate(np.outer(input_1, input_2), axis=0)
                                input_pairs.append((torch.from_numpy(this_val).float(), indx_1, indx_2))
                        i_p, i_s0, i_s1 = -1, -1, -1
                        #print(input_pairs[0].tolist())
                        #print(sender_input.tolist())
                        for itr in range(len(input_pairs)):
                            if input_pairs[itr][0].tolist() == sender_input.tolist():
                                i_p = (input_pairs[itr][1], input_pairs[itr][2])
                            if input_pairs[itr][0].tolist() == receiver_input[0].tolist():
                                i_s0 = (input_pairs[itr][1], input_pairs[itr][2])
                            if input_pairs[itr][0].tolist() == receiver_input[1].tolist():
                                i_s1 = (input_pairs[itr][1], input_pairs[itr][2])
                        sender_input = str(i_p)
                        receiver_input = "[" + str(i_s0) + ", " + str(i_s1) + "]"
                    elif opts.mode == "otp" or opts.mode == "otp_rf":
                        input_pairs = []
                        corresps = {}
                        for indx_1 in range(len(data_loader.v_matx[0])):
                            input_1 = data_loader.v_matx[0][indx_1]
                            for indx_2 in range(len(data_loader.v_matx[1])):
                                input_2 = data_loader.v_matx[1][indx_2]
                                this_val = np.concatenate(np.outer(input_1, input_2), axis=0)
                                input_pairs.append((torch.from_numpy(this_val).float(), indx_1, indx_2))
                        i_p, i_s0, i_s1 = -1, -1, -1
                        #print(input_pairs[0].tolist())
                        #print(sender_input.tolist())
                        for itr in range(len(input_pairs)):
                            if input_pairs[itr][0].tolist() == sender_input.tolist():
                                i_p = (input_pairs[itr][1], input_pairs[itr][2])
                            if input_pairs[itr][0].tolist() == receiver_input[0].tolist():
                                i_s0 = (input_pairs[itr][1], input_pairs[itr][2])
                            if input_pairs[itr][0].tolist() == receiver_input[1].tolist():
                                i_s1 = (input_pairs[itr][1], input_pairs[itr][2])
                        sender_input = str(i_p)
                        receiver_input = "[" + str(i_s0) + ", " + str(i_s1) + "]"
                        #print(sender_input)
                        #print(receiver_input)
                    if print_all:
                        if opts.max_len == 1:
                            message = str(message.item())
                        elif len(message) == 1:
                            message = str(message[0])
                        else:
                            message = str(message[0]) + "_" + str(message[1])
                        receiver_output = receiver_output.argmax()
                        f.write(
                            f"{sender_input} -> {receiver_input} -> {message} -> {receiver_output} (label={label.item()})\n"
                        )

                    if message in msg_dict:
                        msg_dict[message] += 1
                    else:
                        msg_dict[message] = 1

                sorted_msgs = sorted(
                    msg_dict.items(), key=operator.itemgetter(1), reverse=True
                )
                f.write(
                    f"\nUnique target vectors seen by sender: {len(unique_dict.keys())}\n"
                )
                f.write(f"Unique messages produced by sender: {len(msg_dict.keys())}\n")
                f.write(f"Messagses: 'msg' : msg_count: {str(sorted_msgs)}\n")
                f.write(f"\nAccuracy: {accuracy}\n")
                for agn in range(opts.n_agents):
                    f.write(f"Accuracy with partner {agn+1}: {accuracy_ags[agn]}\n")

                if not multi_f:
                    curr_line = ""
                    to_print = ""
                    print_mat = []
                    # to finish this
                    print_line = []
                    sample_map = {}
                    sample_count = {}
                    space_size = opts.perceptual_dimensions[0]*opts.perceptual_dimensions[0]
                    no_samples = len(word_labels)//space_size
                    simple_labels = []
                    for word_i in range(space_size):
                        if len(word_labels[word_i]) > 1:
                            word_list_e = word_labels[word_i].tolist()
                            word_list_e = word_list_e if word_list_e[-1] != 0 else word_list_e[:-1]
                            word = ''
                            for w_il in word_list_e[:-1]:
                                word += str(w_il).zfill(3) + '-'
                            word += str(word_list_e[-1]).zfill(3)
                        else:
                            word_list_e = word_labels[word_i].tolist()
                            word = str(word_list_e[0]).zfill(3) + '-'
                            word += str(0).zfill(3)
                        simple_labels.append(word)
                        curr_line += str(word) + " "
                        print_line.append(word)
                        if (word_i + 1) % opts.perceptual_dimensions[0] == 0:
                            to_print += curr_line + "\n"
                            curr_line = ""
                            print_mat.append(np.array(print_line))
                            print_line = []
                    for sample_i in range(no_samples):
                        for word_i in range(space_size):
                            if len(word_labels[sample_i * space_size + word_i]) > 1:
                                word_list_e = word_labels[sample_i * space_size + word_i].tolist()
                                word_list_e = word_list_e if word_list_e[-1] != 0 else word_list_e[:-1]
                                word = ''
                                for w_il in word_list_e:
                                    word += str(w_il) + '-'
                            else:
                                word_list_e = word_labels[sample_i * space_size + word_i].tolist()
                                word = str(word_list_e[0]).zfill(3) + '-'
                                word += str(0).zfill(3)
                            if sample_i == 0:
                                sample_map[word_i] = [word]
                            else:
                                sample_map[word_i].append(word)
                    for word_i in range(space_size):
                        best_elem = max(set(sample_map[word_i]), key=sample_map[word_i].count)
                        sample_count[word_i] = sample_map[word_i].count(best_elem)/len(sample_map[word_i])
                    print_line = []
                    curr_line = ""
                    to_print = ""
                    print_count = []
                    for word_i in range(space_size):
                        count = sample_count[word_i]
                        curr_line += str(count) + " "
                        print_line.append(count)
                        if (word_i + 1) % opts.perceptual_dimensions[0] == 0:
                            to_print += curr_line + "\n"
                            curr_line = ""
                            print_count.append(np.array(print_line))
                            print_line = []
                    #print(sample_count)
                    np.set_printoptions(linewidth=np.inf)
                    f.write(f"{np.array(print_mat)}\n\n")
                    f.write(f"{np.array(print_count)}\n\n")
                    #f.write(f"Number of unique words: {len(set(word_labels))}\n")
                    #f.write(f"Words used in lexicon are: {set(word_labels)}\n")
                else:
                    space_size = opts.perceptual_dimensions[0]*opts.perceptual_dimensions[0]
                    list_of_dims = [range(1, elem + 1) for elem in self.perceptual_dimensions]
                    all_meanings = list(itertools.product(*list_of_dims))
                    no_samples = len(word_labels)//space_size
                    simple_labels = []
                    for word_i in range(space_size):
                        if len(word_labels[word_i]) > 1:
                            word_list_e = word_labels[word_i].tolist()
                            word_list_e = word_list_e if word_list_e[-1] != 0 else word_list_e[:-1]
                            word = ''
                            for w_il in word_list_e[:-1]:
                                word += str(w_il).zfill(3) + '-'
                            word += str(word_list_e[-1]).zfill(3)
                        else:
                            word_list_e = word_labels[word_i].tolist()
                            word = str(word_list_e[0]).zfill(3) + '-'
                            word += str(0).zfill(3)
                        f.write(f"{all_meanings[word_i]}: {word}\n\n")
                        
                    #print(sample_count)
                    #np.set_printoptions(linewidth=np.inf)
                    #f.write(f"Number of unique words: {len(set(word_labels))}\n")
                    #f.write(f"Words used in lexicon are: {set(word_labels)}\n")
            
            if opts.max_len == 1:
                #carr_sc = 0
                carr_sc = get_carr_score(tuple(opts.perceptual_dimensions), print_mat)
                with open(output_file2, "w") as g:
                    g.write(f"{accuracy}\n") 
                    g.write(f"{len(set(simple_labels))}\n") 
                    g.write(f"{carr_sc}\n") 



if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
