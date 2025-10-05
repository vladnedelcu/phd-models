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
from egg.zoo.context_game2.util import (
    compute_baseline_accuracy,
    compute_mi_input_msgs,
    dump_sender_receiver,
    get_word_labels,
    entropy,
    mutual_info,
    get_carr_score,
    get_F,
    best_by_gamma,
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
        "--mode",
        type=str,
        default="gs",
        help="Selects whether Reinforce or GumbelSoftmax relaxation is used for training {gs only at the moment}"
        "(default: rf)",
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
    #for idx in range(100, 140, opts.checkpoint_idx):
    for idx in range(60, 100, opts.checkpoint_idx):
        pref = (
                    f"p3_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                    f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}"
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
        #print(print_mat)
        no_categs = len(set([y for x in print_mat for y in x]))
        
        try:
            with time_limit(2400):
                carr_sc = get_carr_score(tuple(opts.perceptual_dimensions), print_mat)
        except TimeoutException as e:
            print("Timed out!")
            return
        
        print(carr_sc, no_categs)
        output_msg = (
                        f"carr3_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                        f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}"
                        f"_{opts.run_idx}_{idx}.msg"
                    )
        output_file = opts.dump_msg_folder / output_msg
        with open(output_file, "w") as g:
            g.write(f"{carr_sc}\n")
            g.write(f"{no_categs}\n")
            #g.write(f"{sum(carr_sc)/len(carr_sc)}\n")
            g.write(f"{carr_sc/no_categs}\n")

def compute_inf_file_list(opts):
    for idx in range(100, 140, opts.checkpoint_idx):
        pref = (
                    f"p2_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                    f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}"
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
                for number in content.split():
                    print_mat.append(int(number))
                content = f.readline().strip()
                counter += 1
        #print(print_mat)
        #print(len(print_mat))
        (comp, inf) = get_F(print_mat)
        print(comp, inf)
     
def compute_inf_file_list_test(opts, pref):
    accs,cmps=[],[]
    #best_by_gamma()
    for idx in range(0, 2, 2):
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
                for number in content.split():
                    print_mat.append(int(float(number)))
                content = f.readline().strip()
                counter += 1
        #print(print_mat)
        #print(len(print_mat))
        (comp, inf) = get_F(print_mat)
        print(comp, inf)
        
def compute_sbs_file_list(opts):
    best_by_gamma()
    #for idx in range(100, 140, opts.checkpoint_idx):
    for idx in range(60, 100, opts.checkpoint_idx):
        pref = (
                    f"p3_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                    f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}"
                    f"_{idx}.msg"
                )
                
        pref2 = (
                    f"carr3_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                    f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}"
                    f"_{opts.run_idx}_{idx}.msg"
            )
            
        path2 = opts.dump_msg_folder / pref2
        with open(path2, "r") as g:
            cmplxs0 = (eval(g.readline().strip()))
            elems0 = (eval(g.readline().strip()))
            cmplxs_elems0 = (eval(g.readline().strip()))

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
                for number in content.split():
                    print_mat.append(int(number))
                content = f.readline().strip()
                counter += 1
        #print(print_mat)
        #print(len(print_mat))
        (comp, inf) = get_F(print_mat)
        print(comp, inf, cmplxs0)
        
def compute_inf_file_vec(opts):
    pref1 = (
                f"comp_an_homog_4.txt"
            )
    path1 = opts.dump_msg_folder / pref1
    with open(path1, "r") as f:
        homog_acc = []
        homog_cmp = []
        homog_cmp2 = []
        content = f.readline()
        while content != "":
            vals = content.split()
            homog_cmp.append(float(vals[0]))
            homog_acc.append(float(vals[1]))
            homog_cmp2.append(float(vals[2]))
            content = f.readline().strip()

        print(homog_acc, homog_cmp, homog_cmp2)
        
    pref2 = (
                f"comp_an_heterog_4.txt"
            )
    path2 = opts.dump_msg_folder / pref2
    with open(path2, "r") as f:
        heterog_acc = []
        heterog_cmp = []
        heterog_cmp2 = []
        content = f.readline()
        while content != "":
            vals = content.split()
            heterog_cmp.append(float(vals[0]))
            heterog_acc.append(float(vals[1]))
            heterog_cmp2.append(float(vals[2]))
            content = f.readline().strip()

        print(heterog_acc, heterog_cmp, heterog_cmp2)

def plot_stats(opts):
    pref = (
                f"carr3_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_2"
                f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}"
            )
    suf = (f"_{opts.run_idx}_{opts.checkpoint_idx}.msg")
    cmplxs0, elems0, cmplxs_elems0 = [], [], []
    for path in os.listdir(opts.dump_msg_folder):
        if not path.startswith(pref):
            continue
        if int(path[77:80]) not in [507,512,518]:
            continue
        #if int(path[-6:-4]) > 80:
        #    continue
        #print(path)
        path = opts.dump_msg_folder / path
        with open(path, "r") as f:
            cmplxs0.append(eval(f.readline().strip()))
            elems0.append(eval(f.readline().strip()))
            cmplxs_elems0.append(eval(f.readline().strip()))
            
    pref = (
                f"carr3_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_3"
                f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}"
            )
    suf = (f"_{opts.run_idx}_{opts.checkpoint_idx}.msg")
    cmplxs1, elems1, cmplxs_elems1 = [], [], []
    for path in os.listdir(opts.dump_msg_folder):
        if not path.startswith(pref):
            continue
        if int(path[77:80]) not in [507,512,518]:
            continue
        #if int(path[-6:-4]) > 80:
        #    continue
        #print(path)
        path = opts.dump_msg_folder / path
        with open(path, "r") as f:
            cmplxs1.append(eval(f.readline().strip()))
            elems1.append(eval(f.readline().strip()))
            cmplxs_elems1.append(eval(f.readline().strip()))
        
    print(cmplxs0, cmplxs1)
    print(elems0, elems1)
    print(cmplxs_elems0, cmplxs_elems1)
    return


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
        compute_inf_file_list(opts)
        return
        
    if opts.run_stats == 6:
        compute_inf_file_list_test(opts, "lang4.msg")
        return
        
    if opts.run_stats == 4:
        compute_inf_file_vec(opts)
        return
        
    if opts.run_stats == 5:
        compute_sbs_file_list(opts)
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
    )

    train_data, validation_data, test_data, quary_data = data_loader.get_iterators()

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
        sender = Sender2(n_features=data_loader.n_features, n_hidden=opts.sender_hidden)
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
            receiver_i.append(Receiver(n_features=data_loader.n_features, n_hidden=opts.receiver_hidden))

            receivers.append(core.RnnReceiverGS(
                receiver_i[-1],
                opts.vocab_size,
                opts.receiver_embedding,
                opts.receiver_hidden,
                cell=opts.receiver_cell,
            ))

        game = core.SenderReceiverRnnGS(sender, receivers, loss)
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
        game = core.SymbolGameReinforce(sender, receivers, loss_rf, sender_entropy_coeff=0.2, receiver_entropy_coeff=0.0)
    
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
                f"p3_task_no_{opts.task_no}_bsize_{opts.batch_size}_heterog_value_{opts.heterog_value}"
                f"_rhidden_{opts.receiver_hidden}_temperature_{opts.temperature}_mode_{opts.mode}_{opts.run_idx}"
            )
    #callbacks = [core.ConsoleLogger(as_json=True), core.CheckpointSaver(checkpoint_path=opts.dump_msg_folder,prefix=pref)]
    callbacks = [core.ConsoleLogger(as_json=True), core.CheckpointPrinter(checkpoint_path=opts.dump_msg_folder,
                                                  checkpoint_start=2, checkpoint_freq=2, prefix=pref, dataset=quary_data)]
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
                    if opts.mode == "gs" or opts.mode == "ffw":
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
                    else:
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
                    #if is_gs:
                    #if len(message) == 1:
                    message = str(message.item())
                    #else:
                    #    message = str(message[0]) + "_" + str(message[1])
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
                    word = word_labels[word_i].item()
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
                        word = word_labels[sample_i * space_size + word_i].item()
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
