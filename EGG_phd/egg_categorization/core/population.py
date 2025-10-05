# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import itertools

import numpy as np
import torch.nn as nn


class UniformAgentSampler(nn.Module):
    # NB: only a module to facilitate checkpoint persistance
    def __init__(self, senders, receivers, losses, seed=1234):
        super().__init__()

        np.random.seed(seed)

        self.senders = nn.ModuleList(senders)
        self.receivers = nn.ModuleList(receivers)
        self.losses = list(losses)

    def forward(self):
        s_idx, r_idx, l_idx = (
            np.random.choice(len(self.senders)),
            np.random.choice(len(self.receivers)),
            np.random.choice(len(self.losses)),
        )
        return (
            self.senders[s_idx],
            self.receivers[r_idx],
            self.losses[l_idx],
        )


class FullSweepAgentSampler2(nn.Module):
    # NB: only a module to facilitate checkpoint persistance
    def __init__(self, senders, receivers, losses):
        super().__init__()

        self.senders = nn.ModuleList(senders)
        self.receivers = nn.ModuleList(receivers)
        self.losses = list(losses)

        self.senders_order = list(range(len(self.senders)))
        self.receivers_order = list(range(len(self.receivers)))
        self.losses_order = list(range(len(self.losses)))

        self.reset_order()

    def reset_order(self):
        np.random.shuffle(self.senders_order)
        np.random.shuffle(self.receivers_order)
        np.random.shuffle(self.losses_order)

        self.iterator = itertools.product(
            self.senders_order, self.receivers_order, self.losses_order
        )

    def forward(self):
        try:
            sender_idx, recv_idx, loss_idx = next(self.iterator)
        except StopIteration:
            self.reset_order()
            sender_idx, recv_idx, loss_idx = next(self.iterator)
        return self.senders[sender_idx], self.receivers[recv_idx], self.losses[loss_idx]
    
class FullSweepAgentSampler(nn.Module):
    # NB: only a module to facilitate checkpoint persistance
    def __init__(self, sender, receivers, loss):
        super().__init__()

        self.receivers = nn.ModuleList(receivers)
        self.sender = sender
        self.loss = loss

        self.receivers_order = list(range(len(self.receivers)))
        self.useless_order = list(range(len(self.receivers)))

        self.reset_order()

    def reset_order(self):
        np.random.shuffle(self.receivers_order)

        self.iterator = itertools.product(
            self.receivers_order, self.useless_order
        )

    def forward(self):
        try:
            recv_idx, _ = next(self.iterator)
        except StopIteration:
            self.reset_order()
            recv_idx, _ = next(self.iterator)
        return self.sender, self.receivers[recv_idx], self.loss, recv_idx


class PopulationGame(nn.Module):
    def __init__(self, game, agents_loss_sampler):
        super().__init__()

        self.game = game
        self.agents_loss_sampler = agents_loss_sampler
        self.recv_idx = -1

    def forward(self, *args, **kwargs):
        sender, receiver, loss, self.recv_idx = self.agents_loss_sampler()
        print(*args)
        print(**kwargs)

        return self.game(sender, receiver, loss, *args, **kwargs)

    def get_recv_idx(self):
        return self.recv_idx