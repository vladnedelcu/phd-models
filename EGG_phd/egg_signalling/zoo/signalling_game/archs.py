# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F

class Sender(nn.Module):
    def __init__(self, n_features, vocab_size, n_layers=3, n_hidden=100, dropout=0.0):
        super(Sender, self).__init__()
        fcs = []
        fcs.append(nn.Linear(n_features, n_hidden))
        #print(n_features)
        for _ in range(n_layers-1):
            fcs.append(nn.Linear(n_hidden, n_hidden))
        fcs.append(nn.Linear(n_hidden, vocab_size))
        fcs.append(nn.Dropout(p=dropout))
        self.fcs = nn.ModuleList(fcs)

    def forward(self, x, _aux_input=None):
        for fc in self.fcs[:-2]:
            x = fc(x)
            x = F.leaky_relu(x)

        x = self.fcs[-2](x)
        x = self.fcs[-1](x)
        return x.log_softmax(dim=-1)
        
class Sender2(nn.Module):
    def __init__(self, n_features, n_hidden=100, n_layers=3):
        super(Sender2, self).__init__()
        fcs = []
        fcs.append(nn.Linear(n_features, n_hidden))
        #print(n_features)
        for _ in range(n_layers-1):
            fcs.append(nn.Linear(n_hidden, n_hidden))
        self.fcs = nn.ModuleList(fcs)

    def forward(self, x, _aux_input=None):
        for fc in self.fcs:
            x = fc(x)
            x = F.leaky_relu(x)

        return x

class Sender3(nn.Module):
    def __init__(self, n_features, n_hidden=100):
        super(Sender3, self).__init__()
        self.fc1 = nn.Linear(n_features, n_hidden)

    def forward(self, x, _aux_input=None):
        return self.fc1(x).tanh()


class Receiver2(nn.Module):
    def __init__(self, n_features, n_layers=1, n_hidden=100):
        super(Receiver, self).__init__()
        fcs = []
        fcs.append(nn.Linear(n_features, n_hidden))

        for _ in range(n_layers-1):
            fcs.append(nn.Linear(n_hidden, n_hidden))

        self.fcs = nn.ModuleList(fcs)


    def forward(self, x, _input, _aux_input=None):
        for fc in self.fcs[:-1]:
            _input = fc(_input)
            _input = F.leaky_relu(_input)

        embedded_input = self.fcs[-1](_input)

        energies = torch.matmul(embedded_input, torch.unsqueeze(x, dim=-1))
        return energies.squeeze()


class Receiver(nn.Module):
    def __init__(self, n_features, n_hidden):
        super(Receiver, self).__init__()
        self.fc1 = nn.Linear(n_features, n_hidden)

    def forward(self, x, _input, _aux_input=None):
        embedded_input = self.fc1(_input).tanh()
        energies = torch.matmul(embedded_input, torch.unsqueeze(x, dim=-1))
        return energies.squeeze()
