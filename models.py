from sys import maxsize

import math
from distutils.util import strtobool
import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import cosine_similarity as d_cos, normalize

from dilated_lstm import DilatedLSTM


def layer_init(layer, std=np.sqrt(2), bias_const=0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def weight_init(layer):
    if type(layer) == torch.nn.modules.conv.Conv2d or \
            type(layer) == torch.nn.Linear:
        torch.nn.init.orthogonal_(layer.weight.data)
        if layer.bias is not None:
            torch.nn.init.constant_(layer.bias.data, 0)


def init_hidden(n_workers, h_dim, device, grad=False):
    return (torch.zeros(n_workers, h_dim, requires_grad=grad).to(device),
            torch.zeros(n_workers, h_dim, requires_grad=grad).to(device))


class FeudalNetwork(nn.Module):
    def __init__(self,
                 args,
                 time_horizon=3,
                 dilation=5,
                 device=torch.device("cuda"),
                 mlp=True):

        super().__init__()
        self.num_workers = args.city_num
        self.time_horizon = time_horizon
        self.dim_input = args.line_num + args.supply_forward_steps * args.city_num + args.demand_forward_steps * args.line_num + 1
        self.dilation = dilation
        self.n_actions = [args.decision_width[i] * (args.num_actions_to_choose[i] + 1) for i in range(args.city_num)]
        self.device = device
        self.k = 4
        dim_local = [1 + args.supply_forward_steps + (args.demand_forward_steps + 1) * len(args.city_line_name[i]) for i in range(args.city_num)]

        self.percept = Perception(self.dim_input, self.dim_input, mlp)
        self.manager = Manager(self.time_horizon, self.dim_input, self.dilation, args, device)
        self.worker = nn.ModuleList(
            [Worker(self.time_horizon, self.dim_input, self.k, self.n_actions[i], dim_local[i], device) for i in range(self.num_workers)])

        self.hidden_m = init_hidden(1, self.dilation * self.dim_input, device=device, grad=True)

        self.args = args
        self.to(device)
        self.apply(weight_init)

    def forward(self, x, x_local, goals, states, save=True):
        z = self.percept(x)
        print(z)
        goal, hidden_m, state, value_m = self.manager(z, self.hidden_m)

        if len(goals) > (2 * self.time_horizon + 1):
            goals.pop(0)
            states.pop(0)

        goals.append(goal)
        states.append(state.detach())

        value_w = []
        logits, my_value_w = self.worker[0](z, x_local[0], goals[:self.time_horizon + 1])
        value_w.append(my_value_w)
        for i in range(1, self.num_workers):
            my_logits, my_value_w = self.worker[i](z, x_local[i], goals[:self.time_horizon + 1])
            logits = torch.cat((logits, my_logits), dim=1)
            value_w.append(my_value_w)

        if save:
            self.hidden_m = hidden_m

        return logits, goals, states, value_m, value_w

    def intrinsic_reward(self, states, goals):
        t = self.time_horizon
        r_i = torch.zeros((1, 1)).to(self.device)
        for i in range(1, self.time_horizon + 1):
            r_i = r_i + d_cos(states[t] - states[t - i], goals[t - i]).unsqueeze(-1)
        r_i = r_i.detach()
        return r_i / self.time_horizon

    def state_goal_cosine(self, states, goals):
        return self.manager.state_goal_cosine(states, goals)

    def repackage_hidden(self):
        def repackage_rnn(x):
            return [item.detach() for item in x]

        self.hidden_m = repackage_rnn(self.hidden_m)

    def init_obj(self):
        template = torch.zeros(1, self.dim_input)
        goals = [torch.zeros_like(template).to(self.device) for _ in range(2 * self.time_horizon + 1)]
        states = [torch.zeros_like(template).to(self.device) for _ in range(2 * self.time_horizon + 1)]
        return goals, states


class Perception(nn.Module):
    def __init__(self, input_dim, d, mlp=True):
        super().__init__()

        if mlp:
            self.percept = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Linear(128, d),
                nn.ReLU())
        else:
            self.percept = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=8, stride=4),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=4, stride=2),
                nn.ReLU(),
                nn.modules.Flatten(),
                nn.Linear(32 * 9 * 9, d),
                nn.ReLU())

    def forward(self, x):
        return self.percept(x)


class Manager(nn.Module):
    def __init__(self, c, d, r, args, device):
        super().__init__()
        self.time_horizon = c  # Time Horizon
        self.dim_input = d  # Hidden dimension size
        self.dilation = r  # Dilation level

        self.device = device

        self.Mspace = nn.Linear(self.dim_input, self.dim_input)
        self.Mrnn = DilatedLSTM(self.dim_input, self.dim_input, self.dilation)
        self.critic = nn.Linear(self.dim_input, 1)

    def forward(self, z, hidden):
        state = self.Mspace(z).relu()
        goal_hat, hidden = self.Mrnn(state, hidden)
        value_est = self.critic(goal_hat)

        goal = normalize(goal_hat)
        state = state.detach()

        return goal, hidden, state, value_est

    def state_goal_cosine(self, states, goals):
        t = self.time_horizon
        cosine_dist = d_cos(states[t + self.time_horizon] - states[t], goals[t])
        cosine_dist = cosine_dist.unsqueeze(-1)
        return cosine_dist


class Worker(nn.Module):
    def __init__(self, c, d, k, num_actions, dim_local, device):
        super().__init__()
        self.time_horizon = c
        self.dim_input = d
        self.k = k
        self.num_actions = num_actions
        self.device = device
        hidden_layer_width = self.k * self.num_actions * 2

        self.network = nn.Sequential(
            nn.Linear(self.dim_input + dim_local, hidden_layer_width),
            nn.ReLU(),
            nn.Linear(hidden_layer_width, self.k * self.num_actions)
        )

        self.phi = nn.Linear(d, k, bias=False)
        self.time_horizonritic = nn.Sequential(
            nn.Linear(self.k * self.num_actions, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, z, x_local, goals):
        goals = torch.stack(goals).detach().sum(dim=0)
        w = self.phi(goals)
        z = torch.cat((z, x_local), dim=1)
        hidden = self.network(z)
        value_est = self.time_horizonritic(hidden)

        u = hidden.reshape(hidden.shape[0], self.k, self.num_actions)
        logits = torch.einsum("bk, bka -> ba", w, u)
        return logits, value_est
