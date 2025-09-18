# coding=utf-8
from __future__ import absolute_import
from __future__ import print_function

import sys
import os
import argparse
import random
import datetime
import numpy as np
import torch
import time
import torch.nn as nn
import torch.optim as optim
from distutils.util import strtobool
import torch.nn.functional as F
from models import FeudalNetwork
from simulator import Simulator
from utils import input_integret, get_action
from parse_args import parse_args

sys.stdout = open(os.devnull, 'w')


def print_weights(model):
    for name, value in model.named_parameters():
        print(name, value)


def test(iter_name, dir_name):
    args = parse_args()
    dir = "model_para/" + str(dir_name) + "/manager_para_" + str(iter_name) + ".pth"

    # seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    feudalnet = FeudalNetwork(args).to(device)
    optimizer = torch.optim.RMSprop(feudalnet.parameters(), lr=args.learning_rate, eps=1e-5)  # RMSprop

    txtName = "reward_output_test" + str(iter_name) + ".txt"
    f = open(txtName, "w")

    global_step = 0
    epsilon = 0

    feudal_goals, feudal_states = feudalnet.init_obj()
    feudalnet.load_state_dict(torch.load(dir)['net'])

    print("weights")
    print_weights(feudalnet)

    _Simulator = Simulator(args)

    _serve_rate = []
    _pos_reward = []
    _penalty = []
    _total_reward = []
    args.total_episodes = 30

    for episode in range(0, args.total_episodes):
        print('\n----- Episode', str(episode + 1), 'of', str(args.total_episodes))

        logprobs = torch.zeros(args.city_num, args.num_steps * args.iterations_episode).to(device)
        entropys = torch.zeros(args.city_num, args.num_steps * args.iterations_episode).to(device)
        rewards_regular = torch.zeros(args.city_num, args.num_steps * args.iterations_episode).to(device)
        worker_values = torch.zeros(args.city_num, args.num_steps * args.iterations_episode).to(device)
        manager_values = torch.zeros(args.num_steps * args.iterations_episode).to(device)
        intrinsic_rewards = torch.zeros(args.city_num, args.num_steps * args.iterations_episode).to(device)
        distance = torch.zeros(args.num_steps * args.iterations_episode).to(device)
        manager_ret = torch.zeros(args.num_steps * args.iterations_episode).to(device)
        worker_ret = torch.zeros(args.city_num, args.num_steps * args.iterations_episode).to(device)

        _Simulator.reset(episode)
        _sum_pos_reward = 0
        _sum_penalty = 0
        global_step += 1

        # Detaching LSTMs and goals
        feudalnet.repackage_hidden()
        feudal_goals = [g.detach() for g in feudal_goals]
        feudal_states = [s.detach() for s in feudal_states]

        for step in range(0, args.num_steps):  # num_step (23-4)*6
            # inialization
            _Simulator.update_time()
            _Simulator.obtainOrderSet()
            _Simulator.obtainDriverSet()
            next_obs = _Simulator.get_state()

            x, x_local, decision_mask = input_integret(next_obs, args)
            logits, feudal_goals, feudal_states, manager_value, worker_value \
                = feudalnet(x, x_local, feudal_goals, feudal_states)
            action, logprob, entropy = get_action(logits, decision_mask, args, device)

            manager_values[step] = torch.squeeze(manager_value)
            distance[step] = torch.squeeze(feudalnet.state_goal_cosine(feudal_states, feudal_goals))
            for i in range(args.city_num):
                worker_values[i, +step] = torch.squeeze(worker_value[i])
                logprobs[i, step] = torch.squeeze(logprob[i])
                entropys[i, +step] = torch.squeeze(entropy[i])
                _intrinsic_rewards = torch.squeeze(feudalnet.intrinsic_reward(feudal_states, feudal_goals))
                intrinsic_rewards[i, step] = _intrinsic_rewards

            # take actions
            lost_cus, arrived_driver, wrong_sleep = _Simulator.take_action(action)
            for i in range(args.city_num):
                rewards_regular[i, step] = torch.tensor(-lost_cus[i] * args.penalty1)
            # add rewards of arrived vehicle at their depature time
            for driver in arrived_driver:
                if driver[0] <= step:
                    rewards_regular[args.ocity[driver[1]], driver[0]] += driver[2]
                    _sum_pos_reward += driver[2]

            _sum_penalty -= sum(lost_cus) * args.penalty1

        # output rewards
        np.save("drivers_log_" + str(episode) + ".npy", _Simulator.drivers_log)
        _Simulator.orders_log[:, :, 0] = _Simulator.orders_log[:, :, 0] - _Simulator.orders_log[:, :, 1] - _Simulator.orders_log[:, :, 2]
        np.save("orders_log" + str(episode) + ".npy", _Simulator.orders_log)
        np.save("arrive_log" + str(episode) + ".npy", np.array(_Simulator.arrive_log))
        f.write('episode ' + str(episode) + '\n')
        total_served = 0
        total_order_num = 0
        for i in range(args.line_num):
            counter_served = 0
            counter_unserved = 0

            for j in _Simulator.orderServed[i]:
                if j == 1:
                    counter_served += 1

                elif j == -1:
                    counter_unserved += 1
            total_served += counter_served
            total_order_num += len(_Simulator.orderServed[i])
            f.write(str([i, len(_Simulator.orderServed[i]), counter_served, counter_unserved,
                         counter_served / max(1, len(_Simulator.orderServed[i]))]) + '\n')

        f.write(str([total_order_num, total_served, total_served / total_order_num]) + '\n')
        f.write("Total positive reward:" + str(_sum_pos_reward) + '\n')
        f.write("Total penalty:" + str(_sum_penalty) + '\n')
        f.write("Total reward (penalty considered):" + str(int(_sum_pos_reward + _sum_penalty)) + '\n')

        _serve_rate.append(total_served / total_order_num)
        _pos_reward.append(_sum_pos_reward)
        _penalty.append(_sum_penalty)
        _total_reward.append(int(_sum_pos_reward + _sum_penalty))

    f.write("Total served rate:" + str(np.average(_serve_rate)) + '\n')
    f.write("Total positive reward:" + str(np.average(_pos_reward)) + '\n')
    f.write("Total penalty:" + str(np.average(_penalty)) + '\n')
    f.write("Total reward (penalty considered):" + str(np.average(_total_reward)) + '\n')
    f.close()


if __name__ == "__main__":
    test(2100, "5_20_10000_1_2023-05-03_13-39-58")
