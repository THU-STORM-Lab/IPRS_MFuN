#coding:utf-8
from __future__ import absolute_import
from __future__ import print_function

import sys
import os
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
from torch.utils.tensorboard import SummaryWriter
# sys.stdout = open(os.devnull, 'w')
from parse_args import parse_args

def print_weights(model):
    for name, value in model.named_parameters():
        print(name, value)

if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.day}_{args.step_time}_{args.total_episodes}_{args.seed}_"+str(datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs( f"model_para/{run_name}" )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    feudalnet = FeudalNetwork(args).to(device)
    optimizer = torch.optim.RMSprop(feudalnet.parameters(), lr=args.learning_rate, eps=1e-5)   # RMSprop
        
    start_time = time.time()
    global_step = 0
    epsilon = 0

    feudal_goals, feudal_states = feudalnet.init_obj()
    _Simulator = Simulator(args)

    for episode in range(0,args.total_episodes):
        print(f'\n----- Episode  {episode+1} of  {args.total_episodes}')

        logprobs = torch.zeros(args.city_num, args.num_steps*args.iterations_episode).to(device)
        entropys = torch.zeros(args.city_num, args.num_steps*args.iterations_episode).to(device)
        rewards_regular = torch.zeros(args.city_num, args.num_steps*args.iterations_episode).to(device)
        worker_values = torch.zeros(args.city_num, args.num_steps*args.iterations_episode).to(device)
        manager_values = torch.zeros(args.num_steps*args.iterations_episode).to(device)
        intrinsic_rewards = torch.zeros(args.city_num,args.num_steps*args.iterations_episode).to(device)
        distance = torch.zeros(args.num_steps*args.iterations_episode).to(device)
        manager_ret = torch.zeros(args.num_steps*args.iterations_episode).to(device)
        worker_ret = torch.zeros(args.city_num, args.num_steps*args.iterations_episode).to(device)
        
        _Simulator.reset(episode)
        _sum_pos_reward = 0
        _sum_penalty1 = 0
        global_step+=1

        # Detaching LSTMs and goals
        feudalnet.repackage_hidden()
        feudal_goals = [g.detach() for g in feudal_goals]
        feudal_states = [s.detach() for s in feudal_states]

        # simulation
        for step in range(0, args.num_steps):
            _Simulator.update_time()
            _Simulator.obtainOrderSet()
            _Simulator.obtainDriverSet()
            next_obs = _Simulator.get_state()

            x, x_local, decision_mask = input_integret(next_obs,args)
            logits, feudal_goals, feudal_states, manager_value, worker_value \
                = feudalnet(x, x_local, feudal_goals, feudal_states)
            action, logprob, entropy = get_action(logits, decision_mask, args, device)

            manager_values[step] = torch.squeeze(manager_value)
            distance[ step] = torch.squeeze(feudalnet.state_goal_cosine(feudal_states, feudal_goals))
            for i in range(args.city_num):
                worker_values[i, +step] = torch.squeeze(worker_value[i])
                logprobs[i, step] = torch.squeeze(logprob[i])
                entropys[i, +step] = torch.squeeze(entropy[i])
                _intrinsic_rewards = torch.squeeze(feudalnet.intrinsic_reward(feudal_states, feudal_goals))
                intrinsic_rewards[i,  step] = _intrinsic_rewards

            # take actions
            lost_cus,arrived_driver,wrong_sleep = _Simulator.take_action(action)
            for i in range(args.city_num):
                rewards_regular[i, step] = torch.tensor(-lost_cus[i]*args.penalty1)

            # add rewards of arrived vehicle at their depature time
            for driver in arrived_driver:
                if driver[0] <= step:
                    rewards_regular[args.ocity[driver[1]],driver[0]] += driver[2] 
                    _sum_pos_reward += driver[2] 
            _sum_penalty1 -= sum(lost_cus) * args.penalty1 

        writer.add_scalar("revenues/positive_reevenue", _sum_pos_reward, global_step)
        writer.add_scalar("revenues/penalty1", _sum_penalty1, global_step)
        writer.add_scalar("revenues/total_revenue", int(_sum_pos_reward+_sum_penalty1), global_step)

        with torch.no_grad():
            logits, feudal_goals, feudal_states, manager_value, worker_value \
                = feudalnet(x, x_local, feudal_goals, feudal_states, save=False)

            next_worker_value = [torch.squeeze(i).detach() for i in worker_value]
            next_manager_value = torch.squeeze(manager_value).detach()
        
        # calculate advantages
        ret_m = next_manager_value
        ret_w = next_worker_value
        for t in reversed(range(args.num_steps*args.iterations_episode)):
            if t % args.num_steps == args.num_steps - 1:
                ret_m = sum(rewards_regular[:,t]) + args.gamma_m * ret_m * 0
                ret_w = [rewards_regular[i,t] + args.gamma_w * ret_w[i] * 0 for i in range(args.city_num)]

            else:
                ret_m = sum(rewards_regular[:,t]) + args.gamma_m * ret_m
                ret_w = [rewards_regular[i,t] + args.gamma_w * ret_w[i]  for i in range(args.city_num)]
 
            manager_ret[t] = ret_m
            for i in range(args.city_num):
                worker_ret[i,t] = ret_w[i]
        manager_ret = (manager_ret - manager_ret.mean())/(1e-8 + manager_ret.std())
        worker_ret = (worker_ret - worker_ret.mean())/(1e-8 + worker_ret.std())
        manager_advantages = manager_ret - manager_values
        worker_advantages = worker_ret + args.alpha * intrinsic_rewards - worker_values

        # Workers loss
        wp_loss = -(worker_advantages[0,:].detach() * logprobs[0,:]).mean()
        wv_loss = 0.5 * ((worker_advantages[0,:]) ** 2).mean()
        entropy_loss = entropys[0,:].mean()
        for i in range(1, args.city_num):
            wp_loss += -(worker_advantages[i,:].detach() * logprobs[i,:]).mean()
            wv_loss += 0.5 * ((worker_advantages[i,:]) ** 2).mean()
            entropy_loss += entropys[i,:].mean()
        worker_loss = wp_loss - args.ent_coef * entropy_loss + wv_loss * args.vf_coef

        # Manager loss
        mp_loss = - (manager_advantages.detach() * distance).mean()
        mv_loss = 0.5 * ((manager_advantages) ** 2).mean()
        manager_loss = mp_loss + mv_loss * args.vf_coef
        loss = worker_loss + manager_loss

        # update parametrers
        with torch.autograd.set_detect_anomaly(True):    
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(feudalnet.parameters(), args.max_grad_norm)
            optimizer.step()

        # save parameters
        if episode % 100==0:
            para_state = {'net':feudalnet.state_dict(), 'optimizer':optimizer.state_dict(), 'episode':episode}
            episode_name = f"{episode}"
            para_dir = f'model_para/{run_name}/manager_para_{episode_name}.pth'
            torch.save(para_state, para_dir)

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/worker_value_loss", wv_loss.item(), global_step)
        writer.add_scalar("losses/manager_value_loss", mv_loss.item(), global_step)
        writer.add_scalar("losses/worker_policy_loss", wp_loss.item(), global_step)
        writer.add_scalar("losses/manager_policy_loss", mp_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    writer.close()


 

