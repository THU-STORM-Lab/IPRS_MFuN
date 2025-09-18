import argparse
import os
import numpy as np
from distutils.util import strtobool


def parse_args():
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default=os.path.basename(__file__).rstrip(".py"),
                        help="the name of this experiment")
    parser.add_argument("--seed", type=int, default=1,
                        help="seed of the experiment")
    parser.add_argument("--torch-deterministic", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
                        help="if toggled, `torch.backends.cudnn.deterministic=False`")
    parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
                        help="if toggled, cuda will be enabled by default")

    # main中用于控制仿真进程的参数
    parser.add_argument("--day", type=int, default=5,
                        help="weekday of the experiment")
    parser.add_argument("--step-time", type=int, default=20,
                        help="real step_time")
    parser.add_argument("--total-episodes", type=int, default=10000,
                        help="total_episodes")
    parser.add_argument("--iterations-episode", type=int, default=1,
                        help="iterations_episode")
    parser.add_argument("--num-steps", type=int, default=60,  # 114
                        help="the num_steps to run in environment per policy rollout")

    # mian中针对回报值的规范化参数
    parser.add_argument("--penalty1", type=float, default=0.5,
                        help="penalty1 for lossing customers")
    parser.add_argument("--penalty2", type=int, default=500,
                        help="penalty2 for arrive to wrong place")
    parser.add_argument("--scaling-parameter", type=int, default=100,
                        help="reward scaeling_parameter")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="alpha for instric reward")

    # simulator中环境定义参数
    parser.add_argument("--city-num", type=int, default=7,
                        help="city_num")
    parser.add_argument("--line-num", type=int, default=12,
                        help="line_num")
    parser.add_argument("--begin-time", type=int, default=60 * 3,
                        help="begin_time of the simulation clock")
    parser.add_argument("--vehicle-cap", type=int, default=6,
                        help="vehicle_capacity")
    parser.add_argument("--per-cost", type=float, default=0.0005,  # 0.5yuan/km
                        help="per_cost cost for per distance")
    parser.add_argument("--max-work-len", type=int, default=60 * 10,
                        help="max_work_len for the driver")
    parser.add_argument("--limiting-work-len", type=int, default=60 * 8,
                        help="limiting_work_len for the driver")
    parser.add_argument("--time-to-consider-1", type=int, default=40,
                        help="time_to_consider_1: the advance time of an order to be considered in VRP")
    parser.add_argument("--time-to-consider-2", type=int, default=120,
                        help="time_to_consider_2: the advance time of an order to be considered in RL states")

    # simulator中具体指派车辆的MILP目标函数参量
    parser.add_argument("--beta1", type=float, default=5,
                        help="beta1 in program for choosing vehicle")
    parser.add_argument("--beta2", type=float, default=0.002,
                        help="beta2 in program for choosing vehicle")
    parser.add_argument("--beta3", type=float, default=1,
                        help="beta3 in program for choosing vehicle")

    # mian中训练参数
    parser.add_argument("--learning-rate", type=float, default=2.5e-4,
                        help="the learning rate of the policy optimizer")
    parser.add_argument("--anneal-lr", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
                        help="Toggle learning rate annealing for policy and value networks")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="the discount factor gamma")
    parser.add_argument("--gamma-m", type=float, default=0.95,
                        help="the discount factor gamma_m")
    parser.add_argument("--gamma-w", type=float, default=0.9,
                        help="the discount factor gamma_w")
    parser.add_argument("--gae-lambda", type=float, default=0.99,
                        help="the lambda for the general advantage estimation")
    parser.add_argument("--norm-adv", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
                        help="norm_adv Toggles advantages normalization")
    parser.add_argument("--clip-coef", type=float, default=0.1,
                        help="the surrogate clipping coefficient")
    parser.add_argument("--clip-vloss", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
                        help="Toggles whether or not to use a clipped loss for the value function, as per the paper.")
    parser.add_argument("--ent-coef", type=float, default=0.01,
                        help="ent_coef, coefficient of the entropy")
    parser.add_argument("--vf-coef", type=float, default=0.5,
                        help="vf_coef, coefficient of the value function")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                        help="max_grad_norm, the maximum norm for the gradient clipping")
    parser.add_argument("--target-kl", type=float, default=None,
                        help="the target KL divergence threshold")
    args = parser.parse_args()

    args.price = [50, 50, 80, 80, 35, 35, 50, 50, 100, 100, 60, 60]
    args.connectivity = np.matrix([[1, 1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0, 0],
                                   [1, 0, 0, 0, 1, 0, 0], [1, 0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0, 1]])
    args.actions_to_choose = [[0, 1, 2, 3, 4, 5, 6], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6]]
    args.num_actions_to_choose = [7, 2, 2, 2, 2, 2, 2]
    args.line_name = [[-1, 0, 2, 4, 6, 8, 10], [1, -1, -1, -1, -1, -1, -1], [3, -1, -1, -1, -1, -1, -1],
                      [5, -1, -1, -1, -1, -1, -1], [7, -1, -1, -1, -1, -1, -1], [9, -1, -1, -1, -1, -1, -1],
                      [11, -1, -1, -1, -1, -1, -1]]
    args.city_line_name = [[0, 2, 4, 6, 8, 10], [1], [3], [5], [7], [9], [11]]
    args.ocity = [0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6]
    args.dcity = [1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0]
    args.stationLoc = [[87703, 18774],
                       [87695, 19223],
                       [87787, 19434],
                       [87454, 18687],
                       [88053, 19123],
                       [88086, 19467],
                       [87283, 18455]]  # 各城市站点位置
    args.decision_width = [10, 3, 2, 2, 1, 1, 2]  # 表示每个城市同时决策的车辆数
    args.decision_drivers = sum(args.decision_width)
    # supply_forward_steps: available drivers in future stps
    args.supply_forward_steps = 60 // args.step_time
    # demand_forward_steps: available orders in future stps
    args.demand_forward_steps = 100 // args.step_time
    args.city_scope = [150, 145, 55, 95, 125, 90, 45]
    args.Dis = [[0, 450, 665, 265, 495, 790, 527],
                [450, 0, 1115, 712, 943, 1240, 976],
                [665, 1115, 0, 929, 1160, 1457, 1193],
                [265, 712, 929, 0, 758, 1055, 791],
                [495, 943, 1160, 758, 0, 1286, 1021],
                [790, 1240, 1457, 1055, 1286, 0, 1319],
                [527, 976, 1193, 791, 1021, 1319, 0]]

    # fmt: on
    return args
