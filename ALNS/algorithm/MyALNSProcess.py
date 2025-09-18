# -*- coding: utf-8 -*-
from calendar import c
from ALNS.instance.Instance import ImportData as Imp
from ALNS.algorithm.InitialSolution import InitialSolution as Init
from ALNS.destroyOperator.WorstDestroy import WorstDestroy
from ALNS.destroyOperator.RandomDestroy import RandomDestroy
from ALNS.repairOperator.GreedyRepair import GreedyRepair as GreedyRepair
from ALNS.repairOperator.DistanceGreedyRepair import DistanceGreedyRepair as DistanceGreedyRepair
from ALNS.repairOperator.RegretRepair import RegretRepair as RegretRepair
from ALNS.destroyOperator.ShawDestroy import ShawDestroy
from ALNS.plot.CurvePlot import plot_cost
import ALNS.algorithm.MyALNS as My
import ALNS.ControlParameter as Par

import numpy as np
import random
import time
import copy
import math


class Process():
    temStart = 100  # 起始温度
    destroyList = [RandomDestroy, ShawDestroy, WorstDestroy]  # destroy算子列表
    repairList = [GreedyRepair, DistanceGreedyRepair, RegretRepair]

    def __init__(self, ins, initialSol, toInsert):
        self.alns = Par.Parameter()
        self.temTermin = self.temStart * self.alns.t
        self.timeOperator = copy.deepcopy(self.creatDict())  # 记录每个算子选中次数
        self.scoreOperator = copy.deepcopy(self.creatDict())  # 记录每个算子的得分
        self.ins = ins
        self.destroyNr = int(self.alns.drate * ins.requestNum)  # destroy的点的数量
        self.time = 0
        # self.bestVal = []
        # self.currentVal = []
        self.initialSol = initialSol
        self.toInsert = toInsert

        self.destroyList = [RandomDestroy, ShawDestroy, WorstDestroy]  # destroy算子列表
        self.repairList = [GreedyRepair, DistanceGreedyRepair, RegretRepair]

        self.weightDestroy = np.array([1, 1, 1], dtype=float)  # 每个destroy算子的权重
        self.weightRepair = np.array([1, 1, 1], dtype=float)  # 每个repair算子的权重

    def rev(self, Sol):
        revenue = 0
        for r in Sol.routes:
            for nodeIndex in range(len(r.route)):
                if nodeIndex == 0:
                    continue

                lastNode = r.route[nodeIndex - 1]
                n = r.route[nodeIndex]
                if n.nodeType == 1:
                    revenue += n.customerNum * self.ins.price
                revenue -= self.ins.perCost * My.RealDis(n, lastNode)
        return revenue

    def iteration(self):
        globalSol = copy.deepcopy(self.initialSol)
        currentSol = copy.deepcopy(self.initialSol)
        globalToInsert = copy.deepcopy(self.toInsert)
        currentToInsert = copy.deepcopy(self.toInsert)
        bestVal = []
        # currentVal = []

        bestVals = [globalSol.totalRevenue]
        bestVal.append(globalSol.totalRevenue)
        # currentVal.append(currentSol.totalRevenue)
        noImprove = 0

        start = time.time()
        T = self.temStart  # 温度
        ite = 0
        time_1 = 0
        time_2 = 0
        time_3 = 0
        counter = 0
        while T >= self.temTermin:
            # for i in range(3):
            # print('iter:', ite)
            # print('bestVal',bestVal)
            # print('currentVal',currentVal)
            # print('temp',T)

            p_destroy = self.weightDestroy / sum(self.weightDestroy)
            # print(p_destroy)
            p_repair = self.weightRepair / sum(self.weightRepair)
            # print(p_repair)

            # 内层循环，循环完成后更新一次算子权重
            for i in range(self.alns.fre):
                # print("current",currentSol.totalRevenue)
                # start_1 = time.time()
                # print(p_destroy)
                destroy = np.random.choice(self.destroyList, p=p_destroy)
                # print(destroy)
                # print(currentToInsert)
                # destory 
                removeCus, removedSol = destroy.destroy(currentSol, self.destroyNr, currentToInsert, self.ins)

                # print(p_repair)
                repair = np.random.choice(self.repairList, p=p_repair)
                # print(repair)
                # print(currentToInsert)
                # repair
                [tempSol, tempToInsert] = repair.repair(removedSol, removeCus, currentToInsert, self.ins)
                end_1 = time.time()

                # print(end_1-start_1)
                # time_1 += end_1 -start_1
                # 更新选中次数
                self.timeOperator = self.upDict(self.timeOperator, destroy, repair, 1)

                # start_2 = time.time()
                tempVal = tempSol.totalRevenue

                if counter % 5 == 0:
                    tempSol.totalRevenue = self.rev(tempSol)
                counter += 1
                if tempVal > globalSol.totalRevenue:
                    # print("##########################1")
                    globalSol = copy.deepcopy(tempSol)
                    globalToInsert = copy.deepcopy(tempToInsert)

                    currentSol = copy.deepcopy(tempSol)
                    currentToInsert = copy.deepcopy(tempToInsert)
                    bestVal.append(tempVal)
                    # print('优化一次')
                    self.scoreOperator = self.upDict(self.scoreOperator, destroy, repair, self.alns.theta1)
                    noImprove = 0

                elif tempVal > currentSol.totalRevenue:
                    # print("##########################2")
                    currentSol = copy.deepcopy(tempSol)
                    currentToInsert = copy.deepcopy(tempToInsert)
                    # currentVal.append(tempVal)
                    self.scoreOperator = self.upDict(self.scoreOperator, destroy, repair, self.alns.theta2)

                # 若tempVal>=currentSol.totalCost时选取新解的概率：
                elif math.exp((tempVal - currentSol.totalRevenue) / T) > random.random():
                    # print("##########################3")
                    currentSol = copy.deepcopy(tempSol)
                    currentToInsert = copy.deepcopy(tempToInsert)
                    # currentVal.append(tempVal)
                    self.scoreOperator = self.upDict(self.scoreOperator, destroy, repair, self.alns.theta3)
                    noImprove += 1

                else:
                    # print("##########################4")
                    self.scoreOperator = self.upDict(self.scoreOperator, destroy, repair, self.alns.theta4)
                    noImprove += 1

                # end_2 = time.time()
                # time_2 += end_2 - start_2
                # print('判断时间：', end_2-start_2)

                if noImprove >= 5:
                    p_destroy, p_repair = self.initialWeight()
                    currentSol = copy.deepcopy(globalSol)
                    currentToInsert = copy.deepcopy(globalToInsert)
                    noImprove = 0

            # 每完成一次内层循环，更新一次算子权重
            # start_3 = time.time()
            for operator in self.timeOperator:

                if self.timeOperator[operator] == 0:
                    self.upWeight1(operator)
                else:
                    self.upWeight2(operator)
            # end_3 = time.time()
            # time_3 += end_3 - start_3

            T = T * self.alns.c
            ite += 1
            bestVals.append(bestVal[-1])

        '''end = time.time()
        self.time = end - start
        print('算子操作:', time_1)
        print('判断操作:', time_2)
        print('更新权重:', time_3)

        #绘制cost曲线图
        plot_cost(ite+1, bestVals)
        
        #输出运行时间
        print('总运行时间为%.2f\n' % self.time)
        #print('最优值：', globalSol.totalCost)
        print('bestVals:', bestVals)
        #print('currentVal:', currentVal)
        #print('最优解：', globalSol)
        #s输出各算子使用次数
        for key, value in self.timeOperator.items():
            print('{}:{}'.format(key.__name__,value))'''

        return globalSol

    # 创建包含所有算子的字典
    def creatDict(self):
        key = [RandomDestroy, ShawDestroy, WorstDestroy, GreedyRepair, DistanceGreedyRepair, RegretRepair]
        value = np.zeros(6, int)
        dictionary = dict(zip(key, value))
        return dictionary

    # 更新字典(更新算子使用次数和分数)
    def upDict(self, dictionary, destroy, repair, val):
        dictionary[destroy] += val
        dictionary[repair] += val
        return dictionary

    # 初始化算子权重
    def initialWeight(self):
        self.weightDestroy = np.array([1, 1, 1], dtype=float)
        self.weightRepair = np.array([1, 1, 1], dtype=float)
        p_destroy = self.weightDestroy / sum(self.weightDestroy)
        p_repair = self.weightRepair / sum(self.weightRepair)
        return p_destroy, p_repair

    # 更新权重
    # 算子使用次数为0
    def upWeight1(self, operator):
        if operator in self.destroyList:
            index1 = self.destroyList.index(operator)
            self.weightDestroy[index1] = self.weightDestroy[index1] * (1 - self.alns.r)
        else:
            index2 = self.repairList.index(operator)
            self.weightRepair[index2] = self.weightRepair[index2] * (1 - self.alns.r)

    # 算子使用次数不为0
    def upWeight2(self, operator):
        if operator in self.destroyList:
            index1 = self.destroyList.index(operator)
            self.weightDestroy[index1] = self.weightDestroy[index1] * (1 - self.alns.r)
            + self.alns.r * self.scoreOperator[operator] / self.timeOperator[operator]

        else:
            index2 = self.repairList.index(operator)
            self.weightRepair[index2] = self.weightRepair[index2] * (1 - self.alns.r)
            + self.alns.r * self.scoreOperator[operator] / self.timeOperator[operator]
