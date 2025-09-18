# -*- coding: utf-8 -*-
from calendar import c
from copy import copy
from copy import deepcopy
from dis import dis
import random
import this
import numpy as np
import ALNS.instance.Instance as Ins
import ALNS.algorithm.InitialSolution as Init
import ALNS.instance.Solution as Sol
import ALNS.algorithm.MyALNSProcess as Process
import ALNS.algorithm.MyALNS as MyALNS
from ALNS.plot.RoutePlot import route_plot
import torch
import torch.nn.functional as F
from gurobipy import *
from interval import Interval


class Driver():
    '''
    每辆车在不同时间、不同城市上线
    '''

    def __init__(self, name, waketime, city):
        # 车辆自身属性
        self.name = name
        self.wakeTime = waketime
        self.wakeCity = city

        # 车辆工作状态
        self.wake = 0  # 车辆是否已经开始工作, 0--未开始工作,1--正在工作,-1已经结束工作
        self.state = 0  # driver状态,代表在途(1)还是在车场(0)
        self.city = city
        self.line = -1
        self.lastLoc = [-1, -1]
        self.currentLoc = [-1, -1]  # driver位置,每次做决策时,直接得出1step后的车辆位置并更新
        self.currentTasks = []  # driver已经承接将要执行的任务列表,按任务顺序排列,包括pick与delivery的task id

        self.pickedNum = 0  # 当前旅程中,已决定pick的乘客数量
        self.pickedOrderNum = 0  # 当前旅程中,已决定pick的订单数量
        self.expect_arrive_time = 0  # 当前旅程中,预计到达当前路线车场的时间

        self.arrive_timer = self.wakeTime  # 到达当前车场时间,即开始候车时间

        # 一些用于更新reward function的指标
        self.depature_step = -1  # 车辆当前（到车场之前）旅程的发车时间
        self.depature_line = -1  # 车辆当前（到车场之前）的旅程的发车线路
        self.current_earned = 0  # 车辆当前所处的旅程的收益
        self.total_earned = 0  # 车辆一天中所有旅程的总收益,每当车辆到车场时更新

        # 一些用于评价结果的指标
        self.finishedLine = 0
        self.finishedTask = 0

    def __str__(self):
        result = 'name %d ' % self.name + 'wake %d ' % self.wake + 'state %d ' % self.state + 'city %d ' % self.city + 'depature %d ' % self.depature_step + 'current picked %d' % self.pickedNum + \
                 'finished line %d' % self.finishedLine + 'finished line %d' % self.finishedTask + 'total earned %.2f' % self.total_earned
        return result

    def driver_log(self):
        return np.array([self.name, self.wake, self.state, self.city, self.line, self.depature_step, self.pickedNum], dtype=int)


class Simulator():
    def __init__(self, args):
        self.args = args
        self.day = args.day
        self.step_time = args.step_time  # 时间间隔

        self.cityNum = args.city_num
        self.lineNum = args.line_num
        self.begin_time = args.begin_time
        self.vehicleCapacity = args.vehicle_cap
        self.perCost = args.per_cost
        self.price = args.price
        self.maxWorkLen = args.max_work_len
        self.limitingWorkLen = args.limiting_work_len
        self.timeToConsider1 = args.time_to_consider_1
        self.timeToConsider2 = args.time_to_consider_2

        self.allLines = range(args.line_num)
        self.connectivity = args.connectivity
        self.lineName = args.line_name

        self.ocity = args.ocity
        self.dcity = args.dcity
        self.stationLoc = args.stationLoc
        self.decision_width = args.decision_width

        self.neighbors = []
        for i in range(self.cityNum):
            self.neighbors.append([])
            for j in range(self.cityNum):
                if self.connectivity[i, j] == 1:
                    self.neighbors[i].append(j)

        self.Dis = args.Dis

    def reset(self, name):
        self.timer = self.begin_time
        self.step = -1

        # 车队初始化
        driverfile = open('intercity pooled-ride services/new_code/real/bangbangxing_data/train_data/driver_data_1.txt', 'r+')
        driverList = driverfile.readlines()
        self.totalDriverNum = len(driverList)
        self.drivers = []
        for i in range(self.totalDriverNum):
            driverListLine = [int(j) for j in driverList[i].split()]
            self.drivers.append(Driver(driverListLine[0], driverListLine[1], driverListLine[2]))
            self.drivers[-1].currentLoc = self.stationLoc[driverListLine[2]]
            self.drivers[-1].lastLoc = self.stationLoc[driverListLine[2]]

        # 订单初始化
        day = self.day
        ofile = open('intercity pooled-ride services/new_code/real/bangbangxing_data/train_data/day' + str(day) + '/oday{0}.txt'.format(name % 500),
                     'r+')
        dfile = open('intercity pooled-ride services/new_code/real/bangbangxing_data/train_data/day' + str(day) + '/dday{0}.txt'.format(name % 500),
                     'r+')
        orderList = ofile.readlines() + dfile.readlines()
        self.totalOrderNum = int(len(orderList) / 2)
        self.orderListLine = [[] for i in self.allLines]  # 按line分组的order
        self.LineOrderNum = np.zeros(self.lineNum, dtype=int)  # 每条路线的订单总数

        for j in range(self.totalOrderNum):
            this_order1 = [int(i) for i in orderList[j].split()]
            self.orderListLine[this_order1[-1]].append(this_order1)
            this_order2 = [int(i) for i in orderList[j + self.totalOrderNum].split()]
            self.orderListLine[this_order2[-1]].append(this_order2)
            self.LineOrderNum[this_order1[-1]] += 1

        self.orderServed = [np.zeros(self.LineOrderNum[i], dtype=int) for i in self.allLines]  # 每条线路的订单是否已经被服务
        self.Sol = [None for i in self.allLines]
        self.currentOrders = []  # 当前step要考虑的各线路未服务订单索引列表
        self.workingDrivers = []  # 当前step要考虑的各线路vehicle列表
        self.waitingDrivers = []
        self.waitingDriversCity = []
        self.drivers_log = np.ones((self.args.num_steps, self.totalDriverNum, 7), dtype=int)
        self.orders_log = np.zeros((self.args.num_steps, self.lineNum, 3), dtype=int)
        self.arrive_log = []

    # 更新时间与计算数据
    def update_time(self):
        self.timer += self.step_time
        self.step += 1

    # 根据时间,确定订单集合,返回当前需要考虑的订单索引
    def obtainOrderSet(self):
        self.currentOrders = []  # 当前step要考虑的各线路未服务订单
        for i in self.allLines:
            self.currentOrders.append([])
            for j in range(self.LineOrderNum[i]):
                if self.orderServed[i][j] == 0:
                    if self.orderListLine[i][2 * j][5] < self.timer:
                        # 该订单未服务到,永久流失
                        self.orderServed[i][j] = -1
                        continue
                    if self.orderListLine[i][2 * j][4] <= self.timer + self.timeToConsider1:
                        # 订单时间窗前沿在当前时间的X1分钟以内
                        self.currentOrders[-1].append(j)
                        self.orders_log[self.step, i, 0] += 1

        print("当前时间：", self.timer, "minutes! ---------------------------")
        print("当前订单：", self.currentOrders)

    # 根据时间,更新车辆状态,获取行驶中车辆列表
    def obtainDriverSet(self):
        # 当前step已在工作的各线路driver列表
        self.workingDrivers = [[] for i in self.allLines]
        # 当前step各城市在等待工作车辆列表
        self.waitingDriversCity = [[] for i in range(self.cityNum)]

        self.waitingDrivers = []  # 当前决策时待发车的driver列表
        for i in self.drivers:
            # 唤醒新到岗车辆
            if i.wake == 0:
                if i.wakeTime <= self.timer:
                    i.wake = 1
                    self.waitingDrivers.append(i)
                    self.waitingDriversCity[i.city].append(i)
                    continue
                else:
                    continue

            # 如果某辆车上轮到目的地,则考虑是否终止工作
            if i.wake == -1:
                print(i.name, "sleep in city", i.city, "while correct city is ", i.wakeCity)
                continue

            if i.state == 0:
                if self.timer >= i.wakeTime + self.maxWorkLen:
                    i.wake = -1
                    print(i.name, "sleep in city", i.city, "while correct city is ", i.wakeCity)
                elif self.timer >= i.wakeTime + self.limitingWorkLen and i.city == i.wakeCity:
                    i.wake = -1
                    print(i.name, "sleep in city", i.city, "while correct city is ", i.wakeCity)
                else:
                    i.line = -1
                    self.waitingDrivers.append(i)
                    self.waitingDriversCity[i.city].append(i)
            if i.state != 0:
                self.workingDrivers[i.line].append(i)

        for i in self.workingDrivers:
            for j in i:
                print(j.name, "working on line", j.line, "in city", j.city)
        for i in self.waitingDrivers:
            print(i.name, "waitng in city", i.city, "with state", i.state)

        for i in range(self.totalDriverNum):
            self.drivers_log[self.step, i, :] = self.drivers[i].driver_log()

    # 获取城市车辆供给信息
    # 当前城市内空座数
    # 未来args.supply_forward_steps-1阶段内城市等待空座数
    def obtainCitySupplyState(self):
        citySupplyState1 = np.zeros((1, self.lineNum))
        citySupplyState2 = np.zeros((self.args.supply_forward_steps, self.cityNum))
        # 当前城市内工作车辆的空座数
        for j in self.allLines:
            for i in self.workingDrivers[j]:
                if MyALNS.Dis(i.currentLoc, self.stationLoc[i.city]) < self.args.city_scope[i.city]:
                    citySupplyState1[0, j] += self.vehicleCapacity - i.pickedNum

        # 当前城市内等待车辆的空座数
        for j in range(self.cityNum):
            citySupplyState2[:, j] += self.vehicleCapacity * len(self.waitingDriversCity[j])

        # 未来各城市将要启用车辆的空座数
        for i in self.drivers:
            for k in range(1, self.args.supply_forward_steps):
                if i.wake == 0 and i.wakeTime <= self.timer + k * self.step_time:
                    citySupplyState2[k, i.city] += self.vehicleCapacity

        # 未来各城市将要到达车辆的空座数
        for j in self.allLines:
            for i in self.workingDrivers[j]:
                for k in range(1, self.args.supply_forward_steps):
                    if i.expect_arrive_time <= (k + 1) * self.step_time:
                        # 该车辆到达后还可继续使用
                        if i.wakeTime + self.maxWorkLen > self.timer + k * self.step_time:
                            citySupplyState2[k, self.dcity[j]] += self.vehicleCapacity
        print("citySupplyState1", citySupplyState1)
        print("citySupplyState2", citySupplyState2)
        citySupplyState = np.column_stack((citySupplyState1, citySupplyState2.reshape(1, self.args.supply_forward_steps * self.cityNum)))
        return citySupplyState

    # 获取当前城市订单需求信息
    # 每条线路订单中未来1阶段内失效订单数,及args.demand_forward_steps内全部未分配订单数
    def obtainCityDemandState(self):
        cityDemandState = np.zeros((self.args.demand_forward_steps, self.lineNum))
        # 该订单在未来一个区间内如果未服务到,则受到订单损失惩罚 
        for i in self.allLines:
            for j in range(self.LineOrderNum[i]):
                if self.orderServed[i][j] == 0:
                    if self.orderListLine[i][2 * j][5] < self.timer + self.step_time:
                        cityDemandState[0, i] += 1

        for i in self.allLines:
            for j in range(self.LineOrderNum[i]):
                if self.orderServed[i][j] == 0:
                    for k in range(1, self.args.demand_forward_steps):
                        if self.orderListLine[i][2 * j][4] <= self.timer + self.step_time * k:
                            cityDemandState[k, i] += 1
        print("cityDemandState", cityDemandState)
        return cityDemandState

    # 输出mask矩阵表示车辆动作是否合法，
    def get_decision_mask(self, device):
        decision_mask = []
        for k in range(self.cityNum):
            for i in range(self.args.decision_width[k]):
                decision_mask.append(torch.ones(1 + self.args.num_actions_to_choose[k]))  # 加一位,最后一位用来表示无可用车

        count_1 = 0
        count_2 = 0
        for k in range(self.cityNum):
            for i in range(count_1, count_1 + self.decision_width[k]):
                if len(self.waitingDriversCity[k]) < count_2 - count_1 + 1:
                    # 如果该位置没有足够的车则选择补位
                    decision_mask[count_2][self.args.num_actions_to_choose[k]] = 0
                    count_2 += 1
                    continue
                for j in range(self.args.num_actions_to_choose[k]):
                    decision_mask[count_2][j] = 0
                # decision_mask[count_2, k] = 0

                count_2 += 1
            count_1 += self.decision_width[k]

        print("decision_mask:")
        for i in decision_mask: print(i)
        return [i.bool().to(device) for i in decision_mask]

    # 整合states
    def get_state(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cityDemandState = torch.tensor(self.obtainCityDemandState(), dtype=torch.float).to(device)
        citySupplyState = torch.tensor(self.obtainCitySupplyState(), dtype=torch.float).to(device)
        decision_mask = self.get_decision_mask(device)
        time = self.step * torch.ones((1, 1), dtype=torch.float).to(device)
        return cityDemandState, citySupplyState, decision_mask, time
        # return cityDemandState.unsqueeze(0), citySupplyState.unsqueeze(0),  decision_mask.unsqueeze(0), time.unsqueeze(0).to(device)

    # 使用ALNS求解DARP,返回解
    def DARP_solve(self, line, virtual=False, workingDrivers=None):
        orderList = []
        for i in self.currentOrders[line]:
            orderList.append(self.orderListLine[line][2 * i])
        for i in self.currentOrders[line]:
            orderList.append(self.orderListLine[line][2 * i + 1])

        if not virtual:
            instance = Ins.ImportData(line, orderList, self.workingDrivers[line], self.timer,
                                      self.perCost, self.price[line], self.stationLoc[self.ocity[line]],
                                      self.stationLoc[self.dcity[line]],
                                      self.args.city_scope[self.ocity[line]],
                                      self.args.city_scope[self.dcity[line]])
        else:
            instance = Ins.ImportData(line, orderList, workingDrivers, self.timer,
                                      self.perCost, self.price[line], self.stationLoc[self.ocity[line]],
                                      self.stationLoc[self.dcity[line]],
                                      self.args.city_scope[self.ocity[line]],
                                      self.args.city_scope[self.dcity[line]])

        initProcess = Init.InitialSolution(instance)
        initProcess.getInitialSolution()

        initialSol = initProcess.initialSolution
        self.Sol[line] = deepcopy(initialSol)

        if len(orderList) == 0:
            globalSol = initialSol
        else:
            operation = Process.Process(instance, initialSol, initProcess.toInsert)
            globalSol = operation.iteration()
        # route_plot(globalSol)
        self.Sol[line] = deepcopy(globalSol)

    # 给定路径r,计算下一step车辆所处的位置,以及已经经过的乘客结点
    def futureLoc(self, r, line):
        arrived = 0
        traveldistance = 0
        if r.nodeNum == 2:  # 空驶车辆在始发城市内速度较慢
            _dis = MyALNS.Dis(r.route[0].coordinate, self.stationLoc[self.ocity[line]])
            _scope = self.args.city_scope[self.ocity[line]]
            if _dis < _scope:
                actualTravel = self.step_time
                lastNode = r.route[1]
                thisNode = r.route[0]
                travelTime = r.schedule[1]
                return [arrived, [lastNode.coordinate[0] + actualTravel / travelTime * (thisNode.coordinate[0] - lastNode.coordinate[0]) * 0.4,
                                  lastNode.coordinate[1] + actualTravel / travelTime * (thisNode.coordinate[1] - lastNode.coordinate[1]) * 0.4],
                        False, MyALNS.RealDis(r.route[0], r.route[1]) * actualTravel / travelTime * 0.4]

        for i in range(1, r.nodeNum):
            if r.schedule[i] < self.step_time:
                traveldistance += MyALNS.RealDis(r.route[i - 1], r.route[i])
                arrived += 1

            else:
                # 下一step车在这两点之间
                actualTravel = self.step_time - r.schedule[i - 1]
                lastNode = r.route[i - 1]
                thisNode = r.route[i]
                travelTime = MyALNS.TravelTime(r.route[i - 1], r.route[i])

                if self.step_time <= r.schedule[i - 1] + travelTime:
                    traveldistance += MyALNS.RealDis(r.route[i - 1], r.route[i]) * actualTravel / travelTime
                    # 下一step车在途中
                    return [arrived,
                            [lastNode.coordinate[0] + actualTravel / travelTime * (thisNode.coordinate[0] - lastNode.coordinate[0]),
                             lastNode.coordinate[1] + actualTravel / travelTime * (thisNode.coordinate[1] - lastNode.coordinate[1])],
                            False,
                            traveldistance]
                else:
                    # 下一step该车在此处等待
                    traveldistance += MyALNS.RealDis(r.route[i - 1], r.route[i])
                    return [arrived, thisNode.coordinate, False, traveldistance]
        # 下一step该车已经到终点
        return [arrived, r.route[-1].coordinate, True, traveldistance]

    def take_action(self, action):
        dispatch_decision = [[0 for j in range(self.cityNum)] for i in range(self.cityNum)]
        # action transfer to dispatch decision:
        count = 0
        for k in range(self.cityNum):
            for i in range(count, count + self.decision_width[k]):
                if action[i] == self.args.num_actions_to_choose[k]:
                    continue
                else:
                    dispatch_decision[k][self.args.actions_to_choose[k][action[i]]] += 1
            count += self.decision_width[k]
            if len(self.waitingDriversCity[k]) > self.decision_width[k]:
                dispatch_decision[k][k] += len(self.waitingDriversCity[k]) - self.decision_width[k]  # 没有进入上层分配模型的车数默认留在原地

        depature_line = [[] for i in self.allLines]  # 基于决策新加入的工作车辆
        for k in range(self.cityNum):
            if len(self.waitingDriversCity[k]) == 0:
                print("city ", k, "result no vehicle")
                continue
            current_city, A, V, R, N_a, Des, Rew = self.data_input(k, dispatch_decision[k])
            result = self.solve_model(current_city, A, V, R, N_a, Des, Rew)
            print("city ", k, "result", result)
            for i in range(len(self.waitingDriversCity[k])):
                if result[i] == k:
                    continue
                else:
                    depature_line[self.lineName[k][result[i]]].append(self.waitingDriversCity[k][i])

        lost_cus = [0 for i in range(self.cityNum)]
        arrived_driver = []

        for i in self.allLines:
            lost_cus_line, arrived_driver_line = self.take_action_line(depature_line[i], i)
            lost_cus[self.ocity[i]] += lost_cus_line
            self.orders_log[self.step, i, 2] = lost_cus_line / self.price[i]
            arrived_driver.extend(arrived_driver_line)
            print("路线", i, "损失订单惩罚", lost_cus_line)

        wrongSleep = 0
        # 如工作已满时间,则下班, 需要考虑下班地点是否正确
        for driver in self.drivers:
            # print(driver.name, driver.state, driver.wake)
            if driver.state == 0 and driver.wake == 1:
                if self.timer + self.step_time >= driver.wakeTime + self.maxWorkLen:
                    driver.wake = -1
                    print(driver.name, "下班,应在城市", driver.wakeCity, "实在城市", driver.city)
                    if driver.city != driver.wakeCity:
                        wrongSleep += 1

        return lost_cus, arrived_driver, wrongSleep

    # 执行上层结果,更新下一step车辆位置,返回当前步骤动作产生的新增收益
    def take_action_line(self, depature_line, line):
        print("当前路线", line)
        # 当前step内 完全损失掉的订单
        lost_cus_num = 0
        # 到达目的地的driver
        arrived_driver = []

        self.workingDrivers[line].extend(depature_line)
        # print("working driver number",len(self.workingDrivers[line]))
        # 如果没有可用车辆,则不发车,需计算损失乘客数
        if len(self.workingDrivers[line]) == 0:
            for j in range(self.LineOrderNum[line]):
                if self.orderServed[line][j] == 0:
                    if self.orderListLine[line][2 * j][5] < self.timer + self.step_time:
                        self.orderServed[line][j] = -1  # 该订单未服务到,永久流失
                        lost_cus_num += self.orderListLine[line][2 * j][6]
            return lost_cus_num * self.price[line], arrived_driver

        # 计算当前步骤动作带来的新增收益
        self.DARP_solve(line)
        if self.Sol[line] == None:
            for j in range(self.LineOrderNum[line]):
                if self.orderServed[line][j] == 0:
                    if self.orderListLine[line][2 * j][5] < self.timer + self.step_time:
                        self.orderServed[line][j] = -1  # 该订单未服务到,永久流失
                        lost_cus_num += self.orderListLine[line][2 * j][6]
            return lost_cus_num * self.price[line], arrived_driver

        for r in self.Sol[line].routes:
            print(r)

            driver = self.drivers[r.route[0].id - 100000]
            driver.expect_arrive_time = r.schedule[-1]
            # print("driver.expect_arrive_time",driver.expect_arrive_time)
            new_picked_num = 0
            for nodeIndex in range(1, len(r.route) - 1):
                node = r.route[nodeIndex]
                if node.nodeType == 1:
                    new_picked_num += 1
                    driver.pickedNum += node.customerNum
                    driver.pickedOrderNum += 1
                    driver.current_earned += node.customerNum * self.price[line]
                    driver.total_earned += node.customerNum * self.price[line]
            self.orders_log[self.step, line, 1] += new_picked_num

            [arrived, newLoc, arrived_des, travelled_dis] = self.futureLoc(r, line)
            print("new location ", newLoc)
            driver.current_earned -= travelled_dis * self.perCost
            driver.total_earned -= travelled_dis * self.perCost
            driver.currentLoc = newLoc
            print("车辆", driver.name, "当前行程已载乘客数量", driver.pickedNum, "新承载订单数量", new_picked_num, "新行驶距离成本", travelled_dis * self.perCost)

            if arrived_des == True:
                self.arrive_log.append([int(driver.depature_step), driver.depature_line, driver.pickedNum, driver.current_earned])
                driver.state = 0
                driver.arrive_timer = self.timer + self.step_time
                driver.city = self.dcity[line]
                driver.lastLoc = driver.currentLoc
                driver.currentTasks = []
                driver.pickedNum = 0
                driver.pickedOrderNum = 0
                driver.finishedLine += 1
                print("车辆到达", driver.name, "发车时间", int(driver.depature_step), "车辆路线", driver.depature_line, "车辆收益", driver.current_earned)
                arrived_driver.append([int(driver.depature_step), driver.depature_line, driver.current_earned])
                driver.depature_step = -1
                driver.depature_line = -1
                driver.current_earned = 0
                continue

            if driver.state == 0:
                # 该车刚刚从车场出发
                driver.depature_step = self.step
                driver.depature_line = line
                print("车辆发出", driver.name, "车辆路线", driver.depature_line,
                      "当前城市", self.ocity[driver.depature_line], "目标城市", self.dcity[driver.depature_line])
            driver.state = 1
            driver.line = line
            assignedTaskCounter = 1000000
            driver.currentTasks = []
            for nodeIndex in range(arrived + 1, len(r.route) - 1):
                node = r.route[nodeIndex]
                if node.nodeType <= 0:
                    nodetype = 0
                else:
                    nodetype = 2
                driver.currentTasks.append([assignedTaskCounter,
                                            node.coordinate[0],
                                            node.coordinate[1],
                                            nodetype,
                                            node.timeWindow[0] + self.timer,
                                            node.timeWindow[1] + self.timer,
                                            node.customerNum])
                assignedTaskCounter += 1

                # 更新下一step后的订单信息
            for nodeIndex in range(1, len(r.route) - 1):
                node = r.route[nodeIndex]
                # print(node)
                if node.nodeType == 1:
                    orderIndex = self.currentOrders[line][node.id]
                    # print(orderIndex)
                    self.orderServed[line][orderIndex] = 1
                    driver.finishedTask += 1

        for j in range(self.LineOrderNum[line]):
            if self.orderServed[line][j] == 0:
                if self.orderListLine[line][2 * j][5] < self.timer + self.step_time:
                    self.orderServed[line][j] = -1  # 该订单未服务到,永久流失
                    lost_cus_num += self.orderListLine[line][2 * j][6]

        # 无论是否发车,都返回因此在未来step内完全损失掉的订单
        # 如果有车到了,则返回这辆车的全程收益,以及该车何时何处发车,以修改对应reward
        return lost_cus_num * self.price[line], arrived_driver

    # 整合派车MILP的输入参数
    def data_input(self, current_city, dispatch_decision):
        A = self.neighbors[current_city]
        V = list(range(len(self.waitingDriversCity[current_city])))
        R = []
        Des = [v.wakeCity for v in self.waitingDriversCity[current_city]]
        Rew = [0 for v in V]
        revenues = [v.total_earned / (1e-8 + self.timer - v.wakeTime) for v in self.waitingDriversCity[current_city]]
        avgRevenures = np.mean(revenues)

        for v in V:
            if self.timer - self.waitingDriversCity[current_city][v].wakeTime >= self.limitingWorkLen:
                R.append(v)
            if revenues[v] < avgRevenures:
                Rew[v] = -1

        return current_city, A, V, R, dispatch_decision, Des, Rew

    # 基于MFuN派车数量决策求解MILP确定具体派车
    def solve_model(self, c, A, V, R, N_a, Des, Rew):
        Aexceptc = list(set(A) - set([c]))
        Dis = self.Dis
        # 创建模型
        m = Model("choose_vehicle")
        m.setParam('OutputFlag', 0)
        # 创建变量.第v辆车是否前往第a个城市
        x = m.addVars(V, A, vtype=GRB.BINARY)
        z = m.addVars(A, vtype=GRB.CONTINUOUS)

        # 更新变量环境
        m.update()

        # 创建目标函数
        obj_penalty = self.args.beta1 * quicksum(z[a] for a in Aexceptc) + \
                      self.args.beta2 * quicksum(x[v, a] * Dis[a][Des[v]] for v in R for a in A) + \
                      self.args.beta3 * quicksum(x[v, a] * Rew[v] for v in V for a in Aexceptc)
        m.setObjective(obj_penalty, GRB.MINIMIZE)

        # 添加约束
        m.addConstrs(quicksum(x[v, a] for a in A) == 1 for v in V)
        m.addConstrs(quicksum(Dis[a][Des[v]] * x[v, a] for a in A) <= Dis[c][Des[v]] for v in R)
        m.addConstrs(quicksum(x[v, a] for v in V) - N_a[a] <= z[a] for a in Aexceptc)
        m.addConstrs(N_a[a] - quicksum(x[v, a] for v in V) <= z[a] for a in Aexceptc)
        m.optimize()

        result = [0 for v in V]
        m.printAttr('x')
        solution = m.getAttr('x', x)
        for k, v in solution.items():
            if v == 1:
                result[k[0]] = k[1]
        return result

        # 基于myopic方法派车

    def take_action_myopic(self):
        dispatch_decision = [[0 for j in range(self.cityNum)] for i in range(self.cityNum)]
        for k in range(self.cityNum):
            for j in range(self.cityNum):
                this_line = self.lineName[k][j]
                if this_line == -1:
                    continue
                dispatch_decision[k][j] = len(self.currentOrders[this_line]) / self.vehicleCapacity

        for k in range(self.cityNum):
            dispatch_decision[k][k] = max(0, len(self.waitingDriversCity[k]) - sum(dispatch_decision[k]))
            dispatch_decision[k] = [i / (sum(dispatch_decision[k]) + 1e-8) for i in dispatch_decision[k]]

        depature_line = [[] for i in self.allLines]
        for k in range(self.cityNum):
            num_v = len(self.waitingDriversCity[k])
            if num_v == 0:
                print("city ", k, "result no vehicle")
                continue
            current_city, A, V, R, N_a, Des, Rew = self.data_input(k, [i * num_v for i in dispatch_decision[k]])
            result = self.solve_model(current_city, A, V, R, N_a, Des, Rew)
            print("city ", k, "result", result)
            for i in range(num_v):
                if result[i] == k:
                    continue
                else:
                    depature_line[self.lineName[k][result[i]]].append(self.waitingDriversCity[k][i])

        lost_cus = 0
        arrived_driver = []
        for i in self.allLines:
            lost_cus_line, arrived_driver_line = self.take_action_line(depature_line[i], i)
            lost_cus += lost_cus_line
            self.orders_log[self.step, i, 2] = lost_cus_line / self.price[i]
            arrived_driver.extend(arrived_driver_line)
            print("路线", i, "损失订单惩罚", lost_cus_line)

        wrongSleep = 0
        # 如工作已满时间,则下班, 需要考虑下班地点是否正确
        for driver in self.drivers:
            # print(driver.name, driver.state, driver.wake)
            if driver.state == 0 and driver.wake == 1:
                if self.timer + self.step_time >= driver.wakeTime + self.maxWorkLen:
                    driver.wake = -1
                    print(driver.name, "下班,应在城市", driver.wakeCity, "实在城市", driver.city)
                    if driver.city != driver.wakeCity:
                        wrongSleep += 1

        return lost_cus, arrived_driver, wrongSleep
