# -*- coding: utf-8 -*-
import ALNS.instance.Route as Rou
import ALNS.instance.Solution as Sol
import ALNS.algorithm.MyALNS as My
import numpy
import copy


class InitialSolution:

    def __init__(self, ins):

        self.vehicleNr = ins.vehicleNr  # 当前可用的全部车辆
        self.requestNum = ins.requestNum  # 需处理的所有待接取订单（不包括已在车上的）
        self.vehicleCapacity = ins.vehicleCapacity

        self.perCost = ins.perCost
        self.price = ins.price
        self.vehicleList = ins.vehicleList
        self.nodeList = ins.nodeList

        self.destination = ins.destination
        # toInsert:表示需求req是否待插入
        self.toInsert = numpy.ones(self.requestNum)
        self.initialSolution = Sol.Solution()
        # self.getInitialSolution()
        # print(self.initialSolution)

    def getInitialSolution(self):
        self.initialSolution.totalRevenue = 0

        # 对每一个车辆都建立一个初始空路径（包含已载乘客）
        for vehicle in self.vehicleList:

            route = Rou.Route()
            if vehicle.vehicleType == 0:  # 如果是空车，则当前路径为从当前位置运行到终点
                # print(vehicle.vehicleId)
                route.revenue = -self.perCost * My.RealDis(vehicle, self.destination)

                route.insertNode(0, vehicle)
                route.insertNode(1, self.destination)
            else:  # 对于非空车辆，路径中间需按录入点的顺序经过下车点
                # print(vehicle.vehicleId)
                i = 0
                route.insertNode(i, vehicle)

                for vn in vehicle.nodeslist:
                    i += 1
                    route.revenue -= self.perCost * My.RealDis(route.route[-1], vn)
                    route.insertNode(i, vn)
                i += 1
                route.revenue -= self.perCost * My.RealDis(route.route[-1], self.destination)
                route.insertNode(i, self.destination)
            self.initialSolution.routes.append(copy.deepcopy(route))
            self.initialSolution.totalRevenue += route.revenue
        # print(self.initialSolution)

        if self.requestNum == 0:
            return []

        # xTable:表示需求req插入各route的收益值 每人次收益为price，减去路由成本
        # 当插入不满足时间或容量条件时，垓项取0
        xTable = -numpy.ones([self.requestNum, self.vehicleNr, 3]) * float("inf")  # 表中三项代表x值及插入位置

        for req in range(self.requestNum):
            for rou in range(self.vehicleNr):
                xTable[req, rou, :] = self.tryInsert(req, rou)

                # print(xTable)
        # 当任何插入均不可行则退出
        if numpy.max(xTable[:, :, 0]) <= 0:
            # print('任何订单都无法执行')
            # print(self.initialSolution)
            return []

        if self.vehicleNr == 1:
            insertReq = numpy.argmax(xTable[:, 0, 0])
            insertRou = 0
        else:
            [insertReq, insertRou] = My.maxdif2(xTable[:, :, 0])

        self.initialSolution.insertToRoute(insertRou, self.nodeList[insertReq], self.nodeList[insertReq + self.requestNum],
                                           xTable[insertReq, insertRou, 0], xTable[insertReq, insertRou, 1], xTable[insertReq, insertRou, 2])
        xTable[insertReq, :, :] = -float("inf")
        self.toInsert[insertReq] = 0
        # print(xTable)

        # 使用regret-2方法确定每个iter最适合插入的request与对应的route   
        for iter in range(self.requestNum - 1):

            # 只需对上一轮有操作的route重新计算各request插入的x值
            for req in range(self.requestNum):
                if self.toInsert[req] == 1:
                    xTable[req, insertRou, :] = self.tryInsert(req, insertRou)

            # 当任何插入均不可行则退出
            if numpy.max(xTable[:, :, 0]) <= 0:
                break

            if self.vehicleNr == 1:
                insertReq = numpy.argmax(xTable[:, :, 0])
                insertRou = 0
            else:
                [insertReq, insertRou] = My.maxdif2(xTable[:, :, 0])

            self.initialSolution.insertToRoute(insertRou, self.nodeList[insertReq], self.nodeList[insertReq + self.requestNum],
                                               xTable[insertReq, insertRou, 0], xTable[insertReq, insertRou, 1], xTable[insertReq, insertRou, 2])
            xTable[insertReq, :, :] = -float("inf")
            self.toInsert[insertReq] = 0
            # print(xTable)

    # 计算将req插入rou
    def tryInsert(self, req, rou):
        currentRequest = [self.nodeList[req], self.nodeList[req + self.requestNum]]
        routenodes = self.initialSolution.routes[rou].route

        revenueTable = -numpy.ones([len(routenodes) - 1, len(routenodes) - 1]) * float("inf")
        for np in range(len(routenodes) - 1):
            for nd in range(np, len(routenodes) - 1):
                if self.capacityCheck(routenodes, np, nd, currentRequest[0].customerNum) == False:
                    continue

                # print(req,rou,np,nd)
                if self.timeCheck(rou, np, nd, req) == False:
                    continue
                # print(req,rou,np,nd)
                revenue = self.price * self.nodeList[req].customerNum  # 注意：这里的revenue是加入req之后增加的revenue
                if np == nd:
                    revenue += self.perCost * My.RealDis(routenodes[np], routenodes[np + 1])
                    revenue -= self.perCost * (My.RealDis(routenodes[np], currentRequest[0]) + \
                                               My.RealDis(currentRequest[0], currentRequest[1]) + My.RealDis(currentRequest[1], routenodes[np + 1]))
                else:
                    revenue += self.perCost * (My.RealDis(routenodes[np], routenodes[np + 1]) + My.RealDis(routenodes[nd], routenodes[nd + 1]))
                    revenue -= self.perCost * (My.RealDis(routenodes[np], currentRequest[0]) + My.RealDis(currentRequest[0], routenodes[np + 1]))
                    revenue -= self.perCost * (My.RealDis(routenodes[nd], currentRequest[1]) + My.RealDis(currentRequest[1], routenodes[nd + 1]))
                revenueTable[np, nd] = revenue
        # print(revenueTable)
        if numpy.max(revenueTable) == -numpy.inf:
            return [-numpy.inf, -1, -1]
        else:
            index = numpy.unravel_index(revenueTable.argmax(), revenueTable.shape)
            # print(revenueTable)
            return [numpy.max(revenueTable), index[0], index[1]]

    # 检验route中某区间是否超出容量
    def capacityCheck(self, routenodes, np, nd, cusNum):
        totalCusNum = routenodes[0].customerNum

        for i in range(1, np + 1):
            if routenodes[i].nodeType == 0:
                totalCusNum -= routenodes[i].customerNum
            elif routenodes[i].nodeType == 2:
                totalCusNum += routenodes[i].customerNum
            else:
                totalCusNum += routenodes[i].customerNum * routenodes[i].nodeType
        totalCusNum += cusNum
        if totalCusNum > self.vehicleCapacity:
            return False
        elif np == nd:
            return True
        else:
            for i in range(np + 1, nd + 1):
                if routenodes[i].nodeType == 0:
                    totalCusNum -= routenodes[i].customerNum
                elif routenodes[i].nodeType == 2:
                    totalCusNum += routenodes[i].customerNum
                else:
                    totalCusNum += routenodes[i].customerNum * routenodes[i].nodeType
                if totalCusNum > self.vehicleCapacity:
                    return False
        return True

    # 检验时间可行性
    def timeCheck(self, rou, np, nd, req):
        deliveryNode = self.nodeList[req + self.requestNum]
        pickNode = self.nodeList[req]
        routeCurrent = self.initialSolution.routes[rou]
        pickPreNode = routeCurrent.route[np]
        pickSucNode = routeCurrent.route[np + 1]
        deliveryPreNode = routeCurrent.route[nd]
        deliverySucNode = routeCurrent.route[nd + 1]

        # print(routeCurrent.schedule)
        if np == nd:
            pickTime = max(pickNode.timeWindow[0], routeCurrent.schedule[np] + My.TravelTime(pickPreNode, pickNode))
            if pickTime > pickNode.timeWindow[1]:
                return False
            deliveryTime = max(deliveryNode.timeWindow[0], pickTime + My.TravelTime(deliveryNode, pickNode))
            if deliveryTime > deliveryNode.timeWindow[1]:
                return False
            deliveryDeltaSuc = max(deliveryTime + My.TravelTime(deliveryNode, deliverySucNode) - routeCurrent.schedule[nd + 1], 0)
            if deliveryDeltaSuc > routeCurrent.FTS[nd + 1]:
                return False
            return True

            # pickup插入
        pickTime = max(pickNode.timeWindow[0], routeCurrent.schedule[np] + My.TravelTime(pickPreNode, pickNode))
        if pickTime > pickNode.timeWindow[1]:
            return False
        pickDeltaSuc = max(pickTime + My.TravelTime(pickNode, pickSucNode) - routeCurrent.schedule[np + 1], 0)
        if pickDeltaSuc > routeCurrent.FTS[np + 1]:
            return False

        # delivery插入
        deliveryPreTime = routeCurrent.schedule[nd] + max(0, pickDeltaSuc - routeCurrent.waitingTime[np + 1, nd])
        deliveryTime = max(deliveryNode.timeWindow[0], deliveryPreTime + My.TravelTime(deliveryNode, deliveryPreNode))
        if deliveryTime > deliveryNode.timeWindow[1]:
            return False
        deliveryDeltaSuc = max(deliveryTime + My.TravelTime(deliveryNode, deliverySucNode) - routeCurrent.schedule[nd + 1], 0)
        if deliveryDeltaSuc > routeCurrent.FTS[nd + 1]:
            return False
        return True
