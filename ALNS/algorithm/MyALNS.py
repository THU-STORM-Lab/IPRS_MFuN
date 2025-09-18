# -*- coding: utf-8 -*-


import ALNS.instance.Node
import copy
import math
import numpy


# 计算两点间距离
def Dis(coordinateA, coordinateB):
    return numpy.linalg.norm(numpy.array(coordinateA) - numpy.array(coordinateB))


# 计算两点间真实距离
def RealDis(nodeA, nodeB):
    coordinateA = nodeA.coordinate
    coordinateB = nodeB.coordinate
    cityA = nodeA.city
    cityB = nodeB.city
    dis = Dis(coordinateA, coordinateB)
    if cityA == cityB:
        # return math.pow(dis,0.85)*325
        return 185 * dis
    else:
        # return math.pow(dis,0.66)*1186
        return 220 * dis


# 计算两点间旅行时间
def TravelTime(nodeA, nodeB):
    coordinateA = nodeA.coordinate
    coordinateB = nodeB.coordinate
    cityA = nodeA.city
    cityB = nodeB.city
    dis = Dis(coordinateA, coordinateB)
    if cityA == cityB:
        # return math.pow(dis,0.85)*0.774
        return 0.445 * dis  # 185*dis*0.0024 # 城市内25km/h
    else:
        # return math.pow(dis,0.66)
        return 0.22 * dis  # 220*dis*0.001 # 城市内60km/h


# 计算表中每行最大值与次大值之差，并返回差最大的行中最大值位置
def maxdif2(t):
    dif = numpy.zeros(numpy.size(t, 0))
    for i in range(numpy.size(t, 0)):
        temp = copy.deepcopy(t[i, :])
        # print(temp)
        maxone = numpy.max(temp)
        argmaxone = numpy.argmax(temp)
        temp[argmaxone] = -1
        secone = numpy.max(temp)
        dif[i] = maxone - secone
        # print(dif)
    # print(np.argmax(dif))
    maxone = numpy.argmax(dif)
    return [maxone, numpy.argmax(t[maxone, :])]


# 找到可插入路径最少的request，如有tie返回revenue最大的行中最大值位置
def minAvailableRoutes(t, a):
    for i in range(numpy.size(t, 0)):
        if a[i] == 0:
            a[i] = numpy.inf
    mina = numpy.min(a)
    score = -numpy.ones(numpy.size(t, 0)) * numpy.inf
    for i in range(numpy.size(t, 0)):
        if a[i] == mina:
            score[i] = max(t[i, :])
    maxone = numpy.argmax(score)
    return [maxone, numpy.argmax(t[maxone, :])]


'''
def maxdif(t):
    
    dif = numpy.zeros(numpy.size(t,0))
    numRou = numpy.size(t,1)
    for i in range(numpy.size(t,0)):
        if numRou ==1:
            dif[i] = t[i,0]
            continue
        temp = copy.deepcopy(t[i,:])
        #print(temp)
        maxone = numpy.max(temp)
        argmaxone = numpy.argmax(temp)
        dif[i] = numpy.sum(numpy.ones(numRou)*maxone-temp)
        print(dif)
    # print(np.argmax(dif))
    return [numpy.argmax(dif),numpy.argmax(t[numpy.argmax(dif),:])]
'''


def tryInsert(sol, req, rou, ins):
    currentRequest = [ins.nodeList[req], ins.nodeList[req + ins.requestNum]]
    # print(sol)
    routenodes = sol.routes[rou].route

    revenueTable = -numpy.ones([len(routenodes) - 1, len(routenodes) - 1]) * float("inf")
    for np in range(len(routenodes) - 1):
        for nd in range(np, len(routenodes) - 1):
            if capacityCheck(routenodes, np, nd, currentRequest[0].customerNum, ins) == False:
                continue
            # print(req,rou,np,nd)
            if timeCheck(sol.routes[rou], np, nd, req, ins) == False:
                continue
            # print(req,rou,np,nd)
            if backCheck(sol.routes[rou], np, nd, req, ins) == False:
                continue
            # print(req,rou,np,nd)
            revenue = ins.price * ins.nodeList[req].customerNum  # 注意：这里的revenue是加入req之后增加的revenue
            if np == nd:
                revenue += ins.perCost * RealDis(routenodes[np], routenodes[np + 1])
                revenue -= ins.perCost * (RealDis(routenodes[np], currentRequest[0]) \
                                          + RealDis(currentRequest[0], currentRequest[1]) \
                                          + RealDis(currentRequest[1], routenodes[np + 1]))
            else:
                revenue += ins.perCost * (RealDis(routenodes[np], routenodes[np + 1]) + RealDis(routenodes[nd], routenodes[nd + 1]))
                revenue -= ins.perCost * (RealDis(routenodes[np], currentRequest[0]) + RealDis(currentRequest[0], routenodes[np + 1]))
                revenue -= ins.perCost * (RealDis(routenodes[nd], currentRequest[1]) + RealDis(currentRequest[1], routenodes[nd + 1]))
            revenueTable[np, nd] = revenue
    if numpy.max(revenueTable) == -numpy.inf:
        return [-numpy.inf, -1, -1]
    else:
        index = numpy.unravel_index(revenueTable.argmax(), revenueTable.shape)
        # print(revenueTable)
        return [numpy.max(revenueTable), index[0], index[1]]


def tryInsertDistance(sol, req, rou, ins):
    currentRequest = [ins.nodeList[req], ins.nodeList[req + ins.requestNum]]
    routenodes = sol.routes[rou].route

    disTable = numpy.ones([len(routenodes), len(routenodes)]) * float("inf")
    for np in range(len(routenodes) - 1):
        for nd in range(np, len(routenodes) - 1):
            if capacityCheck(routenodes, np, nd, currentRequest[0].customerNum, ins) == False:
                continue
            # print(req,rou,np,nd)
            if timeCheck(sol.routes[rou], np, nd, req, ins) == False:
                continue
            # print(req,rou,np,nd)
            if backCheck(sol.routes[rou], np, nd, req, ins) == False:
                continue
            # print(req,rou,np,nd)
            dis = 0  # 注意：这里的dis是加入req之后增加的distance
            if np == nd:
                dis -= Dis(routenodes[np].coordinate, routenodes[np + 1].coordinate)
                dis += Dis(routenodes[np].coordinate, currentRequest[0].coordinate) + Dis(currentRequest[0].coordinate,
                                                                                          currentRequest[1].coordinate) + Dis(
                    currentRequest[1].coordinate, routenodes[np + 1].coordinate)
            else:
                dis -= (Dis(routenodes[np].coordinate, routenodes[np + 1].coordinate) + Dis(routenodes[nd].coordinate, routenodes[nd + 1].coordinate))
                dis += Dis(routenodes[np].coordinate, currentRequest[0].coordinate) + Dis(currentRequest[0].coordinate, routenodes[np + 1].coordinate)
                dis += Dis(routenodes[nd].coordinate, currentRequest[1].coordinate) + Dis(currentRequest[1].coordinate, routenodes[nd + 1].coordinate)
            disTable[np, nd] = dis
    if numpy.min(disTable) == numpy.inf:
        return [numpy.inf, -1, -1]
    else:
        index = numpy.unravel_index(disTable.argmin(), disTable.shape)
        # print(disTable)
        np = index[0]
        nd = index[1]
        revenue = ins.price * ins.nodeList[req].customerNum
        if np == nd:
            revenue += ins.perCost * RealDis(routenodes[np], routenodes[np + 1])
            revenue -= ins.perCost * (RealDis(routenodes[np], currentRequest[0]) \
                                      + RealDis(currentRequest[0], currentRequest[1]) \
                                      + RealDis(currentRequest[1], routenodes[np + 1]))
        else:
            revenue += ins.perCost * (RealDis(routenodes[np], routenodes[np + 1]) + RealDis(routenodes[nd], routenodes[nd + 1]))
            revenue -= ins.perCost * (RealDis(routenodes[np], currentRequest[0]) + RealDis(currentRequest[0], routenodes[np + 1]))
            revenue -= ins.perCost * (RealDis(routenodes[nd], currentRequest[1]) + RealDis(currentRequest[1], routenodes[nd + 1]))
        return [revenue, np, nd]


# 检验route中某区间是否超出容量
def capacityCheck(routenodes, np, nd, cusNum, ins):
    totalCusNum = routenodes[0].customerNum

    for i in range(1, np + 1):
        if routenodes[i].nodeType == 0:
            totalCusNum -= routenodes[i].customerNum
        elif routenodes[i].nodeType == 2:
            totalCusNum += routenodes[i].customerNum
        else:
            totalCusNum += routenodes[i].customerNum * routenodes[i].nodeType
    totalCusNum += cusNum
    if totalCusNum > ins.vehicleCapacity:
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
            if totalCusNum > ins.vehicleCapacity:
                return False
    return True


# 检验route中是否折回再进行服务，即先到目标城市再折返
def backCheck(routeCurrent, np, nd, req, ins):
    deliveryNode = ins.nodeList[req + ins.requestNum]
    pickNode = ins.nodeList[req]
    pickPreNode = routeCurrent.route[np]
    pickSucNode = routeCurrent.route[np + 1]
    deliveryPreNode = routeCurrent.route[nd]
    deliverySucNode = routeCurrent.route[nd + 1]

    if np == 0:
        if TravelTime(deliveryNode, deliverySucNode) > 40:
            return False
        return True

    if pickPreNode.nodeType == -1 and TravelTime(pickPreNode, pickNode) > 40:
        return False
    return True


# 检验时间可行性
def timeCheck(routeCurrent, np, nd, req, ins):
    deliveryNode = ins.nodeList[req + ins.requestNum]
    pickNode = ins.nodeList[req]
    pickPreNode = routeCurrent.route[np]
    pickSucNode = routeCurrent.route[np + 1]
    deliveryPreNode = routeCurrent.route[nd]
    deliverySucNode = routeCurrent.route[nd + 1]

    # print(routeCurrent.schedule)
    if np == nd:
        pickTime = max(pickNode.timeWindow[0], routeCurrent.schedule[np] + TravelTime(pickPreNode, pickNode))
        if pickTime > pickNode.timeWindow[1]:
            return False
        deliveryTime = max(deliveryNode.timeWindow[0], pickTime + TravelTime(deliveryNode, pickNode))
        if deliveryTime > deliveryNode.timeWindow[1]:
            return False
        deliveryDeltaSuc = max(deliveryTime + TravelTime(deliveryNode, deliverySucNode) - routeCurrent.schedule[nd + 1], 0)
        if deliveryDeltaSuc > routeCurrent.FTS[nd + 1]:
            return False
        return True

        # pickup插入
    pickTime = max(pickNode.timeWindow[0], routeCurrent.schedule[np] + TravelTime(pickPreNode, pickNode))
    if pickTime > pickNode.timeWindow[1]:
        return False
    pickDeltaSuc = max(pickTime + TravelTime(pickNode, pickSucNode) - routeCurrent.schedule[np + 1], 0)
    if pickDeltaSuc > routeCurrent.FTS[np + 1]:
        return False

    # delivery插入
    deliveryPreTime = routeCurrent.schedule[nd] + max(0, pickDeltaSuc - routeCurrent.waitingTime[np + 1, nd])
    deliveryTime = max(deliveryNode.timeWindow[0], deliveryPreTime + TravelTime(deliveryNode, deliveryPreNode))
    if deliveryTime > deliveryNode.timeWindow[1]:
        return False
    deliveryDeltaSuc = max(deliveryTime + TravelTime(deliveryNode, deliverySucNode) - routeCurrent.schedule[nd + 1], 0)
    if deliveryDeltaSuc > routeCurrent.FTS[nd + 1]:
        return False
    return True


# 计算revenue
def rev(Sol, ins):
    revenue = 0
    for r in Sol.routes:
        for nodeIndex in range(len(r.route)):
            if nodeIndex == 0:
                continue

            lastNode = r.route[nodeIndex - 1]
            n = r.route[nodeIndex]
            if n.nodeType == 1:
                revenue += n.customerNum * ins.price
            revenue -= ins.perCost * RealDis(n, lastNode)
    print(revenue)
    print(Sol.totalRevenue)
    if (abs(revenue - Sol.totalRevenue) > 2):
        return False
    return True
