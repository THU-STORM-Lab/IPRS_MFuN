# -*- coding: utf-8 -*-
from random import choice
import copy
import ALNS.algorithm.MyALNS as My


# 删除相关度最高的
class ShawDestroy():

    @staticmethod
    def destroy(s, destroyNum, toI, ins):  # 传入当前解决方案和destroy的结点数
        removeCustomers = []
        solution = copy.deepcopy(s)
        toInsert = copy.deepcopy(toI)

        InsertedReqs = []
        for i in range(len(toInsert)):
            if toInsert[i] == 0:
                InsertedReqs.append(i)

        # print("InsertedReqs",InsertedReqs)
        if len(InsertedReqs) == 0:
            return removeCustomers, solution
        reqId = choice(InsertedReqs)

        while (len(removeCustomers) < destroyNum):
            # print(reqId)

            for r in solution.routes:
                # print(r)
                count = 1
                for n in r.route[1:-1]:
                    if n.id == reqId:
                        route = r
                        nodeIndex = count
                        node = n
                    elif n.id == reqId + ins.requestNum:
                        pairIndex = count
                        pairNode = n
                        count = 0
                        break
                    count += 1
                if count == 0:
                    break

            # print('nodeIndex:', nodeIndex)
            # print(len(route.route))
            solution.removeRoute(route)

            # 维护route的revenue
            if pairIndex == nodeIndex + 1:
                route.revenue -= node.customerNum * ins.price
                route.revenue += ins.perCost * (My.RealDis(pairNode, node) + My.RealDis(pairNode, route.route[pairIndex + 1]) + My.RealDis(node,
                                                                                                                                           route.route[
                                                                                                                                               nodeIndex - 1]))
                route.revenue -= ins.perCost * (My.RealDis(route.route[nodeIndex - 1], route.route[pairIndex + 1]))
            else:
                route.revenue -= node.customerNum * ins.price
                route.revenue += ins.perCost * (My.RealDis(pairNode, route.route[pairIndex - 1]) + My.RealDis(pairNode, route.route[pairIndex + 1]))
                route.revenue -= ins.perCost * (My.RealDis(route.route[pairIndex - 1], route.route[pairIndex + 1]))
                route.revenue += ins.perCost * (My.RealDis(node, route.route[nodeIndex - 1]) + My.RealDis(node, route.route[nodeIndex + 1]))
                route.revenue -= ins.perCost * (My.RealDis(route.route[nodeIndex - 1], route.route[nodeIndex + 1]))

            route.removeNode(node)
            route.removeNode(pairNode)

            toInsert[reqId] = 1
            removeCustomers.append(reqId)
            InsertedReqs.remove(reqId)
            solution.addRouteToRoutes(route)

            if len(InsertedReqs) == 0:
                return removeCustomers, solution
            # 根据relatedness确定下一个去除的req
            # 此处相关度考虑了距离、需求、时间窗
            # 此处有三个参数
            minRelate = float("inf")
            for reqId in InsertedReqs:
                nextNode = ins.nodeList[reqId]
                nextPairNode = ins.nodeList[reqId + ins.requestNum]

                relatedness = 3 * (My.Dis(pairNode.coordinate, nextPairNode.coordinate) + My.Dis(node.coordinate, nextNode.coordinate))
                + 2 * abs(node.customerNum - nextNode.customerNum)
                + 0.05 * abs(0.5 * (node.timeWindow[0] + node.timeWindow[1]) - 0.5 * (nextNode.timeWindow[0] + nextNode.timeWindow[1]))
                + 0.05 * abs(
                    0.5 * (pairNode.timeWindow[0] + pairNode.timeWindow[1]) - 0.5 * (nextPairNode.timeWindow[0] + nextPairNode.timeWindow[1]))

                if (relatedness < minRelate):
                    minRelate = relatedness
                    temp = reqId
            reqId = temp
        '''    
        print("after remove _______________________________________")
        print(solution)
        print("InsertedReqs",InsertedReqs)
        '''

        # print(My.rev(solution,ins))
        return removeCustomers, solution
