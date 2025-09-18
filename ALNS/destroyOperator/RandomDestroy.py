# -*- coding: utf-8 -*-
import copy
from random import choice
import ALNS.algorithm.MyALNS as My


class RandomDestroy():

    @staticmethod
    def destroy(s, destroyNum, toI, ins):  # 传入当前解决方案和destroy的结点数
        removeCustomers = []
        solution = copy.deepcopy(s)
        toInsert = copy.deepcopy(toI)
        while len(removeCustomers) <= destroyNum:

            if min(toInsert) == 1:
                break

            route = choice(solution.routes)  # 随机选择一个路径
            if route.nodeNum <= 2:
                continue

            # 确定去除的reqId,并去除对应的两个点,更新revenue
            nodeIndex = choice(range(1, route.nodeNum - 1))
            node = route.route[nodeIndex]
            if node.nodeType == 0 or node.nodeType == 2:
                continue
            elif node.nodeType == -1:  # delivery
                reqId = node.id - ins.requestNum

                pairIndex = 1
                for pairIndex in range(1, nodeIndex):
                    if route.route[pairIndex].id == reqId:
                        break
                # pair在前
                a = -node.customerNum * ins.price

                pairNode = route.route[pairIndex]
                if pairIndex == nodeIndex - 1:
                    a += ins.perCost * (My.RealDis(pairNode, node) + My.RealDis(pairNode, route.route[pairIndex - 1]) + My.RealDis(node, route.route[
                        nodeIndex + 1]))
                    a -= ins.perCost * (My.RealDis(route.route[nodeIndex + 1], route.route[pairIndex - 1]))
                else:
                    a += ins.perCost * (My.RealDis(pairNode, route.route[pairIndex - 1]) + My.RealDis(pairNode, route.route[pairIndex + 1]))
                    a -= ins.perCost * (My.RealDis(route.route[pairIndex - 1], route.route[pairIndex + 1]))
                    a += ins.perCost * (My.RealDis(node, route.route[nodeIndex - 1]) + My.RealDis(node, route.route[nodeIndex + 1]))
                    a -= ins.perCost * (My.RealDis(route.route[nodeIndex - 1], route.route[nodeIndex + 1]))
            elif node.nodeType == 1:
                # print(node)
                # print("node.id",node.id)
                reqId = node.id
                # print("1",reqId)
                for pairIndex in range(nodeIndex, route.nodeNum - 1):
                    if route.route[pairIndex].id == reqId + ins.requestNum:
                        break
                # pair在后
                a = -node.customerNum * ins.price
                pairNode = route.route[pairIndex]
                if pairIndex == nodeIndex + 1:
                    a += ins.perCost * (My.RealDis(pairNode, node) + My.RealDis(pairNode, route.route[pairIndex + 1]) + My.RealDis(node, route.route[
                        nodeIndex - 1]))
                    a -= ins.perCost * (My.RealDis(route.route[nodeIndex - 1], route.route[pairIndex + 1]))
                else:
                    a += ins.perCost * (My.RealDis(pairNode, route.route[pairIndex - 1]) + My.RealDis(pairNode, route.route[pairIndex + 1]))
                    a -= ins.perCost * (My.RealDis(route.route[pairIndex - 1], route.route[pairIndex + 1]))
                    a += ins.perCost * (My.RealDis(node, route.route[nodeIndex - 1]) + My.RealDis(node, route.route[nodeIndex + 1]))
                    a -= ins.perCost * (My.RealDis(route.route[nodeIndex - 1], route.route[nodeIndex + 1]))
            solution.removeRoute(route)
            '''
            print(nodeIndex)
            print(pairIndex)
            print(a)
            print(route)
            '''
            route.revenue += a
            route.removeNode(node)
            route.removeNode(pairNode)

            removeCustomers.append(reqId)
            toInsert[reqId] = 1
            solution.addRouteToRoutes(route)

        # print(My.rev(solution,ins))
        return removeCustomers, solution
