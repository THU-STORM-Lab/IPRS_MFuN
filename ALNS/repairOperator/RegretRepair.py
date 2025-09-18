# -*- coding: utf-8 -*-
import ALNS.instance.Route as Rou
import ALNS.algorithm.MyALNS as My
import numpy
import ALNS.instance.Node
import copy


class RegretRepair:  # 使用regret-m方法
    @staticmethod
    def repair(removedSolution, removeCustomers, toI, ins):
        solution = copy.deepcopy(removedSolution)
        toInsert = copy.deepcopy(toI)

        for req in removeCustomers:
            toInsert[req] = 1
        # print(toInsert)
        # 表中三项代表x值及插入位置
        xTable = -numpy.ones([ins.requestNum, ins.vehicleNr, 3]) * float("inf")
        availableRouteNum = numpy.zeros(ins.requestNum)
        for req in range(ins.requestNum):
            if toInsert[req] == 0:
                continue
            for rou in range(ins.vehicleNr):
                xTable[req, rou, :] = My.tryInsert(solution, req, rou, ins)
                if xTable[req, rou, 0] != -numpy.inf:
                    availableRouteNum[req] += 1

        # print("availableRouteNum",availableRouteNum)
        if numpy.max(availableRouteNum) == 0:
            return solution, toInsert
        [insertReq, insertRou] = My.minAvailableRoutes(xTable[:, :, 0], availableRouteNum)
        # print(xTable[insertReq,insertRou,:])
        solution.insertToRoute(insertRou, ins.nodeList[insertReq], ins.nodeList[insertReq + ins.requestNum],
                               xTable[insertReq, insertRou, 0], xTable[insertReq, insertRou, 1], xTable[insertReq, insertRou, 2])
        xTable[insertReq, :, :] = -numpy.inf
        # print("insert success",insertReq)
        toInsert[insertReq] = 0

        for iter in range(ins.requestNum - 1):
            # 只需对上一轮有操作的route重新计算各request插入的x值
            availableRouteNum = numpy.zeros(ins.requestNum)
            # print(toInsert)
            for req in range(ins.requestNum):

                if toInsert[req] == 1:
                    xTable[req, insertRou, :] = My.tryInsert(solution, req, insertRou, ins)
                    for rou in range(ins.vehicleNr):
                        if xTable[req, rou, 0] != -numpy.inf:
                            availableRouteNum[req] += 1

            # print("availableRouteNum",availableRouteNum)
            if numpy.max(availableRouteNum) == 0:
                return solution, toInsert
            [insertReq, insertRou] = My.minAvailableRoutes(xTable[:, :, 0], availableRouteNum)
            solution.insertToRoute(insertRou, ins.nodeList[insertReq], ins.nodeList[insertReq + ins.requestNum],
                                   xTable[insertReq, insertRou, 0], xTable[insertReq, insertRou, 1], xTable[insertReq, insertRou, 2])
            xTable[insertReq, :, :] = -numpy.inf
            # print("insert success",insertReq)
            toInsert[insertReq] = 0

        return solution, toInsert
