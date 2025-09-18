# -*- coding: utf-8 -*-

import ALNS.instance.Instance
import ALNS.instance.Route as Rou
import ALNS.instance.Node as Nod
import ALNS.algorithm.MyALNS as My
import numpy
import copy


class DistanceGreedyRepair:
    @staticmethod
    def repair(removedSolution, removeCustomers, toI, ins):
        solution = copy.deepcopy(removedSolution)
        toInsert = copy.deepcopy(toI)
        for req in removeCustomers:
            toInsert[req] = 1

        xTable = numpy.ones([ins.requestNum, ins.vehicleNr, 3]) * numpy.inf  # 表中三项代表x值及插入位置
        for req in range(ins.requestNum):
            if toInsert[req] == 0:
                continue
            for rou in range(ins.vehicleNr):
                # print(req,rou)
                # print(xTable[req,rou,:])
                # print(self.tryInsert(req,rou) )
                xTable[req, rou, :] = My.tryInsertDistance(solution, req, rou, ins)
        if numpy.min(xTable[:, :, 0]) == numpy.inf:
            return solution, toInsert
        [insertReq, insertRou] = numpy.unravel_index(xTable[:, :, 0].argmin(), xTable[:, :, 0].shape)
        solution.insertToRoute(insertRou, ins.nodeList[insertReq], ins.nodeList[insertReq + ins.requestNum],
                               xTable[insertReq, insertRou, 0], xTable[insertReq, insertRou, 1], xTable[insertReq, insertRou, 2])
        xTable[insertReq, :, :] = numpy.inf
        toInsert[insertReq] = 0

        for iter in range(ins.requestNum - 1):
            # 只需对上一轮有操作的route重新计算各request插入的x值
            for req in range(ins.requestNum):
                if toInsert[req] == 1:
                    xTable[req, insertRou, :] = My.tryInsertDistance(solution, req, insertRou, ins)
            if numpy.min(xTable[:, :, 0]) == numpy.inf:
                return solution, toInsert
            [insertReq, insertRou] = numpy.unravel_index(xTable[:, :, 0].argmin(), xTable[:, :, 0].shape)
            solution.insertToRoute(insertRou, ins.nodeList[insertReq], ins.nodeList[insertReq + ins.requestNum],
                                   xTable[insertReq, insertRou, 0], xTable[insertReq, insertRou, 1], xTable[insertReq, insertRou, 2])
            xTable[insertReq, :, :] = numpy.inf
            toInsert[insertReq] = 0

        return solution, toInsert
