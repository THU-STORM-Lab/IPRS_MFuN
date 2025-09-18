# -*- coding: utf-8 -*-3
from doctest import REPORT_CDIFF
import ALNS.instance.Route
import ALNS.algorithm.MyALNS as My
import copy

class WorstDestroy():

    @staticmethod
    def destroy(s, destroyNum, toI, ins):     # 传入当前解决方案和destroy的点数
        removeCustomers = []
        solution = copy.deepcopy(s)
        toInsert = copy.deepcopy(toI)
        while(len(removeCustomers) < destroyNum):
            # 找去除后带来revenue最大的点（此处的新增revenue为负数）
            if 0 not in toInsert:
                return removeCustomers, solution
            bestFitness = -float("inf")        
            for r in solution.routes:
                nodeIndex = 1
                if len(r.route) == r.route[0].vehicleType:
                    continue
                for nodeIndex in range(1,len(r.route)-1):
                    if r.route[nodeIndex].nodeType != 1:
                        continue
                    node = r.route[nodeIndex]
                    reqId = node.id

                    for pairIndex in range(nodeIndex,r.nodeNum-1):
                        if r.route[pairIndex].id == reqId+ins.requestNum:
                            break
                    pairNode = r.route[pairIndex ]
                    if pairIndex==nodeIndex+1:
                        #print(nodeIndex)
                        #print(pairIndex)
                        #print(r.route)
                        fitness =   -node.customerNum*ins.price\
                            + ins.perCost*(My.RealDis(pairNode,node) \
                            + My.RealDis(pairNode,r.route[pairIndex+1]) \
                            + My.RealDis(node,r.route[nodeIndex-1]) \
                            - My.RealDis(r.route[nodeIndex-1],r.route[pairIndex+1]))
                    else:
                        fitness = -node.customerNum*ins.price \
                            + ins.perCost*(My.RealDis(pairNode,r.route[pairIndex-1])+My.RealDis(pairNode,r.route[pairIndex+1])\
                            - My.RealDis(r.route[pairIndex-1],r.route[pairIndex+1])\
                            + My.RealDis(node,r.route[nodeIndex-1]) + My.RealDis(node,r.route[nodeIndex+1])\
                            - My.RealDis(r.route[nodeIndex-1],r.route[nodeIndex+1]))
                    
                    
                    if fitness > bestFitness:
                        bestFitness = fitness
                        route = r
                        tempNodeIndex = nodeIndex
                        tempPairIndex = pairIndex
                        tempReqId = reqId
                        toInsert[reqId] = 1
            
            #print("----------")
            #print(route)
            #print(node)
            #print(pairNode )
            #print(tempNodeIndex)
            
            solution.removeRoute(route)
            node = route.route[tempNodeIndex]
            pairNode = route.route[tempPairIndex ]
            route.revenue += bestFitness

            
            route.removeNode(node)
            route.removeNode(pairNode)

            removeCustomers.append(tempReqId)
            solution.addRouteToRoutes(route)
            #print(My.rev(solution,ins))

        
        return removeCustomers, solution








