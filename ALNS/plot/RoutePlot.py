# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
from ALNS.instance.Route import Route
from ALNS.instance.Node import Node


def route_plot(best_routes):
    colormap = plt.get_cmap('nipy_spectral')(np.linspace(0, 1, len(best_routes.routes) + 1))
    count = 0
    for route in best_routes.routes:
        current_color = colormap[count]
        count += 1
        customer_count = 0
        for customer in route.route:
            last_node = [route.route[max(customer_count - 1, 0)].coordinate[0],
                         route.route[max(customer_count - 1, 0)].coordinate[1]]
            plt.plot([last_node[0], customer.coordinate[0]],
                     [last_node[1], customer.coordinate[1]],
                     color=current_color)
            plt.scatter(customer.coordinate[0], customer.coordinate[1], color='b')
            # plt.annotate(customer.id,(customer.coordinate[0], customer.coordinate[1]))
            customer_count += 1

    plt.title('Route Graph    Total Revenue: %.2f' % best_routes.totalRevenue)
    plt.show()
