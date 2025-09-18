# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt


def plot_cost(iter_num, best_costs):
    plt.plot(range(iter_num), best_costs, linewidth=1, color='b')
    plt.title("Total Revenue", fontsize=24, color='black')
    plt.xlabel("iteration", fontsize=14, color='black')
    plt.ylabel("total revenue", fontsize=14, color='black')
    plt.tick_params(axis='both', labelsize=14)
    plt.show()
