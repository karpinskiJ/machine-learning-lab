import gc
from matplotlib import pyplot as plt
from KnapSack import KnapSack
import numpy as np
import random
import time

def generate_plot(x, y, title):
    plt.plot(x, y)
    plt.title(label=title)
    plt.xlabel("Number of items")
    plt.ylabel("Time in seconds")
    plt.plt



gc_old = gc.isenabled()
max_elements_number =11
number_of_elements = list(range(1, max_elements_number+1))
capacity = 9
weights = []
profits = []
times = []
for number in number_of_elements:
    weights.append( np.array(random.sample(range(0,max_elements_number+1 ),number)))
    profits.append( np.array(random.sample(range(0,max_elements_number+1),number)))



for i in range(0,max_elements_number):
    time_start = time.process_time()
    knap_sack = KnapSack(profits=profits[i], weights=weights[i], capacity=9)
    knap_sack.solve_knapsack_brute_force()
    time_stop = time.process_time()
    times.append(time_stop - time_start)
gc.disable()
generate_plot(number_of_elements, times,"Brute Force","./plot_brute_force.png")
