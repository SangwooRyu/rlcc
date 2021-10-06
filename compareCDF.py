import argparse
import copy
import os
import warnings
import time
import json
import numpy as np

import matplotlib.pyplot as plt
    
parser = argparse.ArgumentParser(description='RL Result Summarizer')
parser.add_argument('--original',
                    help='original result json file')
parser.add_argument('--rl',
                    help='rl result json file')
args = parser.parse_args()

if __name__ == "__main__":
    data_path_1 = args.original
    data_path_2 = args.rl
    obj1 = {}
    obj2 = {}

    with open(data_path_1, "r") as data_json:
        obj1 = json.load(data_json)
    
    with open(data_path_2, "r") as data_json:
        obj2 = json.load(data_json)

    throughputs1 = np.array([])
    throughputs2 = np.array([])
    losses1 = np.array([])
    losses2 = np.array([])

    for p in obj1:
        for p2 in obj1[p]:
            throughputs1 = np.append(throughputs1, obj1[p][p2]['throughput'])
            losses1 = np.append(losses1, obj1[p][p2]['packetLoss'])

    for p in obj2:
        for p2 in obj2[p]:
            throughputs2 = np.append(throughputs2, obj2[p][p2]['throughput'])
            losses2 = np.append(losses2, obj2[p][p2]['packetLoss'])

    
    timestr = time.strftime("%Y%m%d-%H%M%S")
    dir_path  ='./result/CDFfig_' + timestr
    os.mkdir(dir_path)
    
    t1_count, t1_bins_count = np.histogram(throughputs1, bins=50)
    t1_pdf = t1_count / sum(t1_count)
    t1_cdf = np.cumsum(t1_pdf)
    t2_count, t2_bins_count = np.histogram(throughputs2, bins=50)
    t2_pdf = t2_count / sum(t2_count)
    t2_cdf = np.cumsum(t2_pdf)

    plt.plot(t1_bins_count[1:], t1_cdf, label="Original")
    plt.plot(t2_bins_count[1:], t2_cdf, label="RL")
    plt.legend()
    plt.savefig(dir_path + '/throughput_CDF.png', dpi=300)
    plt.clf()

    l1_count, l1_bins_count = np.histogram(losses1, bins=50)
    l1_pdf = l1_count / sum(l1_count)
    l1_cdf = np.cumsum(l1_pdf)
    l2_count, l2_bins_count = np.histogram(losses2, bins=50)
    l2_pdf = l2_count / sum(l2_count)
    l2_cdf = np.cumsum(l2_pdf)

    plt.plot(l1_bins_count[1:], l1_cdf, label="Original")
    plt.plot(l2_bins_count[1:], l2_cdf, label="RL")
    plt.legend()
    plt.savefig(dir_path + '/loss_CDF.png', dpi=300)
    plt.clf()
