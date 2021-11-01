import argparse
import copy
import os
import warnings
import time
import json
import numpy as np
import pandas as pd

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
    rtts1 = np.array([])
    rtts2 = np.array([])
    qoes1 = np.array([])
    qoes2 = np.array([])

    for p in obj1:
        for p2 in obj1[p]:
            throughputs1 = np.append(throughputs1, obj1[p][p2]['throughput'])
            losses1 = np.append(losses1, obj1[p][p2]['packetLoss'])
            rtts1 = np.append(rtts1, obj1[p][p2]['delay'])
            qoes1 = np.append(qoes1, obj1[p][p2]['QoE'])

    for p in obj2:
        for p2 in obj2[p]:
            throughputs2 = np.append(throughputs2, obj2[p][p2]['throughput'])
            losses2 = np.append(losses2, obj2[p][p2]['packetLoss'])
            rtts2 = np.append(rtts2, obj2[p][p2]['delay'])
            qoes2 = np.append(qoes2, obj2[p][p2]['QoE'])

    print("Summary")
    print("- Original Algorithm")
    print(f"-- Average Throughput: {np.mean(throughputs1)}")
    print(f"-- Average Loss: {np.mean(losses1)}")
    print(f"-- Average RTT: {np.mean(rtts1)}")
    print(f"-- Average QoE: {np.mean(qoes1)}")
    print("- RL Algorithm")
    print(f"-- Average Throughput: {np.mean(throughputs2)}")
    print(f"-- Average Loss: {np.mean(losses2)}")
    print(f"-- Average RTT: {np.mean(rtts2)}")
    print(f"-- Average QoE: {np.mean(qoes2)}")
    
    timestr = time.strftime("%Y%m%d-%H%M%S")
    dir_path  ='./result/CDF_' + timestr
    os.mkdir(dir_path)
    
    t1_count, t1_bins_count = np.histogram(throughputs1, bins=50)
    t1_pdf = t1_count / sum(t1_count)
    t1_cdf = np.cumsum(t1_pdf)
    t2_count, t2_bins_count = np.histogram(throughputs2, bins=50)
    t2_pdf = t2_count / sum(t2_count)
    t2_cdf = np.cumsum(t2_pdf)

    t1_c = np.array([t1_bins_count[1:], t1_cdf]).T
    t1_df = pd.DataFrame(t1_c)
    t1_df.to_excel(excel_writer = dir_path + "/throughput_CDF_original.xlsx")

    t2_c = np.array([t2_bins_count[1:], t2_cdf]).T
    t2_df = pd.DataFrame(t2_c)
    t2_df.to_excel(excel_writer = dir_path + "/throughput_CDF_rl.xlsx")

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

    l1_c = np.array([l1_bins_count[1:], l1_cdf]).T
    l1_df = pd.DataFrame(l1_c)
    l1_df.to_excel(excel_writer = dir_path + "/loss_CDF_original.xlsx")

    l2_c = np.array([l2_bins_count[1:], l2_cdf]).T
    l2_df = pd.DataFrame(l2_c)
    l2_df.to_excel(excel_writer = dir_path + "/loss_CDF_rl.xlsx")

    plt.plot(l1_bins_count[1:], l1_cdf, label="Original")
    plt.plot(l2_bins_count[1:], l2_cdf, label="RL")
    plt.legend()
    plt.savefig(dir_path + '/loss_CDF.png', dpi=300)
    plt.clf()

    d1_count, d1_bins_count = np.histogram(rtts1, bins=50)
    d1_pdf = d1_count / sum(d1_count)
    d1_cdf = np.cumsum(d1_pdf)
    d2_count, d2_bins_count = np.histogram(rtts2, bins=50)
    d2_pdf = d2_count / sum(d2_count)
    d2_cdf = np.cumsum(d2_pdf)

    d1_c = np.array([d1_bins_count[1:], d1_cdf]).T
    d1_df = pd.DataFrame(d1_c)
    d1_df.to_excel(excel_writer = dir_path + "/rtt_CDF_original.xlsx")

    d2_c = np.array([d2_bins_count[1:], d2_cdf]).T
    d2_df = pd.DataFrame(d2_c)
    d2_df.to_excel(excel_writer = dir_path + "/rtt_CDF_rl.xlsx")

    plt.plot(d1_bins_count[1:], d1_cdf, label="Original")
    plt.plot(d2_bins_count[1:], d2_cdf, label="RL")
    plt.legend()
    plt.savefig(dir_path + '/rtt_CDF.png', dpi=300)
    plt.clf()
