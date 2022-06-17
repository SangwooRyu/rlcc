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
parser.add_argument('--m1',
                    help='m1 result json file')
parser.add_argument('--m2',
                    help='m2 result json file')
parser.add_argument('--m3',
                    help='m3 result json file')
args = parser.parse_args()

if __name__ == "__main__":
    data_path_1 = args.m1
    data_path_2 = args.m2
    data_path_3 = args.m3
    obj1 = {}
    obj2 = {}
    obj3 = {}

    with open(data_path_1, "r") as data_json:
        obj1 = json.load(data_json)
    
    with open(data_path_2, "r") as data_json:
        obj2 = json.load(data_json)

    with open(data_path_3, "r") as data_json:
        obj3 = json.load(data_json)

    throughputs1 = np.array([])
    throughputs2 = np.array([])
    throughputs3 = np.array([])
    losses1 = np.array([])
    losses2 = np.array([])
    losses3 = np.array([])
    rtts1 = np.array([])
    rtts2 = np.array([])
    rtts3 = np.array([])
    qoes1 = np.array([])
    qoes2 = np.array([])
    qoes3 = np.array([])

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

    for p in obj3:
        for p2 in obj3[p]:
            throughputs3 = np.append(throughputs3, obj3[p][p2]['throughput'])
            losses3 = np.append(losses3, obj3[p][p2]['packetLoss'])
            rtts3 = np.append(rtts3, obj3[p][p2]['delay'])
            qoes3 = np.append(qoes3, obj3[p][p2]['QoE'])

    print("Summary")
    print("- M1")
    print(f"-- Average Throughput: {np.mean(throughputs1)}")
    print(f"-- Average Loss: {np.mean(losses1)}")
    print(f"-- Average RTT: {np.mean(rtts1)}")
    print(f"-- Average QoE: {np.mean(qoes1)}")
    print("- M2")
    print(f"-- Average Throughput: {np.mean(throughputs2)}")
    print(f"-- Average Loss: {np.mean(losses2)}")
    print(f"-- Average RTT: {np.mean(rtts2)}")
    print(f"-- Average QoE: {np.mean(qoes2)}")
    print("- M3")
    print(f"-- Average Throughput: {np.mean(throughputs3)}")
    print(f"-- Average Loss: {np.mean(losses3)}")
    print(f"-- Average RTT: {np.mean(rtts3)}")
    print(f"-- Average QoE: {np.mean(qoes3)}")
    
    timestr = time.strftime("%Y%m%d-%H%M%S")
    dir_path  ='./result/CDF_' + timestr
    os.mkdir(dir_path)
    
    t1_count, t1_bins_count = np.histogram(throughputs1, bins=50)
    t1_pdf = t1_count / sum(t1_count)
    t1_cdf = np.cumsum(t1_pdf)
    t2_count, t2_bins_count = np.histogram(throughputs2, bins=50)
    t2_pdf = t2_count / sum(t2_count)
    t2_cdf = np.cumsum(t2_pdf)
    t3_count, t3_bins_count = np.histogram(throughputs3, bins=50)
    t3_pdf = t3_count / sum(t3_count)
    t3_cdf = np.cumsum(t3_pdf)

    t1_c = np.array([t1_bins_count[1:], t1_cdf]).T
    t1_df = pd.DataFrame(t1_c)
    t1_df.to_excel(excel_writer = dir_path + "/throughput_CDF_m1.xlsx")

    t2_c = np.array([t2_bins_count[1:], t2_cdf]).T
    t2_df = pd.DataFrame(t2_c)
    t2_df.to_excel(excel_writer = dir_path + "/throughput_CDF_m2.xlsx")

    t3_c = np.array([t3_bins_count[1:], t3_cdf]).T
    t3_df = pd.DataFrame(t3_c)
    t3_df.to_excel(excel_writer = dir_path + "/throughput_CDF_m3.xlsx")

    plt.title('Throughput CDF')
    plt.xlabel('Throughput (Mbps)')
    plt.ylabel('CDF')
    plt.plot(t1_bins_count[1:], t1_cdf, label="Baseline", color='black')
    plt.plot(t2_bins_count[1:], t2_cdf, label="Baseline+R", color='blue')
    plt.plot(t3_bins_count[1:], t3_cdf, label="Baseline+R+H", color='red')
    plt.legend()
    plt.savefig(dir_path + '/throughput_CDF.png', dpi=300)
    plt.clf()

    l1_count, l1_bins_count = np.histogram(losses1, bins=50)
    l1_pdf = l1_count / sum(l1_count)
    l1_cdf = np.cumsum(l1_pdf)
    l2_count, l2_bins_count = np.histogram(losses2, bins=50)
    l2_pdf = l2_count / sum(l2_count)
    l2_cdf = np.cumsum(l2_pdf)
    l3_count, l3_bins_count = np.histogram(losses3, bins=50)
    l3_pdf = l3_count / sum(l3_count)
    l3_cdf = np.cumsum(l3_pdf)

    l1_c = np.array([l1_bins_count[1:], l1_cdf]).T
    l1_df = pd.DataFrame(l1_c)
    l1_df.to_excel(excel_writer = dir_path + "/loss_CDF_m1.xlsx")

    l2_c = np.array([l2_bins_count[1:], l2_cdf]).T
    l2_df = pd.DataFrame(l2_c)
    l2_df.to_excel(excel_writer = dir_path + "/loss_CDF_m2.xlsx")
    
    l3_c = np.array([l3_bins_count[1:], l3_cdf]).T
    l3_df = pd.DataFrame(l3_c)
    l3_df.to_excel(excel_writer = dir_path + "/loss_CDF_m3.xlsx")

    plt.title('Loss CDF')
    plt.xlabel('Loss')
    plt.ylabel('CDF')
    plt.plot(l1_bins_count[1:], l1_cdf, label="Baseline", color='black')
    plt.plot(l2_bins_count[1:], l2_cdf, label="Baseline+R", color='blue')
    plt.plot(l3_bins_count[1:], l3_cdf, label="Baseline+R+H", color='red')
    plt.legend()
    plt.savefig(dir_path + '/loss_CDF.png', dpi=300)
    plt.clf()

    d1_count, d1_bins_count = np.histogram(rtts1, bins=50)
    d1_pdf = d1_count / sum(d1_count)
    d1_cdf = np.cumsum(d1_pdf)
    d2_count, d2_bins_count = np.histogram(rtts2, bins=50)
    d2_pdf = d2_count / sum(d2_count)
    d2_cdf = np.cumsum(d2_pdf)
    d3_count, d3_bins_count = np.histogram(rtts3, bins=50)
    d3_pdf = d3_count / sum(d3_count)
    d3_cdf = np.cumsum(d3_pdf)

    d1_c = np.array([d1_bins_count[1:], d1_cdf]).T
    d1_df = pd.DataFrame(d1_c)
    d1_df.to_excel(excel_writer = dir_path + "/rtt_CDF_m1.xlsx")

    d2_c = np.array([d2_bins_count[1:], d2_cdf]).T
    d2_df = pd.DataFrame(d2_c)
    d2_df.to_excel(excel_writer = dir_path + "/rtt_CDF_m2.xlsx")

    d3_c = np.array([d3_bins_count[1:], d3_cdf]).T
    d3_df = pd.DataFrame(d3_c)
    d3_df.to_excel(excel_writer = dir_path + "/rtt_CDF_m3.xlsx")

    plt.title('RTT CDF')
    plt.xlabel('RTT (ms)')
    plt.ylabel('CDF')
    plt.plot(d1_bins_count[1:], d1_cdf, label="Baseline", color='black')
    plt.plot(d2_bins_count[1:], d2_cdf, label="Baseline+R", color='blue')
    plt.plot(d3_bins_count[1:], d3_cdf, label="Baseline+R+H", color='red')
    plt.legend()
    plt.savefig(dir_path + '/rtt_CDF.png', dpi=300)
    plt.clf()
