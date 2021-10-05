import argparse
import copy
import os
import warnings
import time
import json
import numpy as np

import matplotlib.pyplot as plt
    
parser = argparse.ArgumentParser(description='RL Result Summarizer')
parser.add_argument('--json',
                    help='json file')
args = parser.parse_args()

if __name__ == "__main__":
    data_path = args.json
    obj = {}

    data_arr = []
    with open(data_path, "r") as data_json:
        obj = json.load(data_json)

    qoe_per_participant = {}

    for p in obj:
        if p not in qoe_per_participant:
            qoe_per_participant[p] = {}
        for p2 in obj[p]:
            qoe_per_participant[p][p2] = obj[p][p2]['QoE']

    all_qoe = []

    for p in qoe_per_participant:
        for p2 in qoe_per_participant[p]:
            temp_arr = np.array(qoe_per_participant[p][p2])
            temp_avg = np.mean(temp_arr)
            all_qoe.append(temp_avg)
            print(f'Participant {p} - Particiant {p2} Connection: Average QoE is {temp_avg}')

    print(f'Overall Average QoE is {np.mean(np.array(all_qoe))}')
    
    timestr = time.strftime("%Y%m%d-%H%M%S")
    dir_path  ='./result/fig_' + timestr
    os.mkdir(dir_path)
    for p in obj:
        for p2 in obj[p]:
            x = obj[p][p2]['timestamp']
            y1 = obj[p][p2]['QoE']
            y2 = obj[p][p2]['bandwidth']
            y3 = obj[p][p2]['throughput']
            plt.plot(x, y1, label="QoE")
            plt.legend()
            plt.savefig(dir_path + '/qoe_' + p + '-' + p2 + '.png', dpi=300)
            plt.clf()
            
            plt.plot(x, y2, label="bandwidth")
            plt.plot(x, y3, label="throughput")
            plt.legend()
            plt.savefig(dir_path + '/throughput_' + p + '-' + p2 + '.png', dpi=300)
            plt.clf()
    
    