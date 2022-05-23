import argparse
import copy
import os
import warnings
import time
import json
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description='Client Result Summarizer')
parser.add_argument('--num_prefix',
                    help='num prefix of result file')
parser.add_argument('--network_prefix',
                    help='network prefix of result file')
args = parser.parse_args()


if __name__ == "__main__":
    num_prefix = args.num_prefix
    network_prefix = args.network_prefix
    original_prefix = num_prefix + '_original_' + network_prefix
    rl_prefix = num_prefix + '_rl_' + network_prefix
    data_path_1 = './result/result_client_' + original_prefix + '.json'
    data_path_2 = './result/result_client_' + rl_prefix + '.json'

    obj1 = {}
    obj2 = {}

    with open(data_path_1, "r") as data_json:
        obj1 = json.load(data_json)

    with open(data_path_2, "r") as data_json:
        obj2 = json.load(data_json)
    
    timestamps1 = {}
    packetsTotal1 = {}
    packetsLost1 = {}

    timestamps2 = {}
    packetsTotal2 = {}
    packetsLost2 = {}

    for p in obj1: # user
        if p not in timestamps1:
            timestamps1[p] = {}
        if p not in packetsTotal1:
            packetsTotal1[p] = {}
        if p not in packetsLost1:
            packetsLost1[p] = {}
        
        for e in obj1[p]:
            if len(e['stats']) == 1 and p in e['stats']:
                continue

            for p2 in e['stats']:
                if p == p2:
                    continue

                displayName =  e['stats'][p2]['displayName']
                if displayName not in timestamps1[p]:
                    timestamps1[p][displayName] = []
                if displayName not in packetsTotal1[p]:
                    packetsTotal1[p][displayName] = []
                if displayName not in packetsLost1[p]:
                    packetsLost1[p][displayName] = []

                if 'loss' in e['stats'][p2]['all'] and 'packetsTotal' in e['stats'][p2]['all']['loss'] and 'packetsLost' in e['stats'][p2]['all']['loss']:
                    loss = e['stats'][p2]['all']['loss']
                    timestamps1[p][displayName].append(e['timestamp'])
                    packetsTotal1[p][displayName].append(loss['packetsTotal'])
                    packetsLost1[p][displayName].append(loss['packetsLost'])


    for p in obj2: # user
        if p not in timestamps2:
            timestamps2[p] = {}
        if p not in packetsTotal2:
            packetsTotal2[p] = {}
        if p not in packetsLost2:
            packetsLost2[p] = {}
        
        for e in obj2[p]:
            if len(e['stats']) == 1 and p in e['stats']:
                continue

            for p2 in e['stats']:
                if p == p2:
                    continue

                displayName =  e['stats'][p2]['displayName']
                if displayName not in timestamps2[p]:
                    timestamps2[p][displayName] = []
                if displayName not in packetsTotal2[p]:
                    packetsTotal2[p][displayName] = []
                if displayName not in packetsLost2[p]:
                    packetsLost2[p][displayName] = []

                if 'loss' in e['stats'][p2]['all'] and 'packetsTotal' in e['stats'][p2]['all']['loss'] and 'packetsLost' in e['stats'][p2]['all']['loss']:
                    loss = e['stats'][p2]['all']['loss']
                    timestamps2[p][displayName].append(e['timestamp'])
                    packetsTotal2[p][displayName].append(loss['packetsTotal'])
                    packetsLost2[p][displayName].append(loss['packetsLost'])

    t_all1 = []
    l_all1 = []

    t_all2 = []
    l_all2 = []


    for p in timestamps1:
        for p2 in timestamps1[p]:
            t_arr = packetsTotal1[p][p2]
            l_arr = packetsLost1[p][p2]

            t_all1 += t_arr
            l_all1 += l_arr

    for p in timestamps2:
        for p2 in timestamps2[p]:
            t_arr = packetsTotal2[p][p2]
            l_arr = packetsLost2[p][p2]

            t_all2 += t_arr
            l_all2 += l_arr

    np_packetsTotal_all1 = np.array(t_all1)
    np_packetsLost_all1 = np.array(l_all1)
    np_packetsTotal_all2 = np.array(t_all2)
    np_packetsLost_all2 = np.array(l_all2)

    print("Summary - Overall Loss")
    print("- Original Algorithm")
    print(f"-- PacketsTotal: {np.sum(np_packetsTotal_all1)}")
    print(f"-- PacketsLost: {np.sum(np_packetsLost_all1)}")
    print(f"-- Packet Loss Rate: {100 * np.sum(np_packetsLost_all1) / np.sum(np_packetsTotal_all1)}")
    print("- RL Algorithm")
    print(f"-- PacketsTotal: {np.sum(np_packetsTotal_all2)}")
    print(f"-- PacketsLost: {np.sum(np_packetsLost_all2)}")
    print(f"-- Packet Loss Rate: {100 * np.sum(np_packetsLost_all2) / np.sum(np_packetsTotal_all2)}")
    print("")
    print("Summary - Average Loss")
    print("- Original Algorithm")
    print(f"-- Packet Loss Rate: {100 * np.mean(np.divide(np_packetsLost_all1, np_packetsTotal_all1))}")
    print("- RL Algorithm")
    print(f"-- Packet Loss Rate: {100 * np.mean(np.divide(np_packetsLost_all2, np_packetsTotal_all2))}")
