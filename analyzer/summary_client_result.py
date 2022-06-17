import argparse
import copy
import os
import warnings
import time
import json
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

parser = argparse.ArgumentParser(description='Client Result Summarizer')
parser.add_argument('--m1',
                    help='m1 result file')
parser.add_argument('--m2',
                    help='m2 result file')
parser.add_argument('--m3',
                    help='m3 result file')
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
    
    timestamps1 = {}
    framerates1 = {}
    resolutions1 = {}

    timestamps2 = {}
    framerates2 = {}
    resolutions2 = {}

    timestamps3 = {}
    framerates3 = {}
    resolutions3 = {}

    for p in obj1: # user
        if p not in timestamps1:
            timestamps1[p] = {}
        if p not in framerates1:
            framerates1[p] = {}
        if p not in resolutions1:
            resolutions1[p] = {}
        
        for e in obj1[p]:
            if len(e['stats']) == 1 and p in e['stats']:
                continue

            for p2 in e['stats']:
                if p == p2:
                    continue

                displayName =  e['stats'][p2]['displayName']
                if displayName not in timestamps1[p]:
                    timestamps1[p][displayName] = []
                if displayName not in framerates1[p]:
                    framerates1[p][displayName] = []
                if displayName not in resolutions1[p]:
                    resolutions1[p][displayName] = []

                if 'framerate' in e['stats'][p2]['all'] and 'resolution' in e['stats'][p2]['all'] and 'height' in e['stats'][p2]['all']['resolution']:
                    framerate = e['stats'][p2]['all']['framerate']
                    resolution = e['stats'][p2]['all']['resolution']['height']
                    timestamps1[p][displayName].append(e['timestamp'])
                    framerates1[p][displayName].append(framerate)
                    resolutions1[p][displayName].append(resolution)


    for p in obj2: # user
        if p not in timestamps2:
            timestamps2[p] = {}
        if p not in framerates2:
            framerates2[p] = {}
        if p not in resolutions2:
            resolutions2[p] = {}
        
        for e in obj2[p]:
            if len(e['stats']) == 1 and p in e['stats']:
                continue

            for p2 in e['stats']:
                if p == p2:
                    continue

                displayName =  e['stats'][p2]['displayName']
                if displayName not in timestamps2[p]:
                    timestamps2[p][displayName] = []
                if displayName not in framerates2[p]:
                    framerates2[p][displayName] = []
                if displayName not in resolutions2[p]:
                    resolutions2[p][displayName] = []

                if 'framerate' in e['stats'][p2]['all'] and 'resolution' in e['stats'][p2]['all'] and 'height' in e['stats'][p2]['all']['resolution']:
                    framerate = e['stats'][p2]['all']['framerate']
                    resolution = e['stats'][p2]['all']['resolution']['height']
                    timestamps2[p][displayName].append(e['timestamp'])
                    framerates2[p][displayName].append(framerate)
                    resolutions2[p][displayName].append(resolution)

    for p in obj3: # user
        if p not in timestamps3:
            timestamps3[p] = {}
        if p not in framerates3:
            framerates3[p] = {}
        if p not in resolutions3:
            resolutions3[p] = {}
        
        for e in obj3[p]:
            if len(e['stats']) == 1 and p in e['stats']:
                continue

            for p2 in e['stats']:
                if p == p2:
                    continue

                displayName =  e['stats'][p2]['displayName']
                if displayName not in timestamps3[p]:
                    timestamps3[p][displayName] = []
                if displayName not in framerates3[p]:
                    framerates3[p][displayName] = []
                if displayName not in resolutions3[p]:
                    resolutions3[p][displayName] = []

                if 'framerate' in e['stats'][p2]['all'] and 'resolution' in e['stats'][p2]['all'] and 'height' in e['stats'][p2]['all']['resolution']:
                    framerate = e['stats'][p2]['all']['framerate']
                    resolution = e['stats'][p2]['all']['resolution']['height']
                    timestamps3[p][displayName].append(e['timestamp'])
                    framerates3[p][displayName].append(framerate)
                    resolutions3[p][displayName].append(resolution)

    for p in timestamps1:
        for p2 in timestamps1[p]:
            t_arr = timestamps1[p][p2]
            np_t_arr = np.array(t_arr)
            np_t_arr -= t_arr[0]
            f_arr = framerates1[p][p2]
            plt.plot(np_t_arr, f_arr, label=p2)
        plt.legend()
        plt.savefig('./result/client/m1_framerate_in_' + p + '.png', dpi=300)
        plt.clf()

        for p2 in timestamps1[p]:
            t_arr = timestamps1[p][p2]
            np_t_arr = np.array(t_arr)
            np_t_arr -= t_arr[0]
            r_arr = resolutions1[p][p2]
            plt.plot(np_t_arr, r_arr, label=p2)
        plt.legend()
        plt.savefig('./result/client/m1_resolution_in_' + p + '.png', dpi=300)
        plt.clf()

    for p in timestamps2:
        for p2 in timestamps2[p]:
            t_arr = timestamps2[p][p2]
            np_t_arr = np.array(t_arr)
            np_t_arr -= t_arr[0]
            f_arr = framerates2[p][p2]
            plt.plot(np_t_arr, f_arr, label=p2)
        plt.legend()
        plt.savefig('./result/client/m2_framerate_in_' + p + '.png', dpi=300)
        plt.clf()

        for p2 in timestamps2[p]:
            t_arr = timestamps2[p][p2]
            np_t_arr = np.array(t_arr)
            np_t_arr -= t_arr[0]
            r_arr = resolutions2[p][p2]
            plt.plot(np_t_arr, r_arr, label=p2)
        plt.legend()
        plt.savefig('./result/client/m2_resolution_in_' + p + '.png', dpi=300)
        plt.clf()

    for p in timestamps3:
        for p2 in timestamps3[p]:
            t_arr = timestamps3[p][p2]
            np_t_arr = np.array(t_arr)
            np_t_arr -= t_arr[0]
            f_arr = framerates3[p][p2]
            plt.plot(np_t_arr, f_arr, label=p2)
        plt.legend()
        plt.savefig('./result/client/m3_framerate_in_' + p + '.png', dpi=300)
        plt.clf()

        for p2 in timestamps3[p]:
            t_arr = timestamps3[p][p2]
            np_t_arr = np.array(t_arr)
            np_t_arr -= t_arr[0]
            r_arr = resolutions3[p][p2]
            plt.plot(np_t_arr, r_arr, label=p2)
        plt.legend()
        plt.savefig('./result/client/m3_resolution_in_' + p + '.png', dpi=300)
        plt.clf()

    f_all1 = []
    r_all1 = []

    f_all2 = []
    r_all2 = []

    f_all3 = []
    r_all3 = []

    for p in timestamps1:
        for p2 in timestamps1[p]:
            f_arr = framerates1[p][p2]
            r_arr = resolutions1[p][p2]

            f_all1 += f_arr
            r_all1 += r_arr

    for p in timestamps2:
        for p2 in timestamps2[p]:
            f_arr = framerates2[p][p2]
            r_arr = resolutions2[p][p2]

            f_all2 += f_arr
            r_all2 += r_arr

    for p in timestamps3:
        for p2 in timestamps3[p]:
            f_arr = framerates3[p][p2]
            r_arr = resolutions3[p][p2]

            f_all3 += f_arr
            r_all3 += r_arr

    np_f_all1 = np.array(f_all1)
    np_r_all1 = np.array(r_all1)
    np_f_all2 = np.array(f_all2)
    np_r_all2 = np.array(r_all2)
    np_f_all3 = np.array(f_all3)
    np_r_all3 = np.array(r_all3)
        

    print("Summary")
    print("- M1")
    print(f"-- Average FrameRate: {np.mean(np_f_all1)}")
    print(f"-- Average Height: {np.mean(np_r_all1)}")
    print("- M2")
    print(f"-- Average FrameRate: {np.mean(np_f_all2)}")
    print(f"-- Average Height: {np.mean(np_r_all2)}")
    print("- M2")
    print(f"-- Average FrameRate: {np.mean(np_f_all3)}")
    print(f"-- Average Height: {np.mean(np_r_all3)}")