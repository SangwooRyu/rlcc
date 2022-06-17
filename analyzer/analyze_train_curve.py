import argparse
import math
import numpy as np

parser = argparse.ArgumentParser(description='RL QoE Visualizer')
args = parser.parse_args()

# filelist = [
#     '20220607-193719',
#     '20220610-001115',
#     '20220610-092545',
#     '20220610-152926',
#     '20220610-222942',
#     '20220611-041238',
#     '20220611-102743',
#     '20220611-170357',
#     '20220611-231341',
#     '20220612-224030',
#     '20220614-004402',
#     '20220614-144500',
#     '20220615-002053',
#     '20220615-120951'
# ]
filelist = [
    '20220607-193719',
    '20220614-144500',
    '20220615-120951'
]

def moving_average(x, w):
    return np.convolve(x, np.ones(w), 'valid') / w

if __name__ == "__main__":
    for i in range(0, len(filelist)):
        # target_filename = args.filename
        target_filename = 'result/qoe_' + filelist[i] + '.txt'

        print('Processing ', target_filename, '...')

        qoe_list = []

        qoe_list_file = open(target_filename, "r")
        qoe_value_str_list = qoe_list_file.readlines()

        for qoe_value_str in qoe_value_str_list:
            qoe_value = float(qoe_value_str)
            qoe_list.append(qoe_value)

        x = range(0, len(qoe_list))
        np_x = np.array(x)
        np_qoe = np.array(qoe_list)
        np_x = moving_average(np_x, 1000)
        np_qoe = moving_average(np_qoe, 1000)

        start_ep = math.ceil(np_x[0])
        end_ep = math.floor(np_x[len(np_x) - 1])

        avg_val = []
        origin_val = []
        diff = []
        max_diff = -1

        for i in range(0, len(np_x) - 1):
            origin_val.append(qoe_list[start_ep + i])
            avg_val.append((np_qoe[i] + np_qoe[i + 1]) / 2)
            diff.append(abs(origin_val[i] - avg_val[i]))
            if diff[i] > max_diff:
                max_diff = diff[i]
        
        avg_diff = np.average(np.array(diff))

        print('Maximum difference: ', max_diff)
        print('Average difference: ', avg_diff)

    
    print('Done')