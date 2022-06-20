import matplotlib.pyplot as plt
import argparse
import numpy as np


parser = argparse.ArgumentParser(description='RL QoE Visualizer')
parser.add_argument('--filename',
                    help='load qoe file')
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
        target_filename = 'result/qoe/qoe_' + filelist[i] + '.txt'

        print('Processing ', target_filename, '...')

        plt.title('Training Curve')
        plt.xlabel('Epoch')
        plt.ylabel('Reward')

        qoe_list = []

        qoe_list_file = open(target_filename, "r")
        qoe_value_str_list = qoe_list_file.readlines()

        for qoe_value_str in qoe_value_str_list:
            qoe_value = float(qoe_value_str)
            qoe_list.append(qoe_value)

        x = range(0, len(qoe_list))
        plt.plot(x, qoe_list, label="Actual Reward", color='blue')

        np_x = np.array(x)
        np_qoe = np.array(qoe_list)
        np_x = moving_average(np_x, 1000)
        np_qoe = moving_average(np_qoe, 1000)
        
        plt.plot(np_x, np_qoe, label="Moving Average", color='red')

        plt.legend()
        plt.savefig('result_fig/qoe_' + filelist[i] +'.png', dpi=300)
        plt.clf()
    
    print('Done')