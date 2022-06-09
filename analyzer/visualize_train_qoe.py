import matplotlib.pyplot as plt
import argparse


parser = argparse.ArgumentParser(description='RL QoE Visualizer')
parser.add_argument('--filename',
                    help='load existing model')
args = parser.parse_args()

if __name__ == "__main__":
    target_filename = args.filename

    qoe_list = []

    qoe_list_file = open(target_filename, "r")
    qoe_value_str_list = qoe_list_file.readlines()

    for qoe_value_str in qoe_value_str_list:
        qoe_value = float(qoe_value_str)
        qoe_list.append(qoe_value)

    x = range(0, len(qoe_list))
    plt.plot(x, qoe_list)
    plt.savefig('../result/qoe.png', dpi=300)
    
    print('Done')