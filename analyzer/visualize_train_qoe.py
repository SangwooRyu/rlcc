import matplotlib.pyplot as plt
import argparse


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
#     '20220614-144500'
# ]
filelist = [
    
]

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
        plt.plot(x, qoe_list)
        plt.savefig('result_fig/qoe_' + filelist[i] +'.png', dpi=300)
        plt.clf()
    
    print('Done')