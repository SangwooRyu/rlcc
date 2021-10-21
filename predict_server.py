from multiprocessing import Process, freeze_support

from flask import Flask, request
from flask_restx import Api, Resource

import argparse
import os
import time
import gym
import math
import copy
import numpy as np
import customEnv # package that has custom environment
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import v_wrap, set_init, push_and_pull, record

LONG_MAX = 9223372036854775807

env = gym.make('gymEnv:confEnv-v0') # the registered custom environment with gym
N_S = env.observation_space.shape[0]
N_A = env.action_space.n
params = env.params.copy()

class A3C(nn.Module):
    def __init__(self, s_dim, a_dim):
        super(A3C, self).__init__()
        self.s_dim = s_dim
        self.a_dim = a_dim
        self.pi1 = nn.Linear(s_dim, 128)
        self.pi2 = nn.Linear(128, a_dim)
        self.v1 = nn.Linear(s_dim, 128)
        self.v2 = nn.Linear(128, 1)
        set_init([self.pi1, self.pi2, self.v1, self.v2])
        self.distribution = torch.distributions.Categorical

    def forward(self, x):
        pi1 = torch.tanh(self.pi1(x))
        logits = self.pi2(pi1)
        v1 = torch.tanh(self.v1(x))
        values = self.v2(v1)
        return logits, values

    def choose_action(self, s):
        self.eval()
        logits, _ = self.forward(s)
        prob = F.softmax(logits, dim=1).data
        m = self.distribution(prob)
        return m.sample().numpy()[0]

    def loss_func(self, s, a, v_t):
        self.train()
        logits, values = self.forward(s)
        td = v_t - values
        c_loss = td.pow(2)
        
        probs = F.softmax(logits, dim=1)
        m = self.distribution(probs)
        exp_v = m.log_prob(a) * td.detach().squeeze()
        a_loss = -exp_v
        total_loss = (c_loss + a_loss).mean()
        return total_loss


parser = argparse.ArgumentParser(description='RL Predict Server')
parser.add_argument('--model',
                    help='load model')
args = parser.parse_args()

app = Flask(__name__)
api = Api(app)

gnet = None
res_queue = None

all_data = {}
result_data = {}

@api.route('/predict')
class Predicter(Resource):
    def post(self):
        cur_time = time.time()
        data = request.json
        whoami = list(data.keys())[0]
        plist = list(data[whoami].keys())
        dividedBW = (data[whoami]['Summary']['Available_BW'] / 1000000) / (len(plist) - 1) # in Mbps
        if data[whoami]['Summary']['Available_BW'] == LONG_MAX:
            dividedBW = 5.0

        if whoami not in all_data:
            all_data[whoami] = {}

        if whoami not in result_data:
            result_data[whoami] = {}

        for p in plist:
            if p == "Summary":
                continue
            if p not in all_data[whoami]:
                all_data[whoami][p] = {}
                all_data[whoami][p]['delay'] = [0.0, 0.0, 0.0, 0.0, 0.0] # queue, 0번이 head
                all_data[whoami][p]['bandwidth'] = [0.0, 0.0, 0.0, 0.0, 0.0]
                all_data[whoami][p]['throughput'] = [0.0, 0.0, 0.0, 0.0, 0.0]
                all_data[whoami][p]['jitter'] = [0.0, 0.0, 0.0, 0.0, 0.0]
                all_data[whoami][p]['packetLoss'] = [0.0, 0.0, 0.0, 0.0, 0.0]
            
            if p not in result_data[whoami]:
                result_data[whoami][p] = {}
                result_data[whoami][p]['timestamp'] = []
                result_data[whoami][p]['delay'] = []
                result_data[whoami][p]['bandwidth'] = []
                result_data[whoami][p]['throughput'] = []
                result_data[whoami][p]['jitter'] = []
                result_data[whoami][p]['packetLoss'] = []
                result_data[whoami][p]['QoE'] = []
                result_data[whoami][p]['selectedLayerIndex'] = []
            
            all_data[whoami][p]['delay'].insert(0, data[whoami][p]['round_trip_time_ms'])
            all_data[whoami][p]['delay'].pop()
            all_data[whoami][p]['bandwidth'].insert(0, dividedBW)
            all_data[whoami][p]['bandwidth'].pop()
            all_data[whoami][p]['prev_throughput'] = copy.deepcopy(all_data[whoami][p]['throughput'])
            target_idx = 0
            if 'Allocations' in data[whoami][p]:
                if 'target' in data[whoami][p]['Allocations']:
                    target_idx = data[whoami][p]['Allocations']['target']['target_quality'] 

            if 'layers' in data[whoami][p]:
                while target_idx > 0:
                    if str(target_idx) in data[whoami][p]["layers"]:
                        break
                    else:
                        target_idx -= 1
                if str(target_idx) in data[whoami][p]['layers']:
                    all_data[whoami][p]['throughput'].insert(0,  data[whoami][p]['layers'][str(target_idx)]['bitrate'] / 1000000)
                else:
                    all_data[whoami][p]['throughput'].insert(0, 0.0)
            else:
                all_data[whoami][p]['throughput'].insert(0, 0.0)
            # all_data[whoami][p]['throughput'].insert(0,  data[whoami][p]['layers'][str(target_idx)]['bitrate'] / 1000000)
            all_data[whoami][p]['throughput'].pop()          
            all_data[whoami][p]['jitter'].insert(0, data[whoami][p]['jitter_ms'])
            all_data[whoami][p]['jitter'].pop()                   
            all_data[whoami][p]['packetLoss'].insert(0, 0 if data[whoami][p]['pkt_received'] == 0 else (data[whoami][p]['pkt_lost'] / (data[whoami][p]['pkt_received'] + data[whoami][p]['pkt_lost'])))
            all_data[whoami][p]['packetLoss'].pop()


        return_obj = {}
        for p in plist:
            if p == "Summary":
                continue
            fluctuation_penalty = np.sum(np.abs(np.array(all_data[whoami][p]['throughput']) - np.array(all_data[whoami][p]['prev_throughput'])))
            reward_qoe = params[0] * sum(all_data[whoami][p]['throughput']) - \
                            params[1] * sum(all_data[whoami][p]['packetLoss']) - \
                            params[2] * math.log10(abs(sum(all_data[whoami][p]['delay'])) + 1) - \
                            params[3] * fluctuation_penalty

            new_state = all_data[whoami][p]['packetLoss'] + all_data[whoami][p]['delay'] + all_data[whoami][p]['jitter'] + all_data[whoami][p]['bandwidth']
            # new_state = all_data[whoami][p]['packetLoss'] + all_data[whoami][p]['delay'] + all_data[whoami][p]['jitter']
            new_state_ = np.array(new_state)

            result_data[whoami][p]['timestamp'].append(cur_time)
            result_data[whoami][p]['delay'].append(all_data[whoami][p]['delay'][0])
            result_data[whoami][p]['bandwidth'].append(all_data[whoami][p]['bandwidth'][0])
            result_data[whoami][p]['throughput'].append(all_data[whoami][p]['throughput'][0])
            result_data[whoami][p]['jitter'].append(all_data[whoami][p]['jitter'][0])
            result_data[whoami][p]['packetLoss'].append(all_data[whoami][p]['packetLoss'][0])
            result_data[whoami][p]['QoE'].append(reward_qoe)

            next_action_idx = int(gnet.choose_action(v_wrap(new_state_[None, :])))
            next_action = env.layerType[next_action_idx]
            while next_action_idx > 0:
                if str(next_action) in data[whoami][p]["layers"]:
                    break
                else:
                    next_action_idx -= 1
                    next_action = env.layerType[next_action_idx]
            return_obj[p] = next_action_idx       
            # result_data[whoami][p]['selectedLayerIndex'].append(next_action_idx) 

        return return_obj


@api.route('/terminate')
class Saver(Resource):
    def get(self):
        timestr = time.strftime("%Y%m%d-%H%M%S")

        json_obj = json.dumps(result_data)

        resfile = open('./result/result_' + timestr + '.json', "w")
        resfile.write(json_obj)
        resfile.close()
        
        return {
            'result': 1
        }

if __name__ == "__main__":
    freeze_support()

    gnet = A3C(N_S, N_A)
    gnet.share_memory()

    gnet.load_state_dict(torch.load(args.model))

    app.run(debug=True, host='0.0.0.0', port=9005)