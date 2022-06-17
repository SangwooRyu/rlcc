from multiprocessing import Process, freeze_support

from flask import Flask, request
from flask_restx import Api, Resource
from flask_cors import CORS

import argparse
import os
import time
import gym
import math
import copy
import numpy as np
import json
import ssl
import requests


import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import v_wrap, set_init, push_and_pull, record

from env_config import env_config

LONG_MAX = 9223372036854775807

env = env_config()
N_S = env.num_observation_type * env.history_size
N_A = len(env.action_space)
params = env.params.copy()


class A2C(nn.Module):
    def __init__(self): # s_dim for state dimension, a_dim for action dimension
        super(A2C, self).__init__()

        self.actor_net1 = nn.Linear(N_S, 128)
        self.actor_net2 = nn.Linear(128, N_A)
        self.critic_net1 = nn.Linear(N_S, 128)
        self.critic_net2 = nn.Linear(128, 1)

        set_init([self.actor_net1, self.actor_net2, self.critic_net1, self.critic_net2])
        self.distribution = torch.distributions.Categorical

        self.train()

    def forward(self, x):
        an1 = torch.tanh(self.actor_net1(x))
        logits = self.actor_net2(an1)
        cn1 = torch.tanh(self.critic_net1(x))
        values = self.critic_net2(cn1)
        return logits, values
    
    def choose_action(self, s):
        self.eval()
        logits, _ = self.forward(s)
        prob = F.softmax(logits, dim=1).data
        idx = torch.argmax(prob)
        return idx

        # m = self.distribution(prob)
        # return m.sample().numpy()[0]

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
CORS(app)
api = Api(app)

gnet = None
res_queue = None

all_data = {}
src_id = None
dst_id = None
config_set = False
start_signal = False

result_data = {}
data_clients = {}
clear_count = 0

def start_episode():
    url = 'http://141.223.181.205:9005/start'
    headers = {'Content-Type': 'application/json', 'charset': 'UTF-8', 'Accept': '*/*'}

    response = requests.get(url, headers=headers)
    print("response status: ", response.status_code)
    return

def end_episode():
    url = 'http://141.223.181.205:9005/end'
    headers = {'Content-Type': 'application/json', 'charset': 'UTF-8', 'Accept': '*/*'}

    response = requests.get(url, headers=headers)
    print("response status: ", response.status_code)
    return

@api.route('/start')
class Starter(Resource):
    def get(self):
        global start_signal
        start_episode()

        start_signal = True

        return {
            'result': True
        }

@api.route('/join')
class Joiner(Resource):
    def post(self):
        global src_id
        global dst_id
        global config_set

        data = request.json
        if data['name'] == 'master':
            src_id = data['pid']
            print('src_id set to ', src_id, ', from master')
        else:
            dst_id = data['pid']
            print('dst_id set to ', dst_id, ', from client')
        
        config_set = True

        return {
            'result': True
        }

@api.route('/predict')
class Trainer(Resource):
    def post(self):
        global all_data
        global result_data
        global src_id
        global dst_id
        global config_set

        cur_time = time.time()
        data = request.json
        whoami = list(data.keys())[0]
        plist = list(data[whoami].keys())
        dividedBW = (data[whoami]['Summary']['Available_BW'] / 1000000) / (len(plist) - 1) # in Mbps
        if data[whoami]['Summary']['Available_BW'] == LONG_MAX:
            dividedBW = 1.2 # Sufficient for VP9 in jitsi

        # if config is not set, send full resolution
        if not start_signal or not config_set or whoami == src_id:
            s = ''
            if not config_set:
                s += 'Config not set'
            if not start_signal:
                if s != '':
                    s += ' & '
                s += 'No start signal'
            if whoami == src_id:
                if s != '':
                    s += ' & '
                s += 'Not target'

            if s != '':
                print(s)

            dummy_obj = {}
            for p in plist:
                if p == "Summary":
                    continue
                dummy_obj[p] = 8
            return dummy_obj

        if whoami not in all_data:
            all_data[whoami] = {}

        if whoami not in result_data:
            result_data[whoami] = {}

        p = src_id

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

        fluctuation_penalty = np.sum(np.abs(np.array(all_data[whoami][p]['throughput']) - np.array(all_data[whoami][p]['prev_throughput'])))
        # params[2] * sum(all_data[whoami][p]['delay']) - \
        # params[2] * math.log10(abs(sum(all_data[whoami][p]['delay'])) + 1) - \
        # reward_qoe = params[0] * sum(all_data[whoami][p]['throughput']) - \
        #                 params[1] * sum(all_data[whoami][p]['packetLoss']) - \
        #                 params[2] * sum(all_data[whoami][p]['delay']) - \
        #                 params[3] * fluctuation_penalty

        thnp = np.array(all_data[whoami][p]['throughput'])
        plnp = np.array(all_data[whoami][p]['packetLoss'])
        dlnp = np.array(all_data[whoami][p]['delay'])
        bwnp = np.array(all_data[whoami][p]['bandwidth'])
        diffnp = np.clip(bwnp - thnp, None, 0.0)

        sum1 = np.sum(thnp) + np.sum(diffnp)
        sum2 = np.sum(plnp * bwnp)
        sum3 = np.sum(dlnp * bwnp)
        sum3 = math.log10(abs(sum3) + 1)
        sum4 = fluctuation_penalty

        reward_qoe = params[0] * sum1 - params[1] * sum2 - params[2] * sum3 - params[3] * sum4

        new_state = all_data[whoami][p]['packetLoss'] + all_data[whoami][p]['delay'] + all_data[whoami][p]['jitter'] + all_data[whoami][p]['bandwidth']
        new_state_ = np.array(new_state)

        result_data[whoami][p]['timestamp'].append(cur_time)
        result_data[whoami][p]['delay'].append(all_data[whoami][p]['delay'][0])
        result_data[whoami][p]['bandwidth'].append(all_data[whoami][p]['bandwidth'][0])
        result_data[whoami][p]['throughput'].append(all_data[whoami][p]['throughput'][0])
        result_data[whoami][p]['jitter'].append(all_data[whoami][p]['jitter'][0])
        result_data[whoami][p]['packetLoss'].append(all_data[whoami][p]['packetLoss'][0])
        result_data[whoami][p]['QoE'].append(reward_qoe)

        next_action_idx = int(gnet.choose_action(v_wrap(new_state_[None, :]))) # train(self, new_state, qoe, failure)
        next_action = env.layerType[next_action_idx]      
        while next_action_idx > 0:
            if str(next_action) in data[whoami][p]["layers"]:
                break
            else:
                next_action_idx -= 1
                next_action = env.layerType[next_action_idx]
        return_obj[p] = next_action_idx
        result_data[whoami][p]['selectedLayerIndex'].append(next_action_idx) 

        return return_obj

@api.route('/collect')
class Collector(Resource):
    def post(self):
        data = request.json
        whoami = data['whoami']
        if not start_signal or not config_set or whoami == src_id:
            return {
                'result': False
            }
        if not whoami in data_clients:
            data_clients[whoami] = []
        temp_obj = {}
        temp_obj['timestamp'] = data['timestamp']
        temp_obj['stats'] = data['stats']
        data_clients[whoami].append(temp_obj)

        return {
            'result': True
        }

@api.route('/clear/<string:id>')
class Cleaner(Resource):
    def get(self, id):
        global clear_count
        leaved_id = id
        clear_count += 1

        return {
            'result': True
        }

@api.route('/terminate/<string:prefix>')
class Saver(Resource):
    def get(self, prefix):
        if not prefix:
            return {
                'result': False
            }
        
        timestr = time.strftime("%Y%m%d-%H%M%S")
        # prefix: 3s_original_d

        json_obj = json.dumps(result_data)
        json_obj2 = json.dumps(data_clients)

        resfile = open('./result/result_server_' + prefix + '.json', "w")
        resfile.write(json_obj)
        resfile.close()

        resfile2 = open('./result/result_client_' + prefix + '.json', "w")
        resfile2.write(json_obj2)
        resfile2.close()
        
        return {
            'result': True,
            'clear_count': clear_count
        }

@api.route('/trace_finish')
class TraceManager(Resource):
    def get(self):
        global start_signal
        start_signal=False

        return {
            'result': True
        }

@api.route('/hello')
class Hello(Resource):
    def get(self):
        return {
            'hello': 'world',
        }

if __name__ == "__main__":
    freeze_support()
    torch.manual_seed(2022)

    gnet = A2C()
    gnet.share_memory()

    gnet.load_state_dict(torch.load(args.model))

    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS)
    ssl_context.load_cert_chain(certfile='./cert/cert.crt', keyfile='./cert/cert.key')

    app.run(debug=True, host='0.0.0.0', port=9005, ssl_context=ssl_context)