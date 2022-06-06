from multiprocessing import freeze_support

from flask import Flask, request
from flask_restx import Api, Resource
from flask_cors import CORS

import argparse
import os
import time
import copy
import math
import numpy as np
import ssl
import requests
import json

import torch
import torch.nn as nn
from utils import v_wrap, set_init, push_and_pull, record
import torch.nn.functional as F
import torch.optim as optim
import torch.multiprocessing as mp
from torch.autograd import Variable

from env_config import env_config

os.environ["OMP_NUM_THREADS"] = "1"
UPDATE_ITER = 5 # Here this is batch size
MAX_EP_LEN = 100
GAMMA = 0.9
LONG_MAX = 9223372036854775807

env = env_config()
N_S = env.num_observation_type * env.history_size
N_A = len(env.action_space)
params = env.params.copy()

### RL Model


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

class A2CAgent(mp.Process):
    def __init__(self, gnet, ep_num, overall_r, res_queue, overall_r_best):
        super(A2CAgent, self).__init__()
        self.name = 'A2CAgent'
        self.ep_num = ep_num
        self.overall_r = overall_r
        self.res_queue = res_queue
        self.overall_r_best = overall_r_best

        self.model = gnet
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)
        self.model.train()

        self.curr_s = env.initial_state.copy()
        self.step_num = 1
        self.buffer_a = []
        self.buffer_s = []
        self.buffer_r = []

        self.ep_r = 0.
        self.ep_len = 0
        self.prev_action = np.int64(0)

    def clean(self):
        self.curr_s = env.initial_state.copy()
        self.step_num = 1
        self.buffer_a = []
        self.buffer_s = []
        self.buffer_r = []
        self.ep_r = 0.
        self.ep_len = 0
        self.prev_action = np.int64(0)

    def run(self):
        print(f'Running {self.name}')

    def train(self, new_state, qoe, failure, ep_fin):
        done = False

        if failure:
            qoe = -500
            done = True
        
        if ep_fin or self.ep_len > MAX_EP_LEN:
            qoe = 500
            done = True

        self.ep_r += qoe

        self.buffer_a.append(self.prev_action)
        self.buffer_s.append(new_state)
        self.buffer_r.append(qoe)

        if self.step_num % UPDATE_ITER == 0 or done:
            push_and_pull(self.optimizer, self.model, done, new_state, self.buffer_s, self.buffer_a, self.buffer_r, GAMMA)
            self.buffer_s, self.buffer_a, self.buffer_r = [], [], []
            
            if done:
                record(self.ep_num, self.overall_r, self.ep_r, self.res_queue, self.overall_r_best, self.model)
                self.curr_s = env.initial_state.copy()
                self.ep_r = 0.
                self.ep_len = 0

        self.curr_s = new_state
        self.step_num += 1
        self.ep_len += 1

        predicted_action = self.model.choose_action(v_wrap(new_state[None, :]))
        self.prev_action = predicted_action
        
        return predicted_action
            

### Global variables
parser = argparse.ArgumentParser(description='RL Server')
parser.add_argument('--pretrained',
                    help='load existing model')
args = parser.parse_args()

app = Flask(__name__)
CORS(app)
api = Api(app)

gnet = None
agent = None
res_queue = None

all_data = {}
tracelist = None
trace_idx = -1
tracelist_len = -1
trace_finished = False
overall_ep_num = 0
src_id = None
dst_id = None
config_set = False

def start_episode(episode_name):
    url = 'http://141.223.181.211:9005/start'
    headers = {'Content-Type': 'application/json', 'charset': 'UTF-8', 'Accept': '*/*'}
    body = {
        'filename': episode_name
    }
    response = requests.post(url, headers=headers, data=json.dumps(body))
    print("response status: ", response.status_code)
    return

def end_episode():
    url = 'http://141.223.181.211:9005/end'
    headers = {'Content-Type': 'application/json', 'charset': 'UTF-8', 'Accept': '*/*'}

    response = requests.get(url, headers=headers)
    print("response status: ", response.status_code)
    return


@api.route('/start')
class Starter(Resource):
    def get(self):
        global trace_idx
        global config_set
        trace_idx = 0
        start_episode(tracelist[trace_idx])

        config_set = True

        return {
            'result': True
        }

@api.route('/join')
class Joiner(Resource):
    def post(self):
        global src_id
        global dst_id
        global trace_idx
        global trace_finished
        global config_set

        data = request.json
        if data['name'] == 'master':
            src_id = data['pid']
            print('src_id set to ', src_id, ', from master')
        else:
            dst_id = data['pid']
            print('dst_id set to ', dst_id, ', from client')

        if trace_idx > 0:
            config_set = True

        return {
            'result': True
        }

@api.route('/tc_finish')
class TCReceiver(Resource):
    def get(self):
        global trace_idx
        global trace_finished
        trace_finished = True
        print('Trace ', tracelist[trace_idx], ' finished!')

        return {
            'result': True
        }

@api.route('/predict')
class Trainer(Resource):
    def post(self):
        global all_data
        global src_id
        global dst_id
        global trace_idx
        global trace_finished
        global config_set

        data = request.json
        whoami = list(data.keys())[0]
        plist = list(data[whoami].keys())
        dividedBW = (data[whoami]['Summary']['Available_BW'] / 1000000) / (len(plist) - 1) # in Mbps
        if data[whoami]['Summary']['Available_BW'] == LONG_MAX:
            dividedBW = 5.0

        # if config is not set, send full resolution
        if not config_set or whoami == dst_id:
            if not config_set and whoami == dst_id:
                print('Config not set and not target')
            elif not config_set:
                print('Config not set')
            else:
                print('Not target')
            dummy_obj = {}
            for p in plist:
                if p == "Summary":
                    continue
                dummy_obj[p] = 8
            return dummy_obj

        if whoami not in all_data:
            all_data[whoami] = {}

        p = dst_id

        if p not in all_data[whoami]:
            all_data[whoami][p] = {}
            all_data[whoami][p]['delay'] = [0.0, 0.0, 0.0, 0.0, 0.0] # queue, 0번이 head
            all_data[whoami][p]['bandwidth'] = [0.0, 0.0, 0.0, 0.0, 0.0]
            all_data[whoami][p]['throughput'] = [0.0, 0.0, 0.0, 0.0, 0.0]
            all_data[whoami][p]['jitter'] = [0.0, 0.0, 0.0, 0.0, 0.0]
            all_data[whoami][p]['packetLoss'] = [0.0, 0.0, 0.0, 0.0, 0.0]
        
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
        # params[2] * math.log10(abs(sum(all_data[whoami][p]['delay'])) + 1) - \
        reward_qoe = params[0] * sum(all_data[whoami][p]['throughput']) - \
                        params[1] * sum(all_data[whoami][p]['packetLoss']) - \
                        params[2] * sum(all_data[whoami][p]['delay']) - \
                        params[3] * fluctuation_penalty
        new_state = all_data[whoami][p]['packetLoss'] + all_data[whoami][p]['delay'] + all_data[whoami][p]['jitter'] + all_data[whoami][p]['bandwidth']
        # new_state = all_data[whoami][p]['packetLoss'] + all_data[whoami][p]['delay'] + all_data[whoami][p]['jitter']
        new_state_ = np.array(new_state)
        sum1 = sum(all_data[whoami][p]['throughput'])
        sum2 = sum(all_data[whoami][p]['packetLoss'])
        # sum3 = math.log10(abs(sum(all_data[whoami][p]['delay'])) + 1)
        sum3 = sum(all_data[whoami][p]['delay'])
        sum4 = fluctuation_penalty
        print(f'QoE is {reward_qoe} = {params[0]} * {sum1} - {params[1]} * {sum2} - {params[2]} * {sum3} - {params[3]} * {sum4}')
        # print(f'Current State QoE Function is {params[0]} * {sum1} - {params[1]} * {sum2} - {params[2]} * {sum3} - {params[3]} * {sum4}')
        # print(f'Current State QoE is {reward_qoe}')
        # failure = True if reward_qoe < 0 else False
        failure = False
        if sum2 >= 1.25:
            failure = True
        elif sum3 >= 5000:
            failure = True

        next_action_idx = int(agent.train(new_state_, reward_qoe, failure, trace_finished)) # train(self, new_state, qoe, failure)
        next_action = env.layerType[next_action_idx]
        if 'layers' in data[whoami][p]:
            while next_action_idx > 0:
                if str(next_action) in data[whoami][p]["layers"]:
                    break
                else:
                    next_action_idx -= 1
                    next_action = env.layerType[next_action_idx]
        else:
            next_action_idx = 0
        return_obj[p] = next_action_idx

        if failure:
            end_episode()
            trace_finished = True

        if trace_finished:
            trace_idx += 1
  
            if trace_idx >= tracelist_len:
                # config_set = False
                trace_idx = 0

            start_episode(tracelist[trace_idx])
            trace_finished = False

        return return_obj


@api.route('/terminate')
class Terminater(Resource):
    def get(self):
        global all_data
        res_queue.put(None)
        res = []
        while True:
            if res_queue is not None:
                r = res_queue.get()
            else:
                break

            if r is not None:
                res.append(r)
            else:
                break
        
        all_data={}
        
        timestr = time.strftime("%Y%m%d-%H%M%S")

        torch.save(gnet.state_dict(), './model/finalmodel_' + timestr + '.pt')

        resfile = open('./result/qoe_' + timestr + '.txt', "w")
        for element in res:
            resfile.write(str(element) + "\n")
        resfile.close()

        return {
            'result': res
        }


@api.route('/save')
class Saver(Resource):
    def get(self):
        timestr = time.strftime("%Y%m%d-%H%M%S")
        torch.save(gnet.state_dict(), './model/globalmodel_' + timestr + '.pt')

        res = []

        r = res_queue.get()
        print(r)
        res.append(r)

        resfile = open('./result/qoe_inter_' + timestr + '.txt', "w")
        for element in res:
            resfile.write(str(element) + "\n")
        resfile.close()
        
        return {
            'result': res
        }


@api.route('/clear/<string:id>')
class Cleaner(Resource):
    def get(self, id):
        global all_data
        global trace_idx
        global config_set
        global trace_finished
        leaved_id = id

        if leaved_id == src_id:
            return {
                'result': 'Not the target'
            }

        p = src_id

        all_data[p][leaved_id]['prev_throughput'] = copy.deepcopy(all_data[p][leaved_id]['throughput'])
        all_data[p][leaved_id]['throughput'].insert(0, 0.0)
        all_data[p][leaved_id]['throughput'].pop()
        all_data[p][leaved_id]['packetLoss'].insert(0, 0.0)
        all_data[p][leaved_id]['packetLoss'].pop()
        all_data[p][leaved_id]['delay'].insert(0, 0.0)
        all_data[p][leaved_id]['delay'].pop()
        all_data[p][leaved_id]['jitter'].insert(0, 0.0)
        all_data[p][leaved_id]['jitter'].pop()
        all_data[p][leaved_id]['bandwidth'].insert(0, 0.0)
        all_data[p][leaved_id]['bandwidth'].pop()

        fluctuation_penalty = np.sum(np.abs(np.array(all_data[p][leaved_id]['throughput']) - np.array(all_data[p][leaved_id]['prev_throughput'])))
        reward_qoe = params[0] * sum(all_data[p][leaved_id]['throughput']) - \
                    params[1] * sum(all_data[p][leaved_id]['packetLoss']) - \
                    params[2] * math.log10(abs(sum(all_data[p][leaved_id]['delay'])) + 1) - \
                    params[3] * fluctuation_penalty
        new_state = all_data[p][leaved_id]['packetLoss'] + all_data[p][leaved_id]['delay'] + all_data[p][leaved_id]['jitter'] + all_data[p][leaved_id]['bandwidth']
        # new_state = all_data[p][leaved_id]['packetLoss'] + all_data[p][leaved_id]['delay'] + all_data[p][leaved_id]['jitter']
        new_state_ = np.array(new_state)

        failure = True
        next_action_idx = int(agent.train(new_state_, reward_qoe, failure, trace_finished))
        
        for p in all_data:
            if leaved_id in all_data[p]:
                del all_data[p][leaved_id]

        config_set = False

        end_episode()

        trace_finished = True

        return {
            'result': True
        }


@api.route('/hello')
class Hello(Resource):
    def get(self):
        return {
            'hello': 'world',
            'action': 3
        }


if __name__ == "__main__":
    freeze_support()
    torch.manual_seed(2022)

    gnet = A2C()
    gnet.share_memory()

    trace_filepath = '/home/vmeeting/dev/traces/train'
    tracelist = sorted([f for f in os.listdir(trace_filepath) if os.path.isfile(os.path.join(trace_filepath, f))])
    tracelist_len = len(tracelist)

    # if args.pretrained:
    #     gnet.load_state_dict(torch.load(args.pretrained))

    ep_num, overall_r, res_queue = mp.Value('i', 0), mp.Value('d', 0.), mp.Queue()
    overall_r_best = mp.Value('d', -100000.0)

    agent = A2CAgent(gnet, ep_num, overall_r, res_queue, overall_r_best)
    agent.start()

    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS)
    ssl_context.load_cert_chain(certfile='./cert/cert.crt', keyfile='./cert/cert.key')
    app.run(debug=True, host='0.0.0.0', port=9005, ssl_context=ssl_context)