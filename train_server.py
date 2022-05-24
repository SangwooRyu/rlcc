# some code from https://github.com/ikostrikov/pytorch-a3c

from multiprocessing import Process, freeze_support

from flask import Flask, request
from flask_restx import Api, Resource
from flask_cors import CORS

import argparse
import os
import time
import gym
import copy
import math
import numpy as np
import ssl
import customEnv # package that has custom environment

import torch
import torch.nn as nn
from utils import v_wrap, set_init, push_and_pull, record
import torch.nn.functional as F
import torch.multiprocessing as mp
from shared_adam import SharedAdam


os.environ["OMP_NUM_THREADS"] = "1"
UPDATE_GLOBAL_ITER = 5
GAMMA = 0.9
MAX_EP = 1000
MAX_EP_LEN = 250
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

class Worker(mp.Process):
    def __init__(self, gnet, opt, global_ep, global_ep_r, res_queue, name, global_ep_r_best):
        super(Worker, self).__init__()
        self.name = 'w%02i' % name
        self.g_ep, self.g_ep_r, self.res_queue = global_ep, global_ep_r, res_queue
        self.g_ep_r_best = global_ep_r_best
        self.gnet, self.opt = gnet, opt
        self.lnet = A3C(N_S, N_A)           # local network
        self.env = gym.make('gymEnv:confEnv-v0').unwrapped
        self.curr_s = self.env.reset()
        self.total_step = 1
        self.buffer_a = []
        self.buffer_s = []
        self.buffer_r = []
        self.ep_r = 0.
        self.ep_len = 0
        self.prev_action = np.int64(0)
    
    def clean(self):
        self.curr_s = self.env.reset()
        self.total_step = 1
        self.buffer_a = []
        self.buffer_s = []
        self.buffer_r = []
        self.ep_r = 0.
        self.ep_len = 0
        self.prev_action = np.int64(0)

    def run(self):
        print(f'Running {self.name}')

    def train(self, new_state, qoe, failure):
        # if self.total_step % 10 == 0:
        #     print(f'Worker {self.name} is training in step {self.total_step}')

        done = False
        if self.ep_len > MAX_EP_LEN or failure:
            done = True

        if done: qoe = -1
        self.ep_r += qoe

        self.buffer_a.append(self.prev_action)
        self.buffer_s.append(new_state)
        self.buffer_r.append(qoe)
        
        if self.total_step % UPDATE_GLOBAL_ITER == 0 or done:
            # sync
            push_and_pull(self.opt, self.lnet, self.gnet, done, new_state, self.buffer_s, self.buffer_a, self.buffer_r, GAMMA)
            self.buffer_s, self.buffer_a, self.buffer_r = [], [], []

            if done:  # done and print information
                record(self.g_ep, self.g_ep_r, self.ep_r, self.res_queue, self.name, self.g_ep_r_best, self.gnet)
                self.curr_s = self.env.reset()
                self.ep_r = 0
                self.ep_len = 0

        self.curr_s = new_state
        self.total_step += 1
        self.ep_len += 1

        predicted_action = self.lnet.choose_action(v_wrap(new_state[None, :]))
        self.prev_action = predicted_action
        
        return predicted_action

        # TODO
        # receive current state and calculate QoE and update model (if prev exist)
        # return new action with updated model

    def safeTerminate(self):
        self.res_queue.put(None)


parser = argparse.ArgumentParser(description='RL Server')
parser.add_argument('--numParticipant', type=int, default=5, metavar='N',
                    help='number of worker (same as number of participant)')
parser.add_argument('--pretrained',
                    help='load existing model')
args = parser.parse_args()

app = Flask(__name__)
CORS(app)
api = Api(app)

gnet = None
res_queue = None

all_data = {}
pw_mapping = {}
workers = []
empty_workers = []

@api.route('/predict')
class Trainer(Resource):
    def post(self):
        data = request.json
        whoami = list(data.keys())[0]
        plist = list(data[whoami].keys())
        dividedBW = (data[whoami]['Summary']['Available_BW'] / 1000000) / (len(plist) - 1) # in Mbps
        # print('Time: ', data[whoami]['Summary']['timestamp'])
        if data[whoami]['Summary']['Available_BW'] == LONG_MAX:
            dividedBW = 5.0

        if whoami not in all_data:
            all_data[whoami] = {}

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


        if whoami not in pw_mapping:
            pw_mapping[whoami] = {}

        for p in plist:
            if p == "Summary":
                continue
            if p not in pw_mapping[whoami]:
                pw_mapping[whoami][p] = empty_workers.pop(0)
                print(f'Sender {whoami} & Receiver {p} mapped to Worker {pw_mapping[whoami][p]}')

        if len(pw_mapping) == args.numParticipant * (args.numParticipant - 1):
                print('All workers are assigned!')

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
            sum1 = sum(all_data[whoami][p]['throughput'])
            sum2 = sum(all_data[whoami][p]['packetLoss'])
            sum3 = math.log10(abs(sum(all_data[whoami][p]['delay'])) + 1)
            sum4 = fluctuation_penalty
            print(f'In worker {pw_mapping[whoami][p]}, QoE is {reward_qoe} = {params[0]} * {sum1} - {params[1]} * {sum2} - {params[2]} * {sum3} - {params[3]} * {sum4}')
            # print(f'Current State QoE Function is {params[0]} * {sum1} - {params[1]} * {sum2} - {params[2]} * {sum3} - {params[3]} * {sum4}')
            # print(f'Current State QoE is {reward_qoe}')
            # failure = True if reward_qoe < 0 else False
            failure = False
            current_worker = pw_mapping[whoami][p]
            next_action_idx = int(workers[current_worker].train(new_state_, reward_qoe, failure)) # train(self, new_state, qoe, failure)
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

        return return_obj

@api.route('/terminate')
class Terminater(Resource):
    def get(self):
        [w.safeTerminate() for w in workers]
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
        [w.join() for w in workers]
        all_data={}
        pw_mapping = {}
        empty_workers = [i for i in range(args.numParticipant * (args.numParticipant - 1))]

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
        leaved_id = id

        delete_worker = []

        for p in pw_mapping:
            if p == leaved_id:
                for p2 in pw_mapping[leaved_id]:
                    all_data[leaved_id][p2]['prev_throughput'] = copy.deepcopy(all_data[leaved_id][p2]['throughput'])
                    all_data[leaved_id][p2]['throughput'].insert(0, 0.0)
                    all_data[leaved_id][p2]['throughput'].pop()
                    all_data[leaved_id][p2]['packetLoss'].insert(0, 0.0)
                    all_data[leaved_id][p2]['packetLoss'].pop()
                    all_data[leaved_id][p2]['delay'].insert(0, 0.0)
                    all_data[leaved_id][p2]['delay'].pop()
                    all_data[leaved_id][p2]['jitter'].insert(0, 0.0)
                    all_data[leaved_id][p2]['jitter'].pop()
                    all_data[leaved_id][p2]['bandwidth'].insert(0, 0.0)
                    all_data[leaved_id][p2]['bandwidth'].pop()

                    fluctuation_penalty = np.sum(np.abs(np.array(all_data[leaved_id][p2]['throughput']) - np.array(all_data[leaved_id][p2]['prev_throughput'])))
                    reward_qoe = params[0] * sum(all_data[leaved_id][p2]['throughput']) - \
                                params[1] * sum(all_data[leaved_id][p2]['packetLoss']) - \
                                params[2] * math.log10(abs(sum(all_data[leaved_id][p2]['delay'])) + 1) - \
                                params[3] * fluctuation_penalty
                    new_state = all_data[leaved_id][p2]['packetLoss'] + all_data[leaved_id][p2]['delay'] + all_data[leaved_id][p2]['jitter'] + all_data[leaved_id][p2]['bandwidth']
                    # new_state = all_data[leaved_id][p2]['packetLoss'] + all_data[leaved_id][p2]['delay'] + all_data[leaved_id][p2]['jitter']
                    new_state_ = np.array(new_state)

                    failure = True
                    worker_num = pw_mapping[leaved_id][p2]
                    next_action_idx = int(workers[worker_num].train(new_state_, reward_qoe, failure))
                    
                    worker_num = pw_mapping[leaved_id][p2]
                    workers[worker_num].clean()
                    empty_workers.append(worker_num)
                    print(f'Clean Worker {worker_num}')
            else:
                if leaved_id in pw_mapping[p]:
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
                    worker_num = pw_mapping[p][leaved_id]
                    next_action_idx = int(workers[worker_num].train(new_state_, reward_qoe, failure))
                    
                    worker_num = pw_mapping[p][leaved_id]
                    workers[worker_num].clean()
                    empty_workers.append(worker_num)
                    print(f'Clean Worker {worker_num}')
        
        for p in all_data:
            if leaved_id in all_data[p]:
                del all_data[p][leaved_id]
        del all_data[leaved_id]

        for p in pw_mapping:
            if leaved_id in pw_mapping[p]:
                del pw_mapping[p][leaved_id]
        del pw_mapping[leaved_id]

        print(f'Current number of Available Workers is {len(empty_workers)}')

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

    gnet = A3C(N_S, N_A)
    gnet.share_memory()

    if args.pretrained:
        gnet.load_state_dict(torch.load(args.pretrained))

    opt = SharedAdam(gnet.parameters(), lr=1e-4, betas=(0.92, 0.999))      # global optimizer
    global_ep, global_ep_r, res_queue = mp.Value('i', 0), mp.Value('d', 0.), mp.Queue()
    global_ep_r_best = mp.Value('d', -100000.0)

    workers = [Worker(gnet, opt, global_ep, global_ep_r, res_queue, i, global_ep_r_best) for i in range(args.numParticipant * (args.numParticipant - 1))]
    empty_workers = [i for i in range(args.numParticipant * (args.numParticipant - 1))]
    [w.start() for w in workers]


    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS)
    ssl_context.load_cert_chain(certfile='./cert/cert.crt', keyfile='./cert/cert.key')
    app.run(debug=True, host='0.0.0.0', port=9005, ssl_context=ssl_context)