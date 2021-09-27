# some code from https://github.com/ikostrikov/pytorch-a3c

from multiprocessing import Process, freeze_support

from flask import Flask, request
from flask_restx import Api, Resource

import argparse
import os
import gym
import numpy as np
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
MAX_EP = 3000
MAX_EP_LEN = 100

env = gym.make('gymEnv:confEnv-v0') # the registered custom environment with gym
N_S = env.observation_space.shape[0]
N_A = env.action_space.n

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
    def __init__(self, gnet, opt, global_ep, global_ep_r, res_queue, name):
        super(Worker, self).__init__()
        self.name = 'w%02i' % name
        self.g_ep, self.g_ep_r, self.res_queue = global_ep, global_ep_r, res_queue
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
        self.prev_action = 0

    def run(self):
        print(f'Running {self.name}')

    def train(self, new_state, qoe, failure):
        # if self.total_step % 10 == 0:
        #     print(f'Worker {self.name} is training in step {self.total_step}')

        if self.ep_len > MAX_EP_LEN or failure:
            done = True

        if done: r = -100
        self.ep_r += r

        self.buffer_a.append(self.prev_action)
        self.buffer_s.append(new_state)
        self.buffer_r.append(qoe)
        
        if self.total_step % UPDATE_GLOBAL_ITER == 0 or done:
            # sync
            push_and_pull(self.opt, self.lnet, self.gnet, done, new_state, self.buffer_s, self.buffer_a, self.buffer_r, GAMMA)
            self.buffer_s, self.buffer_a, self.buffer_r = [], [], []

            if done:  # done and print information
                record(self.g_ep, self.g_ep_r, self.ep_r, self.res_queue, self.name)
                self.curr_s = self.env.reset()
                self.ep_r = 0
                self.ep_len = 0

        # self.curr_s = new_state
        self.total_step += 1
        self.ep_len += 1

        predicted_action = self.lnet.choose_action(v_wrap(new_state[None, :]))
        
        return predicted_action

        # TODO
        # receive current state and calculate QoE and update model (if prev exist)
        # return new action with updated model

    def safeTerminate(self):
        self.res_queue.put(None)


parser = argparse.ArgumentParser(description='RL Server')
parser.add_argument('--numParticipant', type=int, default=4, metavar='N',
                    help='number of worker (same as number of participant)')
parser.add_argument('--pretrained',
                    help='load existing model')
args = parser.parse_args()

app = Flask(__name__)
api = Api(app)

gnet = None
res_queue = None

pw_mapping = {}
workers = []
empty_workers = []

@api.route('/train')
class Trainer(Resource):
    def post(self):
        # print(request.json)
        whoami = request.json.get('whoami')
        if whoami not in pw_mapping:
            pw_mapping[whoami] = empty_workers.pop(0)
        print(f'Participant {whoami} mapped to Worker {pw_mapping[whoami]}')

        if len(pw_mapping) == args.numParticipant:
            print('All worker is assigned!')

        current_worker = pw_mapping[whoami]
        next_action = workers[current_worker].train()

        return {
            'assigned_worker': pw_mapping[whoami],
            'next_action' : next_action
        }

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
        pw_mapping = {}
        empty_workers = [i for i in range(args.numParticipant)]

        torch.save(gnet.state_dict(), './model/globalmodel.pt')
        return {
            'result': res
        }


@api.route('/hello')
class Hello(Resource):
    def get(self):
            return {
                'hello': 'world' 
            }

if __name__ == "__main__":
    freeze_support()

    gnet = A3C(N_S, N_A)
    gnet.share_memory()

    if args.pretrained:
        gnet.load_state_dict(torch.load(args.pretrained))

    opt = SharedAdam(gnet.parameters(), lr=1e-4, betas=(0.92, 0.999))      # global optimizer
    global_ep, global_ep_r, res_queue = mp.Value('i', 0), mp.Value('d', 0.), mp.Queue()

    workers = [Worker(gnet, opt, global_ep, global_ep_r, res_queue, i) for i in range(args.numParticipant)]
    empty_workers = [i for i in range(args.numParticipant)]
    [w.start() for w in workers]

    app.run(debug=True, host='0.0.0.0', port=9005)