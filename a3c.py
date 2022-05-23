import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import v_wrap, set_init, push_and_pull, record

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