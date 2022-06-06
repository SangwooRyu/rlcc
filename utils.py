# code from https://github.com/MorvanZhou/pytorch-A3C/blob/master/utils.py
"""
Functions that use multiple times
"""

from torch import nn
import torch
import numpy as np


def set_init(layers):
    for layer in layers:
        nn.init.normal_(layer.weight, mean=0., std=0.1)
        nn.init.constant_(layer.bias, 0.)

def v_wrap(np_array, dtype=np.float32):
    if np_array.dtype != dtype:
        np_array = np_array.astype(dtype)
    return torch.from_numpy(np_array)

def push_and_pull(opt, model, done, s_, bs, ba, br, gamma):
    if done:
        v_s_ = 0.               # terminal
    else:
        v_s_ = model.forward(v_wrap(s_[None, :]))[-1].data.numpy()[0, 0]

    buffer_v_target = []
    for r in br[::-1]:    # reverse buffer r
        v_s_ = r + gamma * v_s_
        buffer_v_target.append(v_s_)
    buffer_v_target.reverse()

    loss = model.loss_func(
        v_wrap(np.vstack(bs)),
        v_wrap(np.array(ba), dtype=np.int64) if ba[0].dtype == np.int64 else v_wrap(np.vstack(ba)),
        v_wrap(np.array(buffer_v_target)[:, None]))

    # calculate local gradients and push local parameters to global
    opt.zero_grad()
    loss.backward()
    opt.step()


def record(ep_num, overall_r, ep_r, res_queue, overall_r_best, model):
    with ep_num.get_lock():
        ep_num.value += 1
    with overall_r.get_lock():
        if overall_r.value == 0.:
            overall_r.value = ep_r
        else:
            overall_r.value = overall_r.value * 0.99 + ep_r * 0.01
        if overall_r_best.value < overall_r.value:
            overall_r_best.value = overall_r.value
            torch.save(model.state_dict(), './model/bestmodel.pt')
            print(f'Best model saved at Ep {ep_num.value}')
    res_queue.put(overall_r.value)
    f = open("./result/monitoring.txt", "a")
    f.write(repr(overall_r.value) + "\n")
    f.close()
    print(
        "Epoch:", ep_num.value,
        "| Epoch_r: %.0f" % overall_r.value,
    )