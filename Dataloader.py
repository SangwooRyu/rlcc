# I brought function generate_expert_traj() from https://github.com/hill-a/stable-baselines/blob/master/stable_baselines/gail/dataset/record_expert.py
# Change code for using personal dataset


import os
import warnings
from typing import Dict

import numpy as np
from gym import spaces


def generate_expert_traj(env, data_path, save_path):

    """
    Train expert controller (if needed) and record expert trajectories.
    .. note::
        only Box and Discrete spaces are supported for now.
    :param env: (gym.Env) The environment, if not defined then it tries to use the model
        environment.
    :param data_path: (str) Path of data
    :param save_path: (str) Path without the extension where the expert dataset will be saved
        (ex: 'expert_cartpole' -> creates 'expert_cartpole.npz').
        If not specified, it will not save, and just return the generated expert trajectories.
        This parameter must be specified for image-based environments.
    :return: (dict) the generated expert trajectories.
    """

    assert env is not None, "You must set the env in the model or pass it to the function."

    # Sanity check
    assert (isinstance(env.observation_space, spaces.Box) or
            isinstance(env.observation_space, spaces.Discrete)), "Observation space type not supported"

    assert (isinstance(env.action_space, spaces.Box) or
            isinstance(env.action_space, spaces.Discrete)), "Action space type not supported"

    # Check if we need to record images
    obs_space = env.observation_space

    # define model and n_episodes
    model = np.zeros((5, 5)) # load dataset from data_path
    n_episodes = len(model) # number of sessions in model

    actions = []
    observations = []
    rewards = []
    episode_returns = np.zeros((n_episodes,))
    episode_starts = []

    ep_idx = 0
    obs = env.reset()
    episode_starts.append(True)
    reward_sum = 0.0
    idx = 0
    ep_len = 0

    while ep_idx < n_episodes:
        if ep_len == 0:
            obs = model[ep_idx][0]['obs']
        obs_ = obs

        observations.append(obs_)

        action = model[ep_idx][ep_len]['action']
        reward = model[ep_idx][ep_len]['reward'] # should calculate qoe manually using info from dataset (refer confEnv.py)
        obs = model[ep_idx][ep_len + 1]['obs']
        done = True if ep_len + 1 == len(model[ep_idx]) else False

        actions.append(action)
        rewards.append(reward)
        episode_starts.append(done)
        reward_sum += reward
        idx += 1
        if done:
            obs = env.reset()

            episode_returns[ep_idx] = reward_sum
            reward_sum = 0.0
            ep_len = 0
            ep_idx += 1

    if isinstance(env.observation_space, spaces.Box):
        observations = np.concatenate(observations).reshape((-1,) + env.observation_space.shape)
    elif isinstance(env.observation_space, spaces.Discrete):
        observations = np.array(observations).reshape((-1, 1))

    if isinstance(env.action_space, spaces.Box):
        actions = np.concatenate(actions).reshape((-1,) + env.action_space.shape)
    elif isinstance(env.action_space, spaces.Discrete):
        actions = np.array(actions).reshape((-1, 1))

    rewards = np.array(rewards)
    episode_starts = np.array(episode_starts[:-1])

    assert len(observations) == len(actions)

    # pytype: disable=attribute-error
    numpy_dict = {
        'actions': actions,
        'obs': observations,
        'rewards': rewards,
        'episode_returns': episode_returns,
        'episode_starts': episode_starts
    }

    for key, val in numpy_dict.items():
        print(key, val.shape)
    # pytype: enable=attribute-error

    if save_path is not None:
        np.savez(save_path, **numpy_dict)

    env.close()

    return numpy_dict