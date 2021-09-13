# I brought function generate_expert_traj() from https://github.com/hill-a/stable-baselines/blob/master/stable_baselines/gail/dataset/record_expert.py
# Change code for using personal dataset

import copy
import os
import warnings
import json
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
    
    files = [f for f in os.listdir(data_path) if os.path.isfile(os.path.join(data_path, f))]
    all_data = []
    
    for file in files:
        full_path = data_path + '/' + file
        with open(full_path, "r") as data_json:
            data_obj = json.load(data_json)
            all_data.append(data_obj)

    '''
    all_data = []
    full_path = data_path + '/' + 'Spain_Static_587_20081_orange9.txt'

    with open(full_path, "r") as data_json:
            data_obj = json.load(data_json)
            all_data.append(data_obj)

    '''

    refined_data=[]

    for one_data in all_data:
        peer_connections = one_data["PeerConnections"]
        for key in peer_connections.keys():
            streams = set()
            for ssrc_key in peer_connections[key]["stats"].keys():
                if ssrc_key.startswith("ssrc"):
                    ssrc_name = ssrc_key.split('-', 1)[0]
                    if json.loads(peer_connections[key]["stats"][ssrc_name + "-mediaType"]["values"])[0] == "video":
                        streams.add(ssrc_name)

            for stream in streams:
                stats = peer_connections[key]["stats"]
                delays = json.loads(stats[stream + "-googCurrentDelayMs"]["values"])
                throughputs = json.loads(stats[stream + "-bitsReceivedPerSecond"]["values"])
                packetLosses = json.loads(stats[stream + "-packetsLost"]["values"])
                jitters = json.loads(stats[stream + "-googJitterBufferMs"]["values"])

                throughputs[:] = [x / 1000000 if x is not None else 0.0 for x in throughputs]
                delta_loss = [x - packetLosses[i - 1] if i > 0 else x for i, x in enumerate(packetLosses)]
                episode = {}
                episode['name'] = stream
                episode['length'] = len(delays)
                episode['delay'] = delays
                episode['throughput'] = throughputs
                episode['deltaLoss'] = delta_loss
                episode['delayInterval'] = jitters
                refined_data.append(episode)


    # load observation space
    obs_space = env.observation_space

    n_episodes = len(refined_data)

    actions = []
    observations = []
    rewards = []
    episode_returns = np.zeros(n_episodes)
    episode_starts = []

    ep_idx = 0
    obs = env.reset()
    episode_starts.append(True)
    reward_sum = 0.0
    idx = 0
    ep_len = 0

    params = [50, 50, 10, 30]

    num_observation_type = 4
    history_size = 5

    current_obs = []
    next_obs = []

    # To avoid making same reference list
    for i in range(num_observation_type):
        temp_1 = []
        temp_2 = []
        for j in range(history_size):
            temp_1.append(0.0)
            temp_2.append(0.0)
        current_obs.append(temp_1)
        next_obs.append(temp_2)
    # current_obs = [[0.0] * history_size] * num_observation_type # array of queue, queue inserts in index 0 and pop in last index
    # next_obs = [[0.0] * history_size] * num_observation_type

    while ep_idx < n_episodes:
        current_episode = refined_data[ep_idx]

        next_obs[0].pop()
        next_obs[0].insert(0, current_episode['deltaLoss'][ep_len]) # row 0: Loss
        next_obs[1].pop()
        next_obs[1].insert(0, current_episode['delay'][ep_len]) # row 1: Delay (in ms)
        next_obs[2].pop()
        next_obs[2].insert(0, current_episode['delayInterval'][ep_len]) # row 2: Delay-Interval
        next_obs[3].pop()
        next_obs[3].insert(0, current_episode['throughput'][ep_len]) # row 3: Sender's Rate

        obs_ = current_obs[0] + current_obs[1] + current_obs[2] + current_obs[3]
        next_obs_ = next_obs[0] + next_obs[1] + next_obs[2] + next_obs[3]
        obs_ = np.array(obs_)
        next_obs_ = np.array(next_obs_)

        observations.append(obs_)
        reward = params[0] * np.sum(next_obs_[3]) - \
                params[1] * np.sum(next_obs_[0]) - \
                params[2] * np.sum(next_obs_[1]) - \
                params[3] * np.sum(np.absolute(next_obs_[3] - obs_[3]))
        
        action = 0
        if next_obs[3][0] > 2:
            action = 2
        elif next_obs[3][0] > 1:
            action = 1
        else:
            action = 0

        done = True if ep_len + 1 == len(current_episode) else False

        actions.append(action)
        rewards.append(reward)
        episode_starts.append(done)
        reward_sum += reward
        ep_len += 1
        current_obs = copy.deepcopy(next_obs)
        if done:
            obs = env.reset()
            # To avoid making same reference list
            for i in range(num_observation_type):
                temp_1 = []
                for j in range(history_size):
                    temp_1.append(0.0)
                current_obs.append(temp_1)
            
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