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


    data_per_session = {}
    # data_path = data_path + '/' + 'Vmeeting_data_1.json'

    data_arr = []
    with open(data_path, "r") as data_json:
        for line in data_json:
            one_line = json.loads(line)
            key = list(one_line.keys())[0]
            data_arr.append(one_line[key])
        
    # with open(data_path, "r") as data_json:
    #     data_obj = json.load(data_json)

    current_timestamp = 0
    ongoing_conference = []
    n_episodes = 0

    while(True):
        if len(data_arr) <= current_timestamp:
            break

        currentObj = data_arr[current_timestamp]
        current_timestamp += 1

        # add new conference in ongoing_conference
        for conf_id in currentObj.keys():
            if conf_id not in ongoing_conference:
                ongoing_conference.append(conf_id)

        # delete finished conference in ongoing_conference
        for conf_id in ongoing_conference:
            if conf_id not in currentObj:
                ongoing_conference.remove(conf_id)

        for conf_id in ongoing_conference:
            if conf_id not in data_per_session:
                data_per_session[conf_id] = {}
            current_participants = currentObj[conf_id]

            for participant in current_participants:
                if participant not in data_per_session[conf_id]:
                    episode = {}
                    episode['length'] = 0
                    episode['delay'] = []
                    episode['availableBW'] = []
                    episode['jitter'] = []
                    episode['packetReceived'] = []
                    episode['packetLoss'] = []
                    episode['participantInScreen'] = []
                    episode['selectedBitrate'] = {} # 참가자 별로 저장
                    episode['allocatedBandwidth'] = {} # 참가자 별로 저장
                    data_per_session[conf_id][participant] = episode

                data_per_session[conf_id][participant]['length'] += 1
                data_per_session[conf_id][participant]['delay'].append(current_participants[participant]['round_trip_time_ms'])
                # data_per_session[conf_id][participant]['availableBW'].append(current_participants[participant]['Summary']['Available_BW'] / 1000000) # in Mbps
                data_per_session[conf_id][participant]['jitter'].append(current_participants[participant]['jitter_ms'])
                data_per_session[conf_id][participant]['packetReceived'].append(current_participants[participant]['pkt_received'])
                data_per_session[conf_id][participant]['packetLoss'].append(current_participants[participant]['pkt_lost'])
                data_per_session[conf_id][participant]['participantInScreen'] = list(current_participants[participant]["Allocations"].keys())

                bandwidth_allocate = {}
                isSpeakerView = False
                dominantSpeaker = None
                dominantBitrate = 0
                for other in data_per_session[conf_id][participant]['participantInScreen']:
                    if other not in data_per_session[conf_id][participant]['selectedBitrate']:
                        n_episodes += 1
                        data_per_session[conf_id][participant]['selectedBitrate'][other] = []
                        data_per_session[conf_id][participant]['allocatedBandwidth'][other] = []
                    if other not in bandwidth_allocate:
                        bandwidth_allocate[other] = {}

                    target = {}
                    target['target_quality'] = current_participants[participant]['Allocations'][other]['target']['target_quality']
                    target['target_spatial_id'] = current_participants[participant]['Allocations'][other]['target']['target_spatial_id']
                    target['target_framerate'] = current_participants[participant]['Allocations'][other]['target']['target_framerate']
                    target['target_height'] = current_participants[participant]['Allocations'][other]['target']['target_height']
                    target['target_temporal_id'] = current_participants[participant]['Allocations'][other]['target']['target_temporal_id']
                    data_per_session[conf_id][participant]['selectedBitrate'][other].append(target)
                      
                    bandwidth_allocate[other]['ideal_quality'] = current_participants[participant]['Allocations'][other]['ideal']['ideal_quality']
                    bandwidth_allocate[other]['ideal_height'] = current_participants[participant]['Allocations'][other]['ideal']['ideal_height']

                    # to check tile view or speaker view
                    if bandwidth_allocate[other]['ideal_height'] == 720:
                        isSpeakerView = True
                        dominantSpeaker = other
                        dominantBitrate = current_participants[participant]["Layers"][other][str(bandwidth_allocate[dominantSpeaker]['ideal_quality'])]['bitrate']
                        # dominantBitrate = env.layerInfo[str(bandwidth_allocate[dominantSpeaker]['ideal_quality'])]['bitrate']
                
                # Bandwidth Allocation
                num_partcipants_in_screen = len(data_per_session[conf_id][participant]['participantInScreen'])
                for other in data_per_session[conf_id][participant]['participantInScreen']:     
                    allocated_bandwidth = 0  

                    if isSpeakerView:
                        if other == dominantSpeaker:
                            allocated_bandwidth = current_participants[participant]['Summary']['Available_BW'] / 1000000
                            if current_participants[participant]['Summary']['Available_BW'] > dominantBitrate:
                                allocated_bandwidth = dominantBitrate / 1000000
                        else:
                            allocated_bandwidth = 0
                            if current_participants[participant]['Summary']['Available_BW'] > dominantBitrate:
                                allocated_bandwidth = ((current_participants[participant]['Summary']['Available_BW'] - dominantBitrate) / num_partcipants_in_screen) / 1000000
                    else:
                        allocated_bandwidth = (current_participants[participant]['Summary']['Available_BW'] / num_partcipants_in_screen) / 1000000       # in Mbps
                    
                    data_per_session[conf_id][participant]['allocatedBandwidth'][other].append(allocated_bandwidth)


    # print(data_per_session)

    # load observation space
    obs_space = env.observation_space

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

    params = env.params.copy()
    num_observation_type = env.num_observation_type
    history_size = env.history_size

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

    for conf in data_per_session:
        for host in data_per_session[conf]:
            for participant in data_per_session[conf][host]['participantInScreen']:
                current_episode = data_per_session[conf][host]
                length_candidate = np.array([current_episode['length'], len(current_episode['allocatedBandwidth'][participant]), len(current_episode['selectedBitrate'][participant])])
                safe_ep_len = np.min(length_candidate)

                for ep_len in range(0, safe_ep_len):
                    next_obs[0].pop()
                    next_obs[0].insert(0, current_episode['packetLoss'][ep_len] / (current_episode['packetReceived'][ep_len] + current_episode['packetLoss'][ep_len])) # row 0: Packet Loss Rate
                    next_obs[1].pop()
                    next_obs[1].insert(0, current_episode['delay'][ep_len]) # row 1: Delay (in ms)
                    next_obs[2].pop()
                    next_obs[2].insert(0, current_episode['jitter'][ep_len]) # row 2: Jitter
                    next_obs[3].pop()
                    next_obs[3].insert(0, current_episode['allocatedBandwidth'][participant][ep_len]) # row 3: Sender's Rate

                    obs_ = current_obs[0] + current_obs[1] + current_obs[2] + current_obs[3]
                    next_obs_ = next_obs[0] + next_obs[1] + next_obs[2] + next_obs[3]
                    obs_ = np.array(obs_)
                    next_obs_ = np.array(next_obs_)

                    observations.append(obs_)
                    reward = params[0] * np.sum(next_obs_[3]) - \
                            params[1] * np.sum(next_obs_[0]) - \
                            params[2] * np.sum(next_obs_[1]) - \
                            params[3] * np.sum(np.absolute(next_obs_[3] - obs_[3]))

                    # print(ep_len - 1)
                    action = 0
                    if current_episode['selectedBitrate'][participant][ep_len - 1]['target_quality'] in env.layerType:
                        action = env.layerType.index(current_episode['selectedBitrate'][participant][ep_len - 1]['target_quality'])

                    done = True if ep_len == safe_ep_len - 1 else False

                    actions.append(action)
                    rewards.append(reward)
                    episode_starts.append(done)
                    reward_sum += reward
                    ep_len += 1
                    current_obs = copy.deepcopy(next_obs)

                obs = env.reset()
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
                
                episode_returns[ep_idx] = reward_sum
                reward_sum = 0.0
                # ep_len = 0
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

    # print(numpy_dict)

    for key, val in numpy_dict.items():
        print(key, val.shape)
    # pytype: enable=attribute-error

    if save_path is not None:
        np.savez(save_path, **numpy_dict)

    env.close()

    return numpy_dict