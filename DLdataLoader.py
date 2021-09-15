import os

import numpy as np
import torch
from torch.utils.data import Dataset


class MeetingDataset(Dataset):
    def __init__(self, data_path):
        super(MeetingDataset, self).__init__()
        self.data_path = data_path
        self.layerType = [0, 1, 2, 8, 9, 10, 16, 17, 18]
        self.load_dataset()

    def load_dataset(self):
        raw_data = np.load(self.data_path, allow_pickle=True)
        traj_limit_idx = len(raw_data['obs'])
        observations = raw_data['obs'][:traj_limit_idx]
        actions = raw_data['actions'][:traj_limit_idx]
        episode_starts = raw_data['episode_starts'][:traj_limit_idx]

        self.x_data = []
        self.y_data = []

        for i, observation in enumerate(observations):
            x = torch.Tensor(observation)
            y = int(actions[i][0])
            self.x_data.append(x)
            self.y_data.append(y)


    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        observation = self.x_data[idx]
        label = self.y_data[idx]
        return observation, label