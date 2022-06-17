import numpy as np

class env_config:
    def __init__(self, **kwargs):
        self.layerType = [0, 1, 2, 8, 9, 10, 16, 17, 18]
        self.action_space = [0, 1, 2, 8, 9, 10, 16, 17, 18]

        self.num_observation_type = 4
        self.history_size = 5

        self.num_params = 4
        self.params = np.zeros(self.num_params) # 0: throughput, 1: loss, 2: delay, 3: smoothness
        self.params[0] = 80
        self.params[1] = 30
        self.params[2] = 10
        self.params[3] = 20

        self.discount_factor = 0.9

        self.initial_state = np.zeros((self.num_observation_type * self.history_size, ))

        for k, v in kwargs.items():
            setattr(self, k, v)