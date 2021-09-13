import gym
from gym import spaces
import numpy as np

class confEnv(gym.Env):
    """Custom Environment that follows gym interface"""

    def __init__(self):
        super(confEnv, self).__init__()
        # Define action and observation space
        # They must be gym.spaces objects
        '''
        type: (framerate, bitrate, temporal_id, spatial_id, height)
        0: (7.5, 80482.0, 0, 0, 180)
        1: (15.0, 106405.0, 1, 0, 180)
        2: (30.0, 146312.0, 2, 0, 180)
        8: (7.5, 245104.0, 0, 1, 360)
        9: (15.0, 323888.0, 1, 1, 360)
        10: (30.0, 447091.0, 2, 1, 360)
        '''
        self.layerType = [0, 1, 2, 8, 9, 10]
        self.layerInfo = {
            "0":{
                "framerate":7.5,
                "bitrate":80482.0,
                "temporal_id":0,
                "spatial_id":0,
                "height":180
            },
            "1":{
                "framerate":15.0,
                "bitrate":106405.0,
                "temporal_id":1,
                "spatial_id":0,
                "height":180
            },
            "2":{
                "framerate":30.0,
                "bitrate":146312.0,
                "temporal_id":2,
                "spatial_id":0,
                "height":180
            },
            "8":{
                "framerate":7.5,
                "bitrate":245104.0,
                "temporal_id":0,
                "spatial_id":1,
                "height":360
            },
            "9":{
                "framerate":15.0,
                "bitrate":323888.0,
                "temporal_id":1,
                "spatial_id":1,
                "height":360
            },
            "10":{
                "framerate":30.0,
                "bitrate":447091.0,
                "temporal_id":2,
                "spatial_id":1,
                "height":360
            }
        }
        self.action_space = spaces.Discrete(len(self.layerType))
        self.num_observation_type = 4
        self.history_size = 5

        # Array of (Loss, Delay, Jitter, Sender's Rate)
        # row 0: Loss
        # row 1: Delay (in ms)
        # row 2: Jitter
        # row 3: Sender's Rate
        self.observation_space = spaces.Box(low = 0, high = np.inf, shape=(self.num_observation_type * self.history_size,))

        '''
        self.observation_space = spaces.Tuple(spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size)), # Loss
                                                spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size)), # Delay (in ms)
                                                spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size)), # Delay-Interval
                                                # spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size)), # EMB
                                                spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size))) # Sender's Rate
        '''
       
        # Initialize all the variables that will be used
        self.num_params = 4
        self.params = np.zeros(self.num_params)
        self.params[0] = 50
        self.params[1] = 50
        self.params[2] = 10
        self.params[3] = 30

        self.discount_factor = 0.9
        self.done = False


    def reset(self):
        # Reset all the required variables to start optimization again
        # Reset the state of the environment to the initial state or the starting point from which optimization has to be done
        self.reward = 0
        self.done = False

        # After resetting the environment, the current state has to be determined (observed state) and given to the agent
        observedState = np.zeros((self.num_observation_type * self.history_size, ))
        return observedState

    def step(self, action):
        # Receive the action given by the agent
        ''' Calculate the performance of the action suggested by the 
        agent using a reward function and the observed state due to 
        this action'''
        ''' Cumulative reward is used here as all the jobs should be 
        distributed optimally between the trucks. While testing, the 
        best sequence of actions that resuted in the highest reward 
        will be considered as the optimal distribution'''

        # Step 1. First send action to SFU server and receive throughput, loss rate, delay, ...

        # Step 2. Calculate QoE and save it to self.reward
        # qoe = self.params[0] * np.sum(throughput) - self.params[1] * np.sum(packet_loss_rate) - self.params[2] * np.sum(delay) - self.params[3] * np.sum(fluctuation_penalty)
        # self.reward = self.discount_factor * self.reward + qoe

        # Step 3. Form new state
        newState = np.zeros((self.num_observation_type * self.history_size, ))

        self.done = True

        return newState, self.reward, self.done, {}