import gym
from gym import spaces
import numpy as np

class BitrateSelection(gym.Env):
    """Custom Environment that follows gym interface"""

    def __init__(self):
        super(CustomEnv, self).__init__()
        # Define action and observation space
        # They must be gym.spaces objects
        self.bitrateType = ['LD', 'SD', 'HD']
        self.action_space = spaces.Discrete(len(self.bitrateType))
        self.history_size = 5

        # Tuple of (Loss, Delay, Delay-Interval, EMB, Sender's Rate)
        self.observation_space = spaces.Tuple(spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size)), # Loss
                                                spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size)), # Delay (in ms)
                                                spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size)), # Delay-Interval
                                                # spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size)), # EMB
                                                spaces.Box(low = 0, high = np.inf, shape=(1, self.history_size))) # Sender's Rate

        # Initialize all the variables that will be used
        self.num_params = 4
        self.params = np.zeros((1, self.num_params))
        self.params[0] = 50
        self.params[1] = 50
        self.params[2] = 10
        self.params[3] = 30


    def reset(self):
        # Reset all the required variables to start optimization again
        # Reset the state of the environment to the initial state or the starting point from which optimization has to be done
        self.reward = 0

        # After resetting the environment, the current state has to be determined (observed state) and given to the agent
        observedState = (np.zeros((1, self.history_size)),
                         np.zeros((1, self.history_size)),
                         np.zeros((1, self.history_size)), 
                         # np.zeros((1, self.history_size)), 
                         np.zeros((1, self.history_size)))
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
        # self.reward = self.reward + qoe

        # Step 3. Form new state
        newState = (np.zeros((1, self.history_size)),
                        np.zeros((1, self.history_size)),
                        np.zeros((1, self.history_size)), 
                        # np.zeros((1, self.history_size)), 
                        np.zeros((1, self.history_size)))
                        
        return newState, self.reward, self.done, {}