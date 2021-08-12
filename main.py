import gym # gym package
import customEnv # package that has custom environment

from stable_baselines.common.policies import MlpPolicy
from stable_baselines.common.vec_env import DummyVecEnv
from stable_baselines import PPO2

import argparse

argp = argparse.ArgumentParser()
argp.add_argument('function',
    help="Training or Testing",
    choices=["train", "test"])
args = argp.parse_args()

print(args.function)

env = gym.make('gymEnv:confEnv-v0') # the registered custom environment with gym
env = DummyVecEnv([lambda: env]) # vectorization of the environment for running parallely on multiple cores, by default it is 1

# Training
if args.function == 'train':
    model = PPO2(MlpPolicy, env, verbose = 1) # create the model
    model.learn(total_timesteps = 32000) # train the model for 32000 trajectory steps
    model.save(r'./model/ConfOptimization') # save the trained model
    del model # to delete the local copy of the model

# Testing
elif args.function == 'test':
    model = PPO2.load(r'./model/ConfOptimization') # load the trained model
    obs = env.reset() # manually reset the model
    action, _states = model.predict(obs)
    obs, reward, done, info = env.step(action)

else:
    print("Wrong argument!")