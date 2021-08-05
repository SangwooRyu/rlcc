import gym # gym package
import customEnv # package that has custom environment
# from stable_baselines import PPO2

# Training

env = gym.make(r'confEnv')

'''
model = PPO2(MlpPolicy, env, verbose = 1) # create the model
model.learn(total_timesteps = 32000) # train the model for 32000 trajectory steps
model.save(r'/model/TruckOptimization') # save the trained model
del model # to delete the local copy of the model
'''

# Testing

'''
model = PPO2.load(r'/model/TruckOptimization') # load the trained 
                                                 model
obs = env.reset() # manually reset the model
action, _states = model.predict(obs)
obs, reward, done, info = env.step(action) 
'''