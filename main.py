import gym # gym package
from multiprocessing import Process, freeze_support
import customEnv # package that has custom environment

from stable_baselines.common.policies import MlpPolicy
from stable_baselines import PPO2
from stable_baselines.gail import ExpertDataset

from Dataloader import generate_expert_traj
import numpy as np
import argparse

if __name__=='__main__':
    freeze_support()

    argp = argparse.ArgumentParser()
    argp.add_argument('function',
        help="Training or Testing",
        choices=["dataload", "pretrain", "train", "test"])
    args = argp.parse_args()

    env = gym.make('gymEnv:confEnv-v0') # the registered custom environment with gym

    # Dataloading
    if args.function == 'dataload':
        print("Loading training data..")
        generate_expert_traj(env, './data/MONROE/train', './model/loaded_conf_data')
        print("Loading testing data..")
        generate_expert_traj(env, './data/MONROE/test', './model/loaded_conf_test_data')

    # Pretraining
    elif args.function == 'pretrain':
        pretrain_dataset = ExpertDataset(expert_path='./model/loaded_conf_data.npz', traj_limitation=-1)
        model = PPO2(MlpPolicy, env, verbose = 1) # create the model
        model.pretrain(pretrain_dataset, n_epochs=1000)
        model.save('./model/ConfOptimization_pretrained')

    # Training
    elif args.function == 'train':
        model = PPO2(MlpPolicy, env, verbose = 1) # create the model
        model.learn(total_timesteps = 32000) # train the model for 32000 trajectory steps
        model.save(r'./model/ConfOptimization') # save the trained model
        del model # to delete the local copy of the model

    # Testing
    elif args.function == 'test':
        test_data = np.load('./model/loaded_conf_test_data.npz', allow_pickle=True)
        traj_limit_idx = len(test_data['obs'])
        observations = test_data['obs'][:traj_limit_idx]
        actions = test_data['actions'][:traj_limit_idx]

        model = PPO2.load(r'./model/ConfOptimization_pretrained') # load the trained model
        obs = env.reset() # manually reset the model

        for i, observation in enumerate(observations):
            action, _states = model.predict(observation)
            print('Predicted: ', action, ', Actual: ', actions[i])

    else:
        print("Wrong argument!")