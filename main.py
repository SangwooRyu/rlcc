import gym # gym package
from multiprocessing import Process, freeze_support
import customEnv # package that has custom environment

from stable_baselines.common.policies import MlpPolicy
from stable_baselines import PPO2
from stable_baselines.gail import ExpertDataset

from VmeetingDataloader import generate_expert_traj
import numpy as np
import matplotlib.pyplot as plt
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
        generate_expert_traj(env, './data/Vmeeting/Vmeeting_data_1.json', './model/loaded_conf_data')
        print("Loading testing data..")
        generate_expert_traj(env, './data/Vmeeting/Vmeeting_data_2_test.json', './model/loaded_conf_test_data')

    # Pretraining
    elif args.function == 'pretrain':
        pretrain_dataset = ExpertDataset(expert_path='./model/loaded_conf_data.npz', traj_limitation=-1)
        model = PPO2(MlpPolicy, env, verbose = 1) # create the model
        model.pretrain(pretrain_dataset, n_epochs=1000)
        model.save('./model/ConfOptimization_pretrained')

    # Training
    elif args.function == 'train':
        model = PPO2(MlpPolicy, env, verbose = 1, tensorboard_log="./model/log/ppo2_conf_train_tensorboard/") # create the model
        model.learn(total_timesteps = 32000) # train the model for 32000 trajectory steps
        model.save(r'./model/ConfOptimization') # save the trained model
        del model # to delete the local copy of the model

    # Testing
    elif args.function == 'test':
        test_data = np.load('./model/loaded_conf_test_data.npz', allow_pickle=True)
        traj_limit_idx = len(test_data['obs'])
        observations = test_data['obs'][:traj_limit_idx]
        actions = test_data['actions'][:traj_limit_idx]
        episode_starts = test_data['episode_starts'][:traj_limit_idx]

        model = PPO2.load(r'./model/ConfOptimization_pretrained') # load the trained model
        obs = env.reset() # manually reset the model

        predicted_action = []
        accuracy = 0
        num_episodes = 0

        for i, observation in enumerate(observations):
            action, _states = model.predict(observation)
            predicted_action.append(action)
            if action == actions[i][0]:
                accuracy += 1
            if episode_starts[i]:
                num_episodes += 1
            # print('Predicted: ', action, ', Actual: ', actions[i])

        accuracy = 100 * (accuracy / len(predicted_action))
        print('Accuracy: ', accuracy)

        x = range(0, len(observations))
        y_loss = []
        y_delay = []
        y_delayInterval = []
        y_senderRate = []

        for observation in observations:
            # print(observation)
            y_loss.append(observation[0])
            y_delay.append(observation[5])
            y_delayInterval.append(observation[10])
            y_senderRate.append(observation[15])

        def plot_state_and_action(subplot_size, x, y1, y2, y1_label, y2_label, y1_color, y2_color, title):
            ax1 = plt.subplot(subplot_size[0], subplot_size[1], subplot_size[2])
            ax1.set_ylabel(y1_label, color=y1_color)
            ax1.plot(x, y1, color=y1_color, linewidth=1)
            ax1.tick_params(axis='y', labelcolor=y1_color)

            ax2 = ax1.twinx()
            ax2.set_ylabel(y2_label, color=y2_color)
            ax2.plot(x, y2, color=y2_color, linewidth=0.5)
            ax2.tick_params(axis='y', labelcolor=y2_color)

            plt.title(title)

        plot_state_and_action((4, 1, 1), x, y_loss, predicted_action, 'loss', 'action', 'r', 'k', 'Loss and Predicted Action')
        plot_state_and_action((4, 1, 2), x, y_delay, predicted_action, 'delay', 'action', 'g', 'k', 'Delay and Predicted Action')
        plot_state_and_action((4, 1, 3), x, y_delayInterval, predicted_action, 'delay interval', 'action', 'b', 'k', 'Delay Interval and Predicted Action')
        plot_state_and_action((4, 1, 4), x, y_senderRate, predicted_action, 'sender rate', 'action', 'c', 'k', 'Sender\'s Rate and Predicted Action')

        plt.tight_layout()
        plt.show()

    else:
        print("Wrong argument!")