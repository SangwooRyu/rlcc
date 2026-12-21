# RL-based Congestion Control (RLCC)

Baseline for RL Congestion Controller

- Install Environment (Please manually install if some packages are missed)

```shell
conda env create -f environment.yml
conda activate torch
pip install -e gymEnv
```

- Training Server
```shell
# This runs an API server that gets current observation, trains model, and returns selected action (POST method /predict)
# Send GET /terminate to safely save/terminate result
python train_server.py --numParticipant=(Optional)4 --pretrained='(Optional)MODEL_PATH'
```

- Test Server
```shell
# This runs an API server that gets current observation and returns selected action (POST method /predict)
# Send GET /terminate to safely save/terminate result
python predict_server.py --model='MODEL_PATH'
```


## Design

### Observation Space

Make spaces.Box 1d-array with size observation_type_number * history_size (because stable_baselines flattens input)

- Loss: [[0, inf)] * history_size

- Delay: [[0, inf)] * history_size

- Jitter: [[0, inf)] * history_size

- Sender's Rate: [[0, inf)] * history_size

### Action Space

- [0, 1, 2, 8, 9, 10, 16, 17, 18], layer index from JVB

### Reward

- QoE from [OnRL paper](https://dl.acm.org/doi/10.1145/3372224.3419186)

## Referred article

- https://medium.com/data-science-from-signify-research-eindhoven/what-why-and-how-to-build-a-custom-environment-using-openai-gym-for-reinforcement-learning-rl-76c951d75af3

- https://towardsdatascience.com/beginners-guide-to-custom-environments-in-openai-s-gym-989371673952

- https://github.com/MorvanZhou/pytorch-A3C

## Related Repositories

- [rlcc-adv](https://github.com/SangwooRyu/rlcc-adv)
- [rlcc-noms](https://github.com/SangwooRyu/rlcc-noms)
