# RL_CongestionController

Baseline for RL Congestion Controller

- Install Environment

```shell
conda env create -f environmnet.yml
conda activate RL
pip install -e gymEnv
```

- Load Data
```shell
python main.py dataload
```

- Pretrain
```shell
python main.py pretrain
```

- Train
```shell
python main.py train
```

- Test
```shell
python main.py test
```

- Test Server
```shell
# This runs an API server that gets current observation and returns selected action (POST method)
python server.py
```


## Design

### Observation Space

Make spaces.Box 1d-array with size observation_type_number * history_size (because stable_baselines flattens input)

- Loss: [[0, inf)] * history_size

- Delay: [[0, inf)] * history_size

- Jitter: [[0, inf)] * history_size

- Sender's Rate: [[0, inf)] * history_size

### Action Space

- [0, 1, 2, 8, 9, 10], layer index from JVB

### Reward

- QoE from [OnRL paper](https://dl.acm.org/doi/10.1145/3372224.3419186)

## Referred article

- https://medium.com/data-science-from-signify-research-eindhoven/what-why-and-how-to-build-a-custom-environment-using-openai-gym-for-reinforcement-learning-rl-76c951d75af3

- https://towardsdatascience.com/beginners-guide-to-custom-environments-in-openai-s-gym-989371673952
