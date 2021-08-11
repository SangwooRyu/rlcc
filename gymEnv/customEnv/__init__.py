from gym.envs.registration import register

register(
     id='confEnv-v0',
     entry_point='customEnv.envs:confEnv',
)