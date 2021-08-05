from gym.envs.registration import register

register(
     id='confEnv',
     entry_point='customEnv.envs:confEnv',
)