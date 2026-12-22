"""A motorised fridge that walks to goal points by rocking on its levelling feet and swinging its door."""

import gymnasium as gym

from . import agents

gym.register(
    id="Toy-Fridge-Walk",
    entry_point=f"{__name__}.env:FridgeWalkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:FridgeWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FridgePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
