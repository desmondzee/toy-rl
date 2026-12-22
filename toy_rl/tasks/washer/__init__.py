"""A front-loading washing machine that learns to walk across the laundry room using only its drum."""

import gymnasium as gym

from . import agents

gym.register(
    id="Toy-Washer-Walk",
    entry_point=f"{__name__}.env:WasherWalkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WasherWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WasherPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
