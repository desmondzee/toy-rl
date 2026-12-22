"""A bed-slinger 3D printer that learns to walk across the desk using only its printer axes."""

import gymnasium as gym

from . import agents

gym.register(
    id="Toy-Bedslinger-Walk",
    entry_point=f"{__name__}.env:BedslingerWalkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:BedslingerWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BedslingerPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
