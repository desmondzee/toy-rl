"""Gym registrations for toy-rl tasks (discovered by the ``isaaclab`` CLI via entry points).

Every sub-package of ``toy_rl.tasks`` is imported automatically, so adding a task is just
dropping a new package in here that calls ``gym.register`` in its ``__init__``.
"""

import importlib
import pkgutil

for _m in pkgutil.iter_modules(__path__):
    if _m.ispkg:
        importlib.import_module(f"{__name__}.{_m.name}")
