"""Environment adapters: one interface for every world we learn from."""

from .base import EnvironmentAdapter
from .gym import GymAdapter, collect_gym_episodes
from .toy import ToyLinearEnv, collect_episodes

__all__ = ["EnvironmentAdapter", "GymAdapter", "collect_gym_episodes", "ToyLinearEnv", "collect_episodes"]
