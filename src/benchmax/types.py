"""Type aliases shared by the game and policy interfaces."""

from typing import TypeAlias

import numpy as np

Player: TypeAlias = int
Action: TypeAlias = int
Observation: TypeAlias = tuple[float, ...]
ObservationSpace: TypeAlias = tuple[int, ...]
ActionSpace: TypeAlias = tuple[Action, ...]

Info: TypeAlias = dict[str, np.ndarray]
Observations: TypeAlias = dict[Player, np.ndarray]
Rewards: TypeAlias = dict[Player, np.ndarray]
PlayerMasks: TypeAlias = dict[Player, np.ndarray]
LegalActionMasks: TypeAlias = dict[Player, np.ndarray]
