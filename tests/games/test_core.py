from collections.abc import Mapping

import numpy as np
import pytest

from benchmax import Evaluator, Game, GameInstance, PolicyProfile, TimeStep
from benchmax.types import Rewards


class DummyEvaluator:
    def evaluate(self, game: "DummyGame", policy_profile: PolicyProfile) -> dict[str, object]:
        mask = np.ones((1, 2), dtype=bool)
        probabilities = policy_profile(0, np.zeros((1, 1)), (0, 1), mask)
        assert game.name == "dummy"
        return {"probability_of_action_1": float(probabilities[0, 1])}


_DUMMY_EVALUATOR = DummyEvaluator()


class DummyGame(Game):
    def __init__(
        self, evaluator: Evaluator["DummyGame"] | None = _DUMMY_EVALUATOR, discount: float | None = None
    ) -> None:
        super().__init__(
            name="dummy", players=(0, 1), observation_spaces={0: (1,), 1: (1,)}, action_spaces={0: (0, 1), 1: (0, 1)},
            is_fully_observable=True, is_simultaneous=False, evaluator=evaluator, discount=discount
        )

    def new_env(self, batch_size: int = 1) -> GameInstance:
        return DummyGameInstance(self, batch_size)


class DummyGameInstance(GameInstance):
    def __init__(self, game: Game, batch_size: int) -> None:
        super().__init__(game, batch_size)
        self.steps = 0
        self._started = np.zeros(batch_size, dtype=bool)

    def _time_step(self, rewards: Rewards) -> TimeStep:
        return TimeStep(
            observations={0: np.zeros((self.batch_size, 1))},
            rewards=rewards,
            players_to_act={0: self._started.copy()},
            legal_action_masks={0: np.repeat(self._started[:, None], 2, axis=1)},
            terminated=~self._started,
            truncated=np.zeros(self.batch_size, dtype=bool),
            info={},
        )

    def reset(self, seed: int | None = None, *, mask: np.ndarray | None = None) -> TimeStep:
        del seed
        rows = self._row_mask(mask)
        self.steps = 0
        self._started[rows] = True
        return self._time_step(self._zero_rewards())

    def step(self, actions: Mapping[int, np.ndarray], *, mask: np.ndarray | None = None) -> TimeStep:
        rows = self._row_mask(mask)
        actions = self._action_batches(actions)
        assert self._started[rows].all()
        assert np.all(actions[0][rows] == 1)
        self.steps += 1
        self._started[rows] = False
        rewards = self._zero_rewards()
        rewards[0][rows] = 1.0
        rewards[1][rows] = -1.0
        return self._time_step(rewards)


def test_abstract_interfaces_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        Game(  # type: ignore[abstract]
            name="abstract", players=(), observation_spaces={}, action_spaces={},
            is_fully_observable=True, is_simultaneous=False,
        )

    with pytest.raises(TypeError):
        GameInstance(DummyGame())  # type: ignore[abstract]


@pytest.mark.parametrize("discount", (-0.1, 1.0))
def test_discount_must_lie_in_the_unit_interval(discount: float) -> None:
    with pytest.raises(ValueError, match=r"discount must lie in \[0, 1\)"):
        DummyGame(discount=discount)


def test_batch_axis_and_row_masks_are_part_of_the_core_contract() -> None:
    env = DummyGame().new_env(batch_size=3)
    time_step = env.reset(mask=np.array([True, False, True]))

    assert env.batch_size == 3
    assert time_step.batch_size == 3
    np.testing.assert_array_equal(time_step.players_to_act[0], [True, False, True])

    time_step = env.step({0: np.array([1, 0, 1]), 1: np.array([0, 0, 0])}, mask=np.array([True, False, False]))
    np.testing.assert_array_equal(time_step.rewards[0], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(time_step.terminated, [True, True, False])


def test_batched_actions_have_one_shared_validation_path() -> None:
    env = DummyGame().new_env(batch_size=2)
    env.reset()

    with pytest.raises(ValueError, match="exactly players"):
        env.step({})

    with pytest.raises(ValueError, match="shape"):
        env.step({0: np.array([1]), 1: np.array([0])})

    with pytest.raises(TypeError, match="integers"):
        env.step({0: np.array([1.0, 1.0]), 1: np.array([0, 0])})


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_batch_size_must_be_a_positive_integer(batch_size: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        DummyGame().new_env(batch_size=batch_size)  # type: ignore[arg-type]


def test_evaluate_accepts_a_bare_batched_callable() -> None:
    def uniform_policy_profile(
        player: int, observations: np.ndarray, action_space: tuple[int, ...], legal_action_mask: np.ndarray
    ) -> np.ndarray:
        del player, observations, action_space
        probabilities = legal_action_mask.astype(float)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    assert DummyGame().evaluate(uniform_policy_profile) == {"probability_of_action_1": 0.5}
    assert DummyGame().evaluate(PolicyProfile(uniform_policy_profile)) == {"probability_of_action_1": 0.5}


def test_evaluate_normalizes_before_delegating_to_the_game() -> None:
    received: list[object] = []

    def uniform_policy_profile(
        player: int, observations: np.ndarray, action_space: tuple[int, ...], legal_action_mask: np.ndarray
    ) -> np.ndarray:
        del player, observations, action_space
        probabilities = legal_action_mask.astype(float)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    class RecordingEvaluator:
        def evaluate(self, game: DummyGame, policy_profile: PolicyProfile) -> dict[str, object]:
            assert isinstance(game, DummyGame)
            received.append(policy_profile)
            return {}

    game = DummyGame(evaluator=RecordingEvaluator())
    game.evaluate(uniform_policy_profile)
    game.evaluate(PolicyProfile(uniform_policy_profile))

    assert len(received) == 2
    assert all(isinstance(profile, PolicyProfile) for profile in received)


def test_a_game_needs_only_dynamics_and_may_omit_an_evaluator() -> None:
    class GameWithoutEvaluate(Game):
        def __init__(self) -> None:
            super().__init__(
                name="incomplete", players=(0,), observation_spaces={0: (1,)}, action_spaces={0: (0, 1)},
                is_fully_observable=True, is_simultaneous=False,
            )

        def new_env(self, batch_size: int = 1) -> GameInstance:
            raise NotImplementedError

    game = GameWithoutEvaluate()

    with pytest.raises(NotImplementedError, match="no evaluator"):
        game.evaluate(lambda p, o, a, m: np.ones_like(m, dtype=float) / m.shape[1])
