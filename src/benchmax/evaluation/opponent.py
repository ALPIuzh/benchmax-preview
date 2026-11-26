"""Evaluate a policy by playing complete episodes against a reference opponent."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from random import Random
from typing import Any, Protocol, runtime_checkable

import numpy as np

from benchmax._rollout import sample_actions
from benchmax.core import Game, GameInstance
from benchmax.evaluation._base import IncompatibleEvaluatorError, require_undiscounted
from benchmax.policy import PolicyProfile, _as_policy_profile
from benchmax.seeding import SEED_SCHEME, derive_seed, python_generator, validate_seed
from benchmax.types import Action, Player


@runtime_checkable
class OpponentSession(Protocol):
    """An opponent opened for one game; :meth:`close` releases it when the evaluation ends.

    Attributes:
        name: Short identifier reported with the metrics.
    """

    name: str
    is_perfect: bool

    def act(self, env: GameInstance, rows: Sequence[int], rngs: Sequence[Random]) -> list[Action]:
        """Return one move for each row in ``rows``, in the same order.

        Each of these rows has exactly one acting player. ``rngs[i]`` is the
        random stream of the episode in ``rows[i]``. It breaks ties between
        equally good moves the same way at any batch size.
        """

        ...

    def game_value(self) -> Mapping[Player, float] | None:
        """Exact initial game values, or None when the opponent cannot provide them.

        A backend providing values must validate that the game is zero-sum.
        ``is_perfect`` additionally guarantees optimal play under the configured
        search budget. Only both guarantees enable solver-bound metrics.
        """
        ...

    def close(self) -> None:
        """Release the opponent's engine or process. Called once when the evaluation ends."""
        ...


@runtime_checkable
class Opponent(Protocol):
    """Configuration of a reference opponent, opened once per evaluation."""

    def open(self, game: Game) -> OpponentSession:
        """Validate ``game`` and start the opponent for it.

        Raises:
            IncompatibleEvaluatorError: If the opponent cannot play ``game``.
        """

        ...


class OpponentEvaluator:
    """Play each selected policy seat against a fixed opponent.

    Reports sampled undiscounted returns and their standard errors. Win, draw
    and loss rates interpret positive, zero and negative episode returns as
    outcomes, so use games with rewards following that convention. These are
    opponent-specific match results. Perfect opponents with exact game values
    additionally provide sampled exploitability lower bounds, never exact
    exploitability. The backend must validate zero-sum semantics for those bounds.

    Supports sequential two-player games.
    """

    def __init__(
        self, *, opponent: Opponent, seats: Sequence[Player] | None = None, episodes: int = 1_000,
        batch_size: int = 128, seed: int = 0,
    ) -> None:
        if not isinstance(opponent, Opponent):
            raise TypeError(f"opponent must implement the Opponent protocol; got {type(opponent).__name__}")

        for name, value, minimum in (("episodes", episodes, 2), ("batch_size", batch_size, 1)):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        if seats is not None and (not seats or len(set(seats)) != len(seats)):
            raise ValueError("seats must list distinct players")

        self.opponent, self.episodes, self.batch_size = opponent, episodes, batch_size
        self.seats = None if seats is None else tuple(seats)
        self.seed = validate_seed(seed)

    def evaluate(self, game: Game, policy_profile: PolicyProfile) -> dict[str, Any]:
        """Play the profile against the opponent from each seat and report the match results.

        Returns:
            ``win_rates``, ``draw_rates`` and ``loss_rates`` for each seat the profile played, and the exact
            ``game_value`` when a perfect opponent provides it.

        Raises:
            IncompatibleEvaluatorError: If the game is discounted, simultaneous, or not a two-player game.
        """
        require_undiscounted(game, "OpponentEvaluator")
        if len(game.players) != 2 or game.is_simultaneous:
            raise IncompatibleEvaluatorError(
                f"OpponentEvaluator serves sequential two-player games; {game.name!r} is not one"
            )

        seats = game.players if self.seats is None else self.seats
        if not set(seats) <= set(game.players):
            raise ValueError(f"seats {seats} are not players of {game.name!r}")

        with contextlib.closing(self.opponent.open(game)) as session:
            profile = _as_policy_profile(policy_profile)
            value = session.game_value() if session.is_perfect else None
            if value is not None:
                if set(value) != set(game.players) or not all(np.isfinite(v) for v in value.values()):
                    raise ValueError("exact game values must contain one finite value per player")

                if not np.isclose(sum(value.values()), 0.0, rtol=0, atol=1e-12):
                    raise ValueError("solver bounds require zero-sum game values")

            returns = {seat: self._play(game, profile, session, seat) for seat in seats}

        metrics: dict[str, Any] = {
            "opponent": session.name,
            "seats": list(seats),
            "is_perfect": session.is_perfect,
            "game_value": None if value is None else dict(value),
            "expected_returns": {seat: float(r.mean()) for seat, r in returns.items()},
            "win_rates": {seat: float((r > 0).mean()) for seat, r in returns.items()},
            "draw_rates": {seat: float((r == 0).mean()) for seat, r in returns.items()},
            "loss_rates": {seat: float((r < 0).mean()) for seat, r in returns.items()},
            "return_standard_errors": {
                seat: float(r.std(ddof=1) / np.sqrt(self.episodes)) for seat, r in returns.items()
            },
        }
        if value is not None:
            # These are minimax shortfalls, not individual unilateral-deviation
            # improvements. Their sum lower-bounds two-player zero-sum NashConv.
            gaps = {seat: float(value[seat] - r.mean()) for seat, r in returns.items()}
            bound = sum(gaps.values())
            error = float(np.sqrt(sum(r.var(ddof=1) for r in returns.values()) / self.episodes))
            metrics.update({
                "solver_player_gaps": gaps, "solver_nash_conv": bound, "solver_exploitability": bound / 2,
                "solver_exploitability_standard_error": error / 2,
            })

        return {**metrics, "episodes_per_seat": self.episodes, "seed": self.seed, "seed_scheme": SEED_SCHEME}

    def _play(self, game: Game, profile: PolicyProfile, session: OpponentSession, seat: Player) -> np.ndarray:
        """Return the policy's undiscounted return in each episode played from ``seat``."""
        returns = np.zeros(self.episodes)
        opponent = next(player for player in game.players if player != seat)
        for start in range(0, self.episodes, self.batch_size):
            stop = min(start + self.batch_size, self.episodes)
            indices = range(start, stop)
            with contextlib.closing(game.new_env(batch_size=len(indices))) as env:
                step = env.reset(seed=[derive_seed(self.seed, "match", seat, "env", i) for i in indices])
                policy_rngs = [python_generator(derive_seed(self.seed, "match", seat, "policy", i)) for i in indices]
                opponent_rngs = [python_generator(derive_seed(self.seed, "match", seat, "opponent", i)) for i in indices]

                for _ in range(game.max_episode_steps):
                    active = ~step.terminated
                    if not active.any():
                        break

                    if np.any(active & step.truncated):
                        raise ValueError("OpponentEvaluator requires complete episodes; environment truncated")

                    opponent_rows = np.flatnonzero(active & step.players_to_act[opponent])
                    actions = sample_actions(game, profile, step, policy_rngs, players=(seat,), mask=active)
                    if len(opponent_rows):
                        moves = session.act(env, opponent_rows, [opponent_rngs[i] for i in opponent_rows])
                        for row, move in zip(opponent_rows, moves, strict=True):
                            actions[opponent][row] = move

                    step = env.step(actions, mask=active)
                    returns[start:stop] += np.where(active, step.rewards[seat], 0.0)

                if not step.terminated.all():
                    raise ValueError("OpponentEvaluator requires episodes to terminate within max_episode_steps")
        return returns
