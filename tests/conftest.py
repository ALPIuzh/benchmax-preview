"""Only fixtures genuinely shared across subsystems belong here."""

from unittest.mock import Mock

import pytest

from tests.training_helpers import tiny_training_params


@pytest.fixture
def track_environments(monkeypatch):
    def track(game):
        opened = []
        create = game.new_env

        def new_env(*args, **kwargs):
            env = create(*args, **kwargs)
            monkeypatch.setattr(env, "close", Mock(wraps=env.close))
            opened.append(env)
            return env

        monkeypatch.setattr(game, "new_env", new_env)
        return opened

    return track


@pytest.fixture(scope="session")
def _tiny_trained_policy():
    pytest.importorskip("benchmarl")
    from benchmax import load_game
    from benchmax.execution.specs import TrainingSpec
    from benchmax.training import train

    game = load_game("rock_paper_scissors")
    params = tiny_training_params()
    policy = train(game, total_frames=8, seed=7, device="cpu", verbose=False, params=params)
    spec = TrainingSpec.create(
        game="rock_paper_scissors", seed=7, total_frames=8, algorithm_overrides={"params": params}
    )
    return game, policy, spec


@pytest.fixture
def tiny_trained_policy(_tiny_trained_policy, monkeypatch):
    _, policy, _ = _tiny_trained_policy
    # Saving a policy remembers its last artifact. Keep that state local to the test.
    monkeypatch.setattr(policy, "_portable_reference", None)
    return _tiny_trained_policy


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from benchmax.execution import SlurmTarget
    from benchmax.execution.targets.slurm import bridge
    from benchmax.execution.targets.slurm.service import SlurmJobService

    target = SlurmTarget(python=sys.executable, workspace=str(tmp_path), runs=str(tmp_path / "scratch"),
                         artifacts=str(tmp_path / "retained"), account="team", poll_seconds=0.001)
    commands = []
    state = {"value": "PENDING", "id": "123"}

    def run(command, **kwargs):
        commands.append((command, kwargs))

        if command[0] == "sbatch":
            return SimpleNamespace(stdout=state["id"] + ";cluster\n", stderr="", returncode=0)

        if command[0] == "sacct":
            return SimpleNamespace(stdout=f"{state['id']}|{state['value']}|0:0\n", stderr="", returncode=0)

        if command[0] == "scancel":
            state["value"] = "CANCELLED"
            return SimpleNamespace(stdout="", stderr="", returncode=0)

        pytest.fail(f"unexpected command: {command}")

    monkeypatch.setattr(bridge.subprocess, "run", run)
    monkeypatch.setattr("platform.platform", lambda: "test-login")

    class DirectBridgeService(SlurmJobService):
        def _request(self, operation, **fields):
            return bridge.dispatch({"schema_version": 1, "operation": operation, "target": self.target.to_document(),
                                    "source_digest": bridge.package_fingerprint(), **fields})

    service = DirectBridgeService(target)
    monkeypatch.setattr(SlurmTarget, "service", lambda self: DirectBridgeService(self))
    return SimpleNamespace(target=target, service=service, commands=commands, state=state)
