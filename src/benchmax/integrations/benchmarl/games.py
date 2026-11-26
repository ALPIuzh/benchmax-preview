"""Load named tasks from BenchMARL's registry."""

from importlib.util import find_spec

from benchmax.integrations.benchmarl.task import BenchMARLTaskGame
from benchmax.providers import require_provider


def available_entries() -> list[str]:
    from benchmarl.environments import task_config_registry

    return sorted(name.replace("/", ".", 1) for name in task_config_registry)


def base_config(entry: str) -> dict[str, object]:
    if "." not in entry:
        raise ValueError("BenchMARL game names use benchmarl.<environment>.<task>")
    return {"_target_": "benchmax.integrations.benchmarl.games.load_task_game", "provider": "benchmarl",
            "name": entry, "_fixed_": ["provider", "name"], "evaluator": None}


def availability_error(config) -> str | None:
    name = config["name"]
    module = config.get("dependency")
    if module is None:
        return None
    try:
        if find_spec(module) is not None:
            return None
    except (ImportError, ValueError):
        pass
    requirement = config.get("requirement") or module
    return f"BenchMARL task {name!r} requires {requirement}"


def load_task_game(
    *, name, provider="benchmarl", params=None, evaluator=None, description="", dependency=None, requirement=None,
) -> BenchMARLTaskGame:
    require_provider(provider)
    error = availability_error({"name": name, "dependency": dependency, "requirement": requirement})
    if error is not None:
        raise ModuleNotFoundError(error)

    from benchmarl.environments import task_config_registry

    preset = task_config_registry.get(name.replace(".", "/", 1))
    if preset is None:
        raise ValueError(f"the installed BenchMARL has no task {name!r}")
    task = preset.get_from_yaml()
    if params:
        task = preset.get_task(task.config | dict(params))
    description = description or getattr(task, "description", "")
    return BenchMARLTaskGame.from_task(task, name=f"benchmarl.{name}", evaluator=evaluator, description=description)
