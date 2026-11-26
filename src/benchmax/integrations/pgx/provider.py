"""Expose the game inventory supported by PGX's public factory."""


def available_entries() -> list[str]:
    import pgx

    return sorted(pgx.available_envs())


def base_config(entry: str) -> dict[str, object]:
    return {"_target_": "benchmax.integrations.pgx.game.PGXGame", "pgx_name": entry,
            "is_fully_observable": "???",
            "_fixed_": ["pgx_name"], "evaluator": None}
