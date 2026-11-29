"""Shared path resolution helpers for 7G CLI tools."""

from __future__ import annotations

from pathlib import Path

from core.config import FilmConfig, load_film_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_film(film_arg: str) -> FilmConfig:
    candidate = Path(film_arg)
    if candidate.exists():
        return load_film_config(candidate)
    in_films = REPO_ROOT / "films" / film_arg
    return load_film_config(in_films)
