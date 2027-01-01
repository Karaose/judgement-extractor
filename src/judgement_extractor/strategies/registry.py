from __future__ import annotations

from .base import JudgementStrategy
from .basic_pitch import BasicPitchStrategy, extract_basic_pitch
from .game import GameStrategy, extract_game, extract_game_onnx
from .some import SomeStrategy, extract_some
from .yin import YinStrategy, extract_yin

STRATEGIES: dict[str, JudgementStrategy] = {
    strategy.name: strategy
    for strategy in (
        BasicPitchStrategy(),
        GameStrategy(),
        SomeStrategy(),
        YinStrategy(),
    )
}

STRATEGY_NAMES: tuple[str, ...] = tuple(STRATEGIES.keys())


def get_strategy(name: str) -> JudgementStrategy:
    try:
        return STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown judgement strategy: {name!r}") from exc


__all__ = [
    "BasicPitchStrategy",
    "GameStrategy",
    "JudgementStrategy",
    "STRATEGIES",
    "STRATEGY_NAMES",
    "SomeStrategy",
    "YinStrategy",
    "extract_basic_pitch",
    "extract_game",
    "extract_game_onnx",
    "extract_some",
    "extract_yin",
    "get_strategy",
]
