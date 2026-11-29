"""Canonical 24 FPS frame-accurate timeline mapping."""

from __future__ import annotations

from dataclasses import dataclass

from core.config import FilmConfig, ShotConfig


class TimelineError(ValueError):
    """Raised on invalid timeline lookups or boundaries."""


@dataclass(frozen=True)
class ShotSpan:
    """Contiguous global frame interval occupied by one shot."""

    shot_id: str
    start_frame: int
    end_frame: int  # exclusive
    frames: int
    config: ShotConfig

    def contains(self, global_frame: int) -> bool:
        return self.start_frame <= global_frame < self.end_frame


class Timeline:
    """Maps global canonical frame indices to shot spans and local frames."""

    def __init__(self, film: FilmConfig) -> None:
        self.film = film
        self.fps = film.fps
        spans: list[ShotSpan] = []
        cursor = 0
        for shot_cfg in film.shots:
            end = cursor + shot_cfg.frames
            spans.append(
                ShotSpan(
                    shot_id=shot_cfg.id,
                    start_frame=cursor,
                    end_frame=end,
                    frames=shot_cfg.frames,
                    config=shot_cfg,
                )
            )
            cursor = end
        self.spans: tuple[ShotSpan, ...] = tuple(spans)
        self._by_id: dict[str, ShotSpan] = {sp.shot_id: sp for sp in self.spans}
        self.total_frames: int = cursor
        self.duration_sec: float = self.total_frames / float(self.fps)

    def shot_span(self, shot_id: str) -> ShotSpan:
        if shot_id not in self._by_id:
            raise TimelineError(f"Unknown shot id {shot_id!r}")
        return self._by_id[shot_id]

    def resolve_frame(self, global_frame: int) -> tuple[ShotSpan, int]:
        if isinstance(global_frame, bool) or not isinstance(global_frame, int):
            raise TimelineError(f"global_frame must be int, got {type(global_frame).__name__}")
        if global_frame < 0 or global_frame >= self.total_frames:
            raise TimelineError(
                f"global_frame {global_frame} out of range [0, {self.total_frames})"
            )
        for sp in self.spans:
            if sp.contains(global_frame):
                return sp, global_frame - sp.start_frame
        raise TimelineError(f"Frame {global_frame} could not be resolved")

    def frame_to_seconds(self, frame_index: int) -> float:
        return frame_index / float(self.fps)
