"""Lightweight execution profiles, cooperative Linux scheduling hints, and safe cancellation."""

from __future__ import annotations

import os
import signal
import threading
from dataclasses import dataclass
from typing import Any


class RenderCancelledError(KeyboardInterrupt):
    """Raised on cooperative SIGINT/SIGTERM cancellation so temp files clean up safely."""


@dataclass(frozen=True)
class ExecutionProfile:
    """Resource-aware execution profile tailored to laptop constraints."""

    name: str
    workers: int = 1
    memory_target_mb: float = 2560.0
    pose_cache_max_entries: int = 2
    min_avail_ram_warn_mb: float = 768.0
    default_nice: int = 0
    graceful_cancel: bool = True


EXECUTION_PROFILES: dict[str, ExecutionProfile] = {
    "laptop": ExecutionProfile(
        name="laptop",
        workers=1,
        memory_target_mb=2560.0,
        pose_cache_max_entries=2,
        min_avail_ram_warn_mb=768.0,
        default_nice=5,
        graceful_cancel=True,
    ),
    "laptop_burst": ExecutionProfile(
        name="laptop_burst",
        workers=2,
        memory_target_mb=2560.0,
        pose_cache_max_entries=2,
        min_avail_ram_warn_mb=768.0,
        default_nice=5,
        graceful_cancel=True,
    ),
}


def resolve_execution_profile(name: str = "laptop") -> ExecutionProfile:
    prof = EXECUTION_PROFILES.get(name)
    if prof is None:
        raise ValueError(f"Unknown execution profile {name!r}; expected one of {sorted(EXECUTION_PROFILES)}")
    return prof


def apply_cooperative_niceness(nice_increment: int) -> int | None:
    """Optionally raise Linux scheduling niceness cleanly without requiring elevated privileges."""
    inc = max(0, int(nice_increment))
    if inc == 0 or not hasattr(os, "nice"):
        return None
    try:
        return int(os.nice(inc))
    except OSError:
        return None


class CancellationController:
    """Thread-safe cooperative cancellation token optionally bridged to SIGINT/SIGTERM."""

    def __init__(self, *, install_signals: bool = False) -> None:
        self._event = threading.Event()
        self._install_signals = bool(install_signals)
        self._prev_handlers: dict[int, Any] = {}

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self, context: str = "") -> None:
        if self._event.is_set():
            detail = f" ({context})" if context else ""
            raise RenderCancelledError(f"Render safely cancelled{detail}; completed shots preserved.")

    def _on_signal(self, signum: int, _frame: Any) -> None:
        self.cancel()

    def __enter__(self) -> CancellationController:
        if self._install_signals and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    self._prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, self._on_signal)
                except (ValueError, OSError):
                    pass
        return self

    def __exit__(self, *_exc: object) -> None:
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()
