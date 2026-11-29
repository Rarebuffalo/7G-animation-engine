"""Process-tree memory telemetry using Linux /proc/<pid>/smaps_rollup (PSS & RSS)."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MemorySample:
    peak_pss_mb: float
    peak_rss_mb: float
    max_processes: int


def _read_proc_children_map() -> dict[int, list[int]]:
    """Build parent_pid -> [child_pids] map from /proc."""
    children: dict[int, list[int]] = {}
    proc_root = Path("/proc")
    if not proc_root.exists():
        return children
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            if len(fields) >= 2:
                ppid = int(fields[1])
                children.setdefault(ppid, []).append(pid)
        except OSError:
            continue
    return children


def _collect_tree_pids(root_pid: int) -> list[int]:
    children = _read_proc_children_map()
    seen: list[int] = []
    stack = [root_pid]
    visited: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in visited:
            continue
        visited.add(pid)
        seen.append(pid)
        stack.extend(children.get(pid, ()))
    return seen


def _read_pid_pss_rss_kb(pid: int) -> tuple[int, int]:
    """Read (pss_kb, rss_kb) for a single PID from /proc/<pid>/smaps_rollup or status."""
    rollup = Path(f"/proc/{pid}/smaps_rollup")
    pss_kb = 0
    rss_kb = 0
    try:
        for line in rollup.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Pss:"):
                pss_kb = int(line.split()[1])
            elif line.startswith("Rss:"):
                rss_kb = int(line.split()[1])
        if rss_kb > 0 or pss_kb > 0:
            return pss_kb, rss_kb
    except OSError:
        pass

    status = Path(f"/proc/{pid}/status")
    try:
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
                return rss_kb, rss_kb
    except OSError:
        pass
    return 0, 0


def sample_process_tree_kb(root_pid: int) -> tuple[int, int, int]:
    """Return concurrent aggregate (total_pss_kb, total_rss_kb, process_count) for root_pid tree."""
    pids = _collect_tree_pids(root_pid)
    total_pss = 0
    total_rss = 0
    alive = 0
    for pid in pids:
        pss, rss = _read_pid_pss_rss_kb(pid)
        if rss > 0 or pss > 0:
            total_pss += pss
            total_rss += rss
            alive += 1
    return total_pss, total_rss, alive


class ProcessTreeMonitor:
    """Polls concurrent aggregate PSS and RSS across parent, workers, and FFmpeg."""

    def __init__(self, root_pid: int | None = None, interval_sec: float = 0.05) -> None:
        self.root_pid = root_pid or os.getpid()
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_pss_kb = 0
        self._peak_rss_kb = 0
        self._max_procs = 1

    def _sample_once(self) -> None:
        pss_kb, rss_kb, n_procs = sample_process_tree_kb(self.root_pid)
        if pss_kb > self._peak_pss_kb:
            self._peak_pss_kb = pss_kb
        if rss_kb > self._peak_rss_kb:
            self._peak_rss_kb = rss_kb
        if n_procs > self._max_procs:
            self._max_procs = n_procs

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> ProcessTreeMonitor:
        self._sample_once()
        self._thread = threading.Thread(target=self._run, name="7g-mem-monitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample_once()

    def result(self) -> MemorySample:
        return MemorySample(
            peak_pss_mb=round(self._peak_pss_kb / 1024.0, 2),
            peak_rss_mb=round(self._peak_rss_kb / 1024.0, 2),
            max_processes=self._max_procs,
        )
