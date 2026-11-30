"""Process-tree memory telemetry using Linux /proc/<pid>/smaps_rollup (PSS & RSS)."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SystemMemorySample:
    mem_total_mb: float
    mem_available_mb: float
    swap_total_mb: float
    swap_free_mb: float
    swap_used_mb: float


@dataclass(frozen=True)
class MemorySample:
    peak_pss_mb: float
    peak_rss_mb: float
    max_processes: int
    min_system_avail_mb: float = 0.0
    peak_swap_used_mb: float = 0.0


def sample_system_memory_mb() -> SystemMemorySample:
    """Read host RAM availability and swap usage from /proc/meminfo."""
    meminfo = Path("/proc/meminfo")
    vals: dict[str, int] = {}
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(":", 1)
            if len(parts) != 2:
                continue
            tokens = parts[1].strip().split()
            if tokens and tokens[0].isdigit():
                vals[parts[0]] = int(tokens[0])
    except OSError:
        return SystemMemorySample(0.0, 0.0, 0.0, 0.0, 0.0)

    mem_total = vals.get("MemTotal", 0)
    mem_avail = vals.get("MemAvailable", vals.get("MemFree", 0))
    swap_total = vals.get("SwapTotal", 0)
    swap_free = vals.get("SwapFree", swap_total)
    swap_used = max(0, swap_total - swap_free)
    return SystemMemorySample(
        mem_total_mb=round(mem_total / 1024.0, 2),
        mem_available_mb=round(mem_avail / 1024.0, 2),
        swap_total_mb=round(swap_total / 1024.0, 2),
        swap_free_mb=round(swap_free / 1024.0, 2),
        swap_used_mb=round(swap_used / 1024.0, 2),
    )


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
        self._min_sys_avail_mb = float("inf")
        self._peak_swap_used_mb = 0.0

    def _sample_once(self) -> None:
        pss_kb, rss_kb, n_procs = sample_process_tree_kb(self.root_pid)
        if pss_kb > self._peak_pss_kb:
            self._peak_pss_kb = pss_kb
        if rss_kb > self._peak_rss_kb:
            self._peak_rss_kb = rss_kb
        if n_procs > self._max_procs:
            self._max_procs = n_procs
        sys_mem = sample_system_memory_mb()
        if sys_mem.mem_available_mb > 0.0 and sys_mem.mem_available_mb < self._min_sys_avail_mb:
            self._min_sys_avail_mb = sys_mem.mem_available_mb
        if sys_mem.swap_used_mb > self._peak_swap_used_mb:
            self._peak_swap_used_mb = sys_mem.swap_used_mb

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
        avail_mb = 0.0 if self._min_sys_avail_mb == float("inf") else round(self._min_sys_avail_mb, 2)
        return MemorySample(
            peak_pss_mb=round(self._peak_pss_kb / 1024.0, 2),
            peak_rss_mb=round(self._peak_rss_kb / 1024.0, 2),
            max_processes=self._max_procs,
            min_system_avail_mb=avail_mb,
            peak_swap_used_mb=round(self._peak_swap_used_mb, 2),
        )


def sample_cpu_temp_c() -> float | None:
    """Read current CPU package/Tctl temperature in Celsius from Linux sysfs, or None if unavailable."""
    hwmon_root = Path("/sys/class/hwmon")
    preferred_names = ("k10temp", "zenpower", "coretemp", "acpitz")
    candidates: list[tuple[int, Path]] = []
    if hwmon_root.exists():
        for entry in sorted(hwmon_root.iterdir()):
            try:
                name = (entry / "name").read_text(encoding="utf-8", errors="ignore").strip().lower()
            except OSError:
                continue
            prio = preferred_names.index(name) if name in preferred_names else len(preferred_names)
            for tfile in sorted(entry.glob("temp*_input")):
                candidates.append((prio, tfile))
    for _, tfile in sorted(candidates, key=lambda item: item[0]):
        try:
            raw = int(tfile.read_text(encoding="utf-8", errors="ignore").strip())
            temp_c = raw / 1000.0 if raw > 1000 else float(raw)
            if 5.0 <= temp_c <= 130.0:
                return round(temp_c, 1)
        except (OSError, ValueError):
            continue

    tz_root = Path("/sys/class/thermal")
    if tz_root.exists():
        for tz in sorted(tz_root.glob("thermal_zone*")):
            try:
                raw = int((tz / "temp").read_text(encoding="utf-8", errors="ignore").strip())
                temp_c = raw / 1000.0 if raw > 1000 else float(raw)
                if 5.0 <= temp_c <= 130.0:
                    return round(temp_c, 1)
            except (OSError, ValueError):
                continue
    return None
