"""
0001_data_conditioning/resource_monitor.py
──────────────────────────────────────────
Context manager that instruments any pipeline phase for:
  - Wall-clock elapsed time
  - Peak CPU utilisation (%)
  - Peak memory usage (MB)
  - Current process memory footprint (MB)

Results are written to JSON in outputs/benchmarks/.

Usage:
    with PhaseMonitor("feature_extraction") as mon:
        ... run the phase ...
    print(mon.summary())
"""

import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False
    import warnings
    warnings.warn(
        "psutil not installed — resource monitoring will use stubs. "
        "Run: pip install psutil",
        ImportWarning,
        stacklevel=2,
    )

BENCHMARK_DIR = Path("outputs") / "benchmarks"


@dataclass
class PhaseStats:
    phase_name: str
    start_time: str = ""
    end_time: str = ""
    elapsed_seconds: float = 0.0
    peak_cpu_percent: float = 0.0
    peak_memory_mb: float = 0.0
    process_memory_mb: float = 0.0
    notes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class PhaseMonitor:
    """
    Context manager for per-phase resource monitoring.

    Parameters
    ----------
    phase_name : str
        Human-readable name for the pipeline phase (used in log filename).
    poll_interval : float
        Seconds between psutil polls (default 0.5).
    output_dir : Path | str | None
        Directory to write JSON log. Defaults to outputs/benchmarks/.
    verbose : bool
        If True, prints a summary to stdout on __exit__.
    """

    def __init__(
        self,
        phase_name: str,
        poll_interval: float = 0.5,
        output_dir: Optional[Path] = None,
        verbose: bool = True,
    ):
        self.phase_name = phase_name
        self.poll_interval = poll_interval
        self.output_dir = Path(output_dir) if output_dir else BENCHMARK_DIR
        self.verbose = verbose
        self.stats = PhaseStats(phase_name=phase_name)
        self._stop_event = threading.Event()
        self._peak_cpu: float = 0.0
        self._peak_mem: float = 0.0
        self._monitor_thread: Optional[threading.Thread] = None
        self._start_wall: float = 0.0

    # ── internal ──────────────────────────────────────────────────────────────

    def _poll_resources(self) -> None:
        """Background thread that continuously polls CPU and memory."""
        if not _PSUTIL_AVAILABLE:
            return
        proc = psutil.Process()
        while not self._stop_event.is_set():
            try:
                cpu = psutil.cpu_percent(interval=None)
                mem = proc.memory_info().rss / (1024 ** 2)  # bytes → MB
                if cpu > self._peak_cpu:
                    self._peak_cpu = cpu
                if mem > self._peak_mem:
                    self._peak_mem = mem
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            time.sleep(self.poll_interval)

    # ── context manager ───────────────────────────────────────────────────────

    def __enter__(self) -> "PhaseMonitor":
        self.stats.start_time = datetime.now().isoformat()
        self._start_wall = time.perf_counter()
        if _PSUTIL_AVAILABLE:
            self._stop_event.clear()
            self._monitor_thread = threading.Thread(
                target=self._poll_resources, daemon=True
            )
            self._monitor_thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        elapsed = time.perf_counter() - self._start_wall
        if _PSUTIL_AVAILABLE:
            self._stop_event.set()
            if self._monitor_thread:
                self._monitor_thread.join(timeout=2)
            proc_mem = psutil.Process().memory_info().rss / (1024 ** 2)
        else:
            proc_mem = 0.0

        self.stats.end_time = datetime.now().isoformat()
        self.stats.elapsed_seconds = round(elapsed, 4)
        self.stats.peak_cpu_percent = round(self._peak_cpu, 2)
        self.stats.peak_memory_mb = round(self._peak_mem, 2)
        self.stats.process_memory_mb = round(proc_mem, 2)

        self._save_json()
        if self.verbose:
            print(self.summary())

        # Do not suppress exceptions
        return False

    # ── public API ────────────────────────────────────────────────────────────

    def add_note(self, key: str, value) -> None:
        """Attach arbitrary metadata to the stats record."""
        self.stats.notes[key] = value

    def summary(self) -> str:
        s = self.stats
        return (
            f"\n{'-'*55}\n"
            f"  Phase: {s.phase_name}\n"
            f"  Duration     : {s.elapsed_seconds:.2f} s\n"
            f"  Peak CPU     : {s.peak_cpu_percent:.1f} %\n"
            f"  Peak Memory  : {s.peak_memory_mb:.1f} MB\n"
            f"  Process Mem  : {s.process_memory_mb:.1f} MB\n"
            f"{'-'*55}"
        )

    def _save_json(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = self.phase_name.replace(" ", "_").lower()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.output_dir / f"phase_{safe_name}_{timestamp}.json"
        with open(out_path, "w") as f:
            json.dump(self.stats.to_dict(), f, indent=2)


# ── Convenience decorator ─────────────────────────────────────────────────────

def monitor_phase(phase_name: str, **kwargs):
    """
    Decorator version of PhaseMonitor.

    Usage:
        @monitor_phase("feature_selection")
        def run_selection(df):
            ...
    """
    import functools

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kw):
            with PhaseMonitor(phase_name, **kwargs):
                return func(*args, **kw)
        return wrapper
    return decorator


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time as _t

    print("Testing PhaseMonitor …")
    with PhaseMonitor("test_phase", verbose=True) as mon:
        mon.add_note("test_key", "test_value")
        _t.sleep(1.5)
    print("Done — check outputs/benchmarks/ for the JSON log.")
