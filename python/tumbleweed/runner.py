"""Signal-safe, live-streaming subprocess runner for C++ OpenMP engines.

Prevents orphan C++ processes when a user clicks Stop (SIGINT / KeyboardInterrupt)
in Jupyter, Colab, Kaggle, or terminal sessions.
"""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence


class EngineError(RuntimeError):
    """Raised when a native C++ engine exits with a non-zero status."""


def _terminate_process_group(proc: subprocess.Popen) -> None:
    """Send SIGTERM (escalating to SIGKILL) to the entire child process group."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def run_engine_command(
    cmd: Sequence[str],
    cwd: Optional[str | Path] = None,
    capture_stdout: bool = False,
    on_line: Optional[Callable[[str], None]] = None,
    env: Optional[Dict[str, str]] = None,
) -> str:
    """Run a native command in its own process group with clean KeyboardInterrupt handling."""
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    stdout_pipe = subprocess.PIPE
    stderr_pipe = subprocess.PIPE if capture_stdout else subprocess.STDOUT

    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        stdout=stdout_pipe,
        stderr=stderr_pipe,
        text=True,
        bufsize=1,
        start_new_session=(os.name == "posix"),
        env=merged_env,
    )

    captured_lines: List[str] = []
    tail_lines: List[str] = []

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if capture_stdout:
                captured_lines.append(line)
            else:
                stripped = line.rstrip("\r\n")
                if stripped:
                    tail_lines.append(stripped)
                    if len(tail_lines) > 40:
                        tail_lines.pop(0)
                    if on_line is not None:
                        on_line(stripped)
        stderr_text = ""
        if capture_stdout and proc.stderr is not None:
            stderr_text = proc.stderr.read()
        rc = proc.wait()
    except KeyboardInterrupt:
        _terminate_process_group(proc)
        raise
    except Exception:
        _terminate_process_group(proc)
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    if rc != 0:
        detail = stderr_text.strip() if capture_stdout else "\n".join(tail_lines[-15:])
        raise EngineError(
            f"Command failed (exit={rc}): {' '.join(cmd)}\n{detail}".strip()
        )

    return "".join(captured_lines) if capture_stdout else "\n".join(tail_lines)
