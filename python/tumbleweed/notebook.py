"""Self-contained Jupyter/Colab/Kaggle rich display and terminal progress reporter."""

from __future__ import annotations

import html
from typing import List, Optional

from .config import WaveSummary


def is_notebook() -> bool:
    """Return True when executing inside a Jupyter, Colab, or Kaggle notebook kernel."""
    try:
        from IPython import get_ipython  # type: ignore

        ipython = get_ipython()
        if ipython is None:
            return False
        shell_name = ipython.__class__.__name__
        return shell_name in ("ZMQInteractiveShell", "Shell") or "google.colab" in str(type(ipython))
    except Exception:
        return False


class ProgressReporter:
    """Unified progress reporter: rich live HTML table in notebooks, clean stdout in terminals."""

    def __init__(self, use_notebook: Optional[bool] = None, quiet: bool = False) -> None:
        self.use_notebook = is_notebook() if use_notebook is None else use_notebook
        self.quiet = quiet
        self._display_handle = None
        self._status = "Initializing..."
        self._initial_ops = 0
        self._current_ops = 0
        self._waves: List[WaveSummary] = []
        self._recent_events: List[str] = []

    def on_run_started(
        self,
        mode: str,
        puzzle_count: int,
        total_ops: int,
        bucket_range: str,
        bucket_size: int,
    ) -> None:
        self._initial_ops = total_ops
        self._current_ops = total_ops
        self._status = (
            f"mode={mode} | valid={puzzle_count}/{puzzle_count} | "
            f"total_ops={total_ops} | bucket{bucket_range}={bucket_size}"
        )
        if self.quiet:
            return
        if self.use_notebook:
            self._render_notebook(is_initial=True)
        else:
            print(f"[tumbleweed Init] {self._status}", flush=True)

    def on_stage_changed(self, message: str) -> None:
        self._status = message
        if self.quiet:
            return
        if self.use_notebook:
            self._render_notebook()
        else:
            print(message, flush=True)

    def on_improvement(self, stage_tag: str, puzzle_id: str, old_ops: int, new_ops: int) -> None:
        event_text = f"[{stage_tag}] {puzzle_id}: {old_ops} -> {new_ops} ({new_ops - old_ops:+d})"
        self._recent_events.append(event_text)
        if len(self._recent_events) > 8:
            self._recent_events.pop(0)
        if self.quiet:
            return
        if self.use_notebook:
            self._render_notebook()
        else:
            print(f"  {event_text}", flush=True)

    def on_wave_completed(self, summary: WaveSummary) -> None:
        self._waves.append(summary)
        self._current_ops = summary.total_ops
        self._status = (
            f"Wave {summary.wave} complete | total_ops={summary.total_ops} "
            f"(delta={summary.delta_ops:+d}) | wins={summary.wins} | t={summary.elapsed_secs:.1f}s"
        )
        if self.quiet:
            return
        if self.use_notebook:
            self._render_notebook()
        else:
            print(
                f"[tumbleweed Wave {summary.wave}] total_ops={summary.total_ops} "
                f"(delta={summary.delta_ops:+d}) | wins={summary.wins} | "
                f"tunnels_next={summary.tunnels_queued} | t={summary.elapsed_secs:.1f}s",
                flush=True,
            )

    def on_run_finished(self, output_csv: str, total_ops: int, is_interrupted: bool = False) -> None:
        self._current_ops = total_ops
        net_delta = total_ops - self._initial_ops
        prefix = "Interrupted (checkpoint saved)" if is_interrupted else "Complete"
        self._status = f"{prefix} | saved={output_csv} | total_ops={total_ops} (net={net_delta:+d})"
        if self.quiet:
            return
        if self.use_notebook:
            self._render_notebook()
        else:
            print(f"\n[tumbleweed {prefix}] Saved to: {output_csv} (total_ops={total_ops}, net={net_delta:+d})", flush=True)

    def _build_html(self) -> str:
        net_delta = self._current_ops - self._initial_ops
        rows_html = []
        for wave in self._waves:
            rows_html.append(
                f"<tr><td>{wave.wave}</td><td>{html.escape(wave.mode)}</td>"
                f"<td>{wave.total_ops:,}</td><td>{wave.delta_ops:+d}</td>"
                f"<td>{wave.wins}</td><td>{wave.tunnels_queued}</td><td>{wave.elapsed_secs:.1f}s</td></tr>"
            )
        table_html = ""
        if rows_html:
            table_html = (
                "<table style='border-collapse:collapse;width:100%;margin-top:8px;font-size:13px;'>"
                "<thead><tr style='border-bottom:1px solid #cbd5e1;text-align:left;'>"
                "<th>Wave</th><th>Mode</th><th>Total Ops</th><th>Delta</th>"
                "<th>Wins</th><th>Tunnels</th><th>Time</th></tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody></table>"
            )
        events_html = ""
        if self._recent_events:
            items = "".join(f"<li><code>{html.escape(ev)}</code></li>" for ev in self._recent_events[-5:])
            events_html = f"<ul style='margin:6px 0 0 18px;font-size:12px;'>{items}</ul>"
        return (
            "<div style='border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;"
            "font-family:ui-sans-serif,system-ui,sans-serif;max-width:760px;'>"
            "<div style='display:flex;justify-content:space-between;align-items:center;'>"
            "<strong>tumbleweed Pure-CPU Optimizer</strong>"
            f"<span style='font-size:13px;'>Total Ops: <b>{self._current_ops:,}</b> ({net_delta:+d})</span>"
            "</div>"
            f"<div style='margin-top:6px;font-size:13px;color:#334155;'>{html.escape(self._status)}</div>"
            f"{table_html}{events_html}</div>"
        )

    def _render_notebook(self, is_initial: bool = False) -> None:
        try:
            from IPython.display import HTML, display  # type: ignore

            widget = HTML(self._build_html())
            if is_initial or self._display_handle is None:
                self._display_handle = display(widget, display_id=True)
            else:
                self._display_handle.update(widget)
        except Exception:
            print(self._status, flush=True)
