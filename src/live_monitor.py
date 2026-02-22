# src/live_monitor.py
# Continuous monitoring loop: tails a log stream, indexes new chunks, runs agent queries.
# Modes: interactive (stdin queries), auto (scheduled), alert-only (ERROR/FATAL triggers)

import sys
import time
import logging
import threading
import queue
from typing import List, Optional

from src.ingestion.live_stream import LogStreamWatcher, LogLine
from src.retrieval.hybrid_retriever import HybridRetriever
from src.graph.knowledge_graph import LogKnowledgeGraph
from src.agent.graph_agent import TraceOpsAgent

logger = logging.getLogger(__name__)

_BANNER = "=" * 70
_DEFAULT_AUTO_QUERIES = [
    "Are there any IOException or write failures?",
    "Summarize the most recent ERROR and WARN events.",
    "Are there replication errors affecting multiple nodes?",
]


class LiveMonitor:
    """Incremental index updates + agent query loop over a live log stream."""

    def __init__(
        self,
        agent: TraceOpsAgent,
        retriever: HybridRetriever,
        kg: LogKnowledgeGraph,
        watcher: LogStreamWatcher,
        auto_queries: Optional[List[str]] = None,
        output_file: Optional[str] = None,
    ):
        self.agent = agent
        self.retriever = retriever
        self.kg = kg
        self.watcher = watcher
        self.auto_queries = auto_queries or _DEFAULT_AUTO_QUERIES
        self.output_file = output_file

        self._alert_queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()

        # Wire watcher's alert callback into our queue
        self.watcher.on_alert = self._on_alert_line

    # ── Public ────────────────────────────────────────────────────────────────

    def run(
        self,
        mode: str = "interactive",
        poll_interval: float = 5.0,
        min_new_chunks: int = 1,
    ) -> None:
        """Start monitoring. mode: interactive | auto | alert-only."""
        if mode not in ("interactive", "auto", "alert-only"):
            raise ValueError(f"Unknown mode {mode!r}. Use: interactive | auto | alert-only")

        self.watcher.start()

        # Start input thread for interactive mode
        input_thread = None
        input_q: queue.Queue = queue.Queue()
        if mode == "interactive":
            input_thread = threading.Thread(
                target=self._stdin_reader, args=(input_q,), daemon=True,
                name="traceops-input"
            )
            input_thread.start()
            self._print(
                f"\n{_BANNER}\n"
                f"TraceOps Live Monitor — {mode.upper()} MODE\n"
                f"Source: {self.watcher.path!r}\n"
                f"Poll interval: {poll_interval}s\n"
                f"Type a query and press Enter at any time.\n"
                f"Type 'quit' or Ctrl-C to exit.\n"
                f"{_BANNER}"
            )
        else:
            self._print(
                f"\n{_BANNER}\n"
                f"TraceOps Live Monitor — {mode.upper()} MODE\n"
                f"Source: {self.watcher.path!r}\n"
                f"Auto-queries: {len(self.auto_queries)}\n"
                f"Poll interval: {poll_interval}s  |  min_new_chunks: {min_new_chunks}\n"
                f"Press Ctrl-C to stop.\n"
                f"{_BANNER}"
            )

        accumulated_chunks = 0
        try:
            while not self._stop.is_set():
                # ingest new log chunks
                new_docs = self.watcher.get_new_chunks()
                if new_docs:
                    logger.info(
                        f"[Monitor] {len(new_docs)} new chunks "
                        f"(lines≈{sum(d.metadata.get('n_lines', 0) for d in new_docs)})"
                    )
                    self.retriever.add_documents(new_docs)
                    self.kg.update(new_docs)
                    accumulated_chunks += len(new_docs)

                    # Surface anomaly-labelled chunks immediately
                    anomaly_docs = [d for d in new_docs if d.metadata.get("label") == "Anomaly"]
                    if anomaly_docs:
                        self._print(
                            f"\n⚠️  {len(anomaly_docs)} ANOMALY chunk(s) detected in new data "
                            f"(ERROR/FATAL lines present)"
                        )

                # alert queue (ERROR/FATAL lines)
                alert_lines = self._drain_alerts()
                if alert_lines and mode in ("auto", "alert-only"):
                    self._print(
                        f"\n🚨 ALERT — {len(alert_lines)} ERROR/FATAL line(s) in last window:"
                    )
                    for al in alert_lines[:3]:
                        self._print(f"   [{al.level}] {al.component}: {al.message[:120]}")
                    # Auto-run queries focused on the alert component
                    alert_query = (
                        f"What caused the recent {alert_lines[0].level} in "
                        f"{alert_lines[0].component}? {alert_lines[0].message[:80]}"
                    )
                    self._run_query(alert_query)

                # auto queries
                if mode == "auto" and accumulated_chunks >= min_new_chunks:
                    for q in self.auto_queries:
                        self._run_query(q)
                    accumulated_chunks = 0

                # interactive input
                if mode == "interactive":
                    try:
                        while True:
                            user_q = input_q.get_nowait()
                            if user_q.lower() in ("quit", "exit", "q"):
                                self._print("Exiting…")
                                self._stop.set()
                                break
                            elif user_q.strip():
                                self._run_query(user_q.strip())
                    except queue.Empty:
                        pass

                if not self._stop.is_set():
                    time.sleep(poll_interval)

        except KeyboardInterrupt:
            self._print("\n[Monitor] Interrupted.")
        finally:
            self.watcher.stop()
            self._print_stats()

    def stop(self) -> None:
        self._stop.set()

    # ── Internal ─────────────────────────────────────────────────────────────

    def _run_query(self, query: str) -> None:
        self._print(f"\n{_BANNER}\nQuery: {query}\n{_BANNER}")
        try:
            answer = self.agent.run_and_explain(query)
            self._print(answer)
            if self.output_file:
                self._append_output(query, answer)
        except Exception as e:
            logger.error(f"[Monitor] query failed: {e}")
            self._print(f"[ERROR] Agent failed: {e}")

    def _append_output(self, query: str, answer: str) -> None:
        try:
            with open(self.output_file, "a") as f:
                f.write(f"\n{'='*70}\nQuery: {query}\n{answer}\n")
        except OSError as e:
            logger.warning(f"[Monitor] cannot write to output file: {e}")

    def _on_alert_line(self, line: LogLine) -> None:
        """Called from the watcher thread for ERROR/FATAL lines."""
        if line.level in ("ERROR", "FATAL"):
            self._alert_queue.put(line)

    def _drain_alerts(self) -> List[LogLine]:
        lines = []
        try:
            while True:
                lines.append(self._alert_queue.get_nowait())
        except queue.Empty:
            pass
        return lines

    @staticmethod
    def _stdin_reader(q: queue.Queue) -> None:
        """Reads user input in a background thread."""
        try:
            while True:
                line = sys.stdin.readline()
                if not line:   # EOF
                    break
                q.put(line.strip())
        except (EOFError, KeyboardInterrupt):
            pass

    def _print(self, msg: str) -> None:
        """Thread-safe print with optional file append."""
        print(msg, flush=True)

    def _print_stats(self) -> None:
        self._print(
            f"\n{_BANNER}\n"
            f"Session summary:\n"
            f"  Log lines seen   : {self.watcher.lines_seen:,}\n"
            f"  Chunks indexed   : {self.watcher.chunks_emitted:,}\n"
            f"  Alerts fired     : {self.watcher.alerts_fired:,}\n"
            f"  Corpus size now  : {len(self.retriever.faiss_index.documents):,} docs\n"
            f"  KG nodes now     : {self.kg.G.number_of_nodes():,}\n"
            f"{_BANNER}"
        )
