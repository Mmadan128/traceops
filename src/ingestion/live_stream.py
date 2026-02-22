# src/ingestion/live_stream.py
# Tail a log file (or stdin) in real time, buffer incoming lines into overlapping
# chunks, and emit LangChain Documents for incremental indexing.
#
# Formats: hdfs | syslog | generic (auto-detected by default)
# Watcher modes: file tail, stdin pipe, replay (LogReplayWatcher)

import re
import os
import sys
import time
import logging
import threading
from collections import deque
from datetime import datetime
from typing import List, Optional, Deque, Callable

from langchain_core.documents import Document

from src.ingestion.ingestor import parse_log_line, LogLine, BLOCK_RE

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Log format parsers
# ─────────────────────────────────────────────────────────────────────────────

# Syslog / journald: "Feb 21 13:42:01 hostname process[pid]: message"
SYSLOG_RE = re.compile(
    r"^(?P<month>\w{3})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+"
    r"(?P<host>\S+)\s+(?P<process>[^\[:\s]+)(?:\[(?P<pid>\d+)\])?:\s+(?P<message>.+)$"
)

# Generic severity keywords for heuristic level detection
_LEVEL_KEYWORDS = {
    "error": "ERROR", "err": "ERROR", "fail": "ERROR", "exception": "ERROR",
    "warn": "WARN", "warning": "WARN",
    "info": "INFO", "information": "INFO",
    "debug": "DEBUG",
    "fatal": "FATAL", "critical": "FATAL",
}


def _detect_level(text: str) -> str:
    lower = text.lower()
    for kw, lvl in _LEVEL_KEYWORDS.items():
        if kw in lower:
            return lvl
    return "INFO"


def _parse_syslog(raw: str, line_no: int) -> Optional[LogLine]:
    m = SYSLOG_RE.match(raw.strip())
    if not m:
        return None
    d = m.groupdict()
    msg = d["message"]
    return LogLine(
        date=f"{d['month']} {d['day']}",
        time=d["time"],
        pid=d.get("pid") or "0",
        level=_detect_level(msg),
        component=d["process"],
        message=msg,
        block_ids=BLOCK_RE.findall(msg),
        raw=raw.strip(),
        line_no=line_no,
    )


def _parse_generic(raw: str, line_no: int) -> LogLine:
    """Accept any non-empty line as-is."""
    text = raw.strip()
    return LogLine(
        date="",
        time="",
        pid="0",
        level=_detect_level(text),
        component="generic",
        message=text,
        block_ids=BLOCK_RE.findall(text),
        raw=text,
        line_no=line_no,
    )


_PARSERS = {
    "hdfs": parse_log_line,
    "syslog": _parse_syslog,
    "generic": lambda raw, no: _parse_generic(raw, no),
}


# ─────────────────────────────────────────────────────────────────────────────
# Rolling line buffer → chunks
# ─────────────────────────────────────────────────────────────────────────────

class _RollingBuffer:
    """Sliding window buffer. Emits chunks when chunk_size new lines accumulate."""

    def __init__(self, chunk_size: int = 20, overlap: int = 5):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._buf: List[LogLine] = []
        self._since_flush: int = 0
        self._step = chunk_size - overlap

    def push(self, line: LogLine) -> None:
        self._buf.append(line)
        self._since_flush += 1

    def flush_ready(self) -> bool:
        """True when enough new lines have arrived to form a new chunk."""
        return self._since_flush >= self._step and len(self._buf) >= self.chunk_size

    def flush_partial(self) -> List[LogLine]:
        """Emit whatever is buffered (used on shutdown or for small batches)."""
        if not self._buf:
            return []
        chunk = list(self._buf)
        self._buf = self._buf[-self.overlap:]
        self._since_flush = 0
        return chunk

    def flush(self) -> Optional[List[LogLine]]:
        """Emit a chunk if ready, sliding the window forward."""
        if not self.flush_ready():
            return None
        chunk = list(self._buf[-self.chunk_size:])
        self._buf = self._buf[-self.overlap:]
        self._since_flush = 0
        return chunk


def _lines_to_document(lines: List[LogLine], chunk_id: int) -> Document:
    text = "\n".join(ln.raw for ln in lines)
    block_ids = list({bid for ln in lines for bid in ln.block_ids})
    levels = list({ln.level for ln in lines})
    # Heuristic anomaly signal: any ERROR/FATAL line flags the chunk
    label = "Anomaly" if any(ln.level in ("ERROR", "FATAL") for ln in lines) else "Unknown"
    return Document(
        page_content=text,
        metadata={
            "chunk_id": chunk_id,
            "source": "live",
            "start_line": lines[0].line_no,
            "end_line": lines[-1].line_no,
            "block_ids": block_ids,
            "levels": levels,
            "label": label,
            "n_lines": len(lines),
            "ingested_at": datetime.utcnow().isoformat(),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# LogStreamWatcher
# ─────────────────────────────────────────────────────────────────────────────

class LogStreamWatcher:
    """
    Watch a live log source and expose new Document chunks via get_new_chunks().
    path='-' reads from stdin. format: 'hdfs' | 'syslog' | 'generic' | 'auto'.
    on_alert is called with each ERROR/FATAL LogLine for real-time alerting.
    """

    def __init__(
        self,
        path: str,
        format: str = "auto",
        chunk_size: int = 20,
        overlap: int = 5,
        poll_interval: float = 1.0,
        max_buffer: int = 10_000,
        on_alert: Optional[Callable[[LogLine], None]] = None,
    ):
        self.path = path
        self.format = format
        self.poll_interval = poll_interval
        self.on_alert = on_alert

        self._parser = _PARSERS.get(format if format != "auto" else "hdfs", _PARSERS["generic"])
        self._fallback_parser = _PARSERS["generic"] if format == "auto" else None

        self._rolling = _RollingBuffer(chunk_size=chunk_size, overlap=overlap)
        self._ready_chunks: Deque[Document] = deque()
        self._doc_counter: int = 0
        self._lock = threading.Lock()

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._line_counter: int = 0

        # Stats
        self.lines_seen: int = 0
        self.chunks_emitted: int = 0
        self.alerts_fired: int = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background reader thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        if self.path == "-":
            target = self._read_stdin
        else:
            target = self._tail_file
        self._thread = threading.Thread(target=target, daemon=True, name="traceops-stream")
        self._thread.start()
        logger.info(f"[LiveStream] started — source={self.path!r}, format={self.format!r}")

    def stop(self) -> None:
        """Stop the background reader; flush remaining buffer."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        # Flush partial buffer
        partial = self._rolling.flush_partial()
        if partial:
            self._emit(partial)
        logger.info(
            f"[LiveStream] stopped — lines={self.lines_seen}, "
            f"chunks={self.chunks_emitted}, alerts={self.alerts_fired}"
        )

    def get_new_chunks(self) -> List[Document]:
        """Return and clear all Document chunks produced since last call. Thread-safe."""
        with self._lock:
            result = list(self._ready_chunks)
            self._ready_chunks.clear()
        return result

    def is_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # ── Internal ─────────────────────────────────────────────────────────────

    def _parse(self, raw: str) -> Optional[LogLine]:
        line = self._parser(raw, self._line_counter)
        if line is None and self._fallback_parser:
            line = self._fallback_parser(raw, self._line_counter)
        return line

    def _process_line(self, raw: str) -> None:
        raw = raw.rstrip("\n")
        if not raw.strip():
            return
        self._line_counter += 1
        self.lines_seen += 1

        line = self._parse(raw)
        if line is None:
            return

        # Real-time alert hook
        if line.level in ("ERROR", "FATAL", "WARN") and self.on_alert:
            try:
                self.on_alert(line)
                if line.level in ("ERROR", "FATAL"):
                    self.alerts_fired += 1
            except Exception as e:
                logger.debug(f"[LiveStream] alert callback error: {e}")

        self._rolling.push(line)
        chunk = self._rolling.flush()
        if chunk:
            self._emit(chunk)

    def _emit(self, lines: List[LogLine]) -> None:
        with self._lock:
            doc = _lines_to_document(lines, self._doc_counter)
            self._doc_counter += 1
            self._ready_chunks.append(doc)
            self.chunks_emitted += 1

    def _tail_file(self) -> None:
        """Tail the file from EOF, handling log rotation."""
        path = self.path

        # Wait for file to exist
        while not os.path.exists(path):
            if self._stop_event.is_set():
                return
            logger.debug(f"[LiveStream] waiting for {path!r} to appear…")
            time.sleep(self.poll_interval)

        try:
            f = open(path, "r", errors="replace")
            f.seek(0, 2)  # seek to EOF
            inode = os.fstat(f.fileno()).st_ino
            logger.info(f"[LiveStream] tailing {path!r} from EOF (inode={inode})")
        except OSError as e:
            logger.error(f"[LiveStream] cannot open {path!r}: {e}")
            return

        partial = ""
        while not self._stop_event.is_set():
            # Check for log rotation
            try:
                current_inode = os.stat(path).st_ino
                current_size = os.stat(path).st_size
                file_pos = f.tell()
            except OSError:
                current_inode = inode
                current_size = 0
                file_pos = 0

            if current_inode != inode or current_size < file_pos:
                logger.info(f"[LiveStream] log rotation detected — reopening {path!r}")
                f.close()
                time.sleep(0.5)
                try:
                    f = open(path, "r", errors="replace")
                    inode = os.fstat(f.fileno()).st_ino
                except OSError as e:
                    logger.error(f"[LiveStream] reopen failed: {e}")
                    time.sleep(self.poll_interval)
                    continue

            chunk = f.read(65536)
            if not chunk:
                time.sleep(self.poll_interval)
                continue

            chunk = partial + chunk
            lines = chunk.split("\n")
            partial = lines[-1]  # may be incomplete
            for raw in lines[:-1]:
                self._process_line(raw)

        # Flush remaining partial line
        if partial.strip():
            self._process_line(partial)
        f.close()

    def _read_stdin(self) -> None:
        """Read lines from stdin until EOF or stop event."""
        logger.info("[LiveStream] reading from stdin")
        for raw in sys.stdin:
            if self._stop_event.is_set():
                break
            self._process_line(raw)
        # Partial flush on EOF
        partial = self._rolling.flush_partial()
        if partial:
            self._emit(partial)
        logger.info("[LiveStream] stdin EOF")


# ─────────────────────────────────────────────────────────────────────────────
# Replay watcher (demo / testing)
# ─────────────────────────────────────────────────────────────────────────────

class LogReplayWatcher(LogStreamWatcher):
    """
    Re-reads an existing log file at controlled speed.
    Use this to demo live mode without a live cluster.
    """

    def __init__(self, path: str, lines_per_second: float = 100, **kwargs):
        super().__init__(path=path, **kwargs)
        self._lps = lines_per_second

    def _tail_file(self) -> None:
        delay = 1.0 / max(self._lps, 0.01)
        logger.info(f"[Replay] {self.path!r} at {self._lps} lines/s")
        try:
            with open(self.path, "r", errors="replace") as f:
                for raw in f:
                    if self._stop_event.is_set():
                        break
                    self._process_line(raw)
                    time.sleep(delay)
        except OSError as e:
            logger.error(f"[Replay] cannot open {self.path!r}: {e}")
        # Flush leftover
        partial = self._rolling.flush_partial()
        if partial:
            self._emit(partial)
        logger.info(f"[Replay] done — {self.lines_seen} lines, {self.chunks_emitted} chunks")
