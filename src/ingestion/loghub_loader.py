# src/ingestion/loghub_loader.py
"""
LogHub Dataset Loader — TraceOps
=================================
Handles downloading, extracting, and loading any labeled LogHub dataset
into LangChain Documents for the TraceOps pipeline.

Supported labeled datasets (those with anomaly_label.csv or equivalent):
  HDFS_v1      — 11.2M lines, 2k anomalous blocks  ← primary dataset
  Hadoop       — 394k lines, labeled
  BGL          — 4.7M lines, labeled
  HPC          — 433k lines, labeled
  OpenStack    — 207k lines, labeled

Download source: https://zenodo.org/records/8196385
All downloads are free, no auth required.

Usage:
  from src.ingestion.loghub_loader import LogHubLoader

  loader = LogHubLoader(data_dir="data/")
  loader.download("HDFS_v1")          # ~20MB zip → auto-extracts
  docs = loader.load("HDFS_v1")       # returns List[Document]

  # Or load whatever is already in data/ with fallback to synthetic:
  docs = loader.load_best_available()
"""

import os
import re
import csv
import json
import zipfile
import tarfile
import logging
import urllib.request
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from langchain_core.documents import Document
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset registry
# ─────────────────────────────────────────────────────────────────────────────

ZENODO_BASE = "https://zenodo.org/records/8196385/files"

@dataclass
class DatasetSpec:
    name: str
    filename: str               # zip/tar.gz filename on Zenodo
    log_file: str               # path inside the extracted archive
    label_file: Optional[str]   # path inside archive (None = unlabeled)
    format: str                 # "zip" | "tar.gz"
    lines: str                  # approximate line count for display
    size_mb: int                # approximate uncompressed MB
    log_format: str             # regex format string for parsing
    labeled: bool = True

    @property
    def download_url(self) -> str:
        return f"{ZENODO_BASE}/{self.filename}?download=1"


DATASETS: Dict[str, DatasetSpec] = {
    "HDFS_v1": DatasetSpec(
        name="HDFS_v1",
        filename="HDFS_v1.zip",
        log_file="HDFS_v1/HDFS.log",
        label_file="HDFS_v1/anomaly_label.csv",
        format="zip",
        lines="11,175,629",
        size_mb=1500,
        log_format=r"(?P<Date>\d+)\s+(?P<Time>\d+)\s+(?P<Pid>\d+)\s+(?P<Level>\w+)\s+(?P<Component>[\w.$]+):\s+(?P<Content>.+)",
        labeled=True,
    ),
    "Hadoop": DatasetSpec(
        name="Hadoop",
        filename="Hadoop.zip",
        log_file="Hadoop/Hadoop.log",
        label_file="Hadoop/anomaly_label.csv",
        format="zip",
        lines="394,308",
        size_mb=48,
        log_format=r"(?P<Date>\d{4}-\d{2}-\d{2})\s+(?P<Time>\d{2}:\d{2}:\d{2},\d+)\s+(?P<Level>\w+)\s+\[(?P<Component>[^\]]+)\]\s+(?P<Content>.+)",
        labeled=True,
    ),
    "BGL": DatasetSpec(
        name="BGL",
        filename="BGL.zip",
        log_file="BGL/BGL.log",
        label_file=None,  # BGL uses inline labels in the log (- = normal, label = anomaly)
        format="zip",
        lines="4,747,963",
        size_mb=708,
        log_format=r"(?P<Label>\S+)\s+(?P<Timestamp>\d+)\s+(?P<Date>\S+)\s+(?P<Node>\S+)\s+(?P<Time>\S+)\s+(?P<NodeRepeat>\S+)\s+(?P<Type>\S+)\s+(?P<Component>\S+)\s+(?P<Level>\S+)\s+(?P<Content>.+)",
        labeled=True,
    ),
    "HPC": DatasetSpec(
        name="HPC",
        filename="HPC.zip",
        log_file="HPC/HPC.log",
        label_file="HPC/anomaly_label.csv",
        format="zip",
        lines="433,489",
        size_mb=32,
        log_format=r"(?P<LogId>\d+)\s+(?P<Node>\S+)\s+(?P<Component>\S+)\s+(?P<State>\S+)\s+(?P<Time>\S+)\s+(?P<Flag>\S+)\s+(?P<Content>.+)",
        labeled=True,
    ),
    "OpenStack": DatasetSpec(
        name="OpenStack",
        filename="OpenStack.tar.gz",
        log_file="OpenStack/openstack_normal1.log",
        label_file="OpenStack/anomaly_label.csv",
        format="tar.gz",
        lines="207,820",
        size_mb=64,
        log_format=r"(?P<Logrecord>\S+)\s+(?P<Date>\d{4}-\d{2}-\d{2})\s+(?P<Time>\d{2}:\d{2}:\d{2}\.\d+)\s+(?P<Pid>\d+)\s+(?P<Level>\w+)\s+(?P<Component>\S+)\s+\[(?P<ADDR>[^\]]*)\]\s+(?P<Content>.+)",
        labeled=True,
    ),
    "Spark": DatasetSpec(
        name="Spark",
        filename="Spark.tar.gz",
        log_file="Spark/Spark.log",
        label_file=None,
        format="tar.gz",
        lines="33,236,604",
        size_mb=2770,
        log_format=r"(?P<Date>\d{2}\/\d{2}\/\d{2})\s+(?P<Time>\d{2}:\d{2}:\d{2})\s+(?P<Level>\w+)\s+(?P<Component>\S+):\s+(?P<Content>.+)",
        labeled=False,
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Generic log line parser
# ─────────────────────────────────────────────────────────────────────────────

BLOCK_RE = re.compile(r"blk_-?\d+")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

@dataclass
class ParsedLine:
    raw: str
    line_no: int
    level: str
    component: str
    content: str
    block_ids: List[str]
    ips: List[str]
    timestamp: str = ""
    extra: Dict = field(default_factory=dict)


def parse_line_generic(raw: str, line_no: int, pattern: re.Pattern) -> Optional[ParsedLine]:
    """Universal line parser driven by dataset-specific regex."""
    m = pattern.match(raw.strip())
    if not m:
        return None
    d = m.groupdict()
    content = d.get("Content", d.get("message", raw))
    return ParsedLine(
        raw=raw.strip(),
        line_no=line_no,
        level=d.get("Level", d.get("level", "UNKNOWN")),
        component=d.get("Component", d.get("component", "")),
        content=content,
        block_ids=BLOCK_RE.findall(content),
        ips=IP_RE.findall(content),
        timestamp=d.get("Time", d.get("Timestamp", "")),
        extra={k: v for k, v in d.items()
               if k not in ("Level", "level", "Component", "component",
                            "Content", "message", "Time", "Timestamp")},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Label loaders (dataset-specific)
# ─────────────────────────────────────────────────────────────────────────────

def load_csv_labels(label_path: str, id_col: str = "BlockId", label_col: str = "Label") -> Dict[str, str]:
    """Load BlockId/Label CSV → {id: "Normal"/"Anomaly"}"""
    labels = {}
    if not os.path.exists(label_path):
        logger.warning(f"Label file not found: {label_path}")
        return labels
    with open(label_path, newline="") as f:
        reader = csv.DictReader(f)
        # Handle flexible column names
        fieldnames = reader.fieldnames or []
        id_col = next((c for c in fieldnames if "block" in c.lower() or "id" in c.lower()), fieldnames[0] if fieldnames else id_col)
        label_col = next((c for c in fieldnames if "label" in c.lower()), fieldnames[-1] if fieldnames else label_col)
        for row in reader:
            labels[row[id_col]] = row[label_col]
    logger.info(f"Loaded {len(labels)} labels from {label_path}")
    return labels


def load_bgl_inline_labels(lines: List[ParsedLine]) -> Dict[int, str]:
    """BGL uses '-' in Label field for normal, anything else = anomaly."""
    labels = {}
    for line in lines:
        raw_label = line.extra.get("Label", "-")
        labels[line.line_no] = "Normal" if raw_label == "-" else "Anomaly"
    return labels


# ─────────────────────────────────────────────────────────────────────────────
# Downloader with progress bar
# ─────────────────────────────────────────────────────────────────────────────

class TqdmDownload(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, dest: str) -> None:
    """Download with progress bar. Skips if already exists and non-empty."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        logger.info(f"Already downloaded: {dest}")
        return
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    logger.info(f"Downloading {url} → {dest}")
    with TqdmDownload(unit="B", unit_scale=True, miniters=1, desc=os.path.basename(dest)) as t:
        urllib.request.urlretrieve(url, dest, reporthook=t.update_to)
    logger.info(f"Downloaded: {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")


def extract_archive(archive_path: str, extract_to: str) -> None:
    """Extract zip or tar.gz. Skips if target directory already populated."""
    os.makedirs(extract_to, exist_ok=True)
    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as z:
            z.extractall(extract_to)
            logger.info(f"Extracted {len(z.namelist())} files → {extract_to}")
    elif archive_path.endswith(".tar.gz") or archive_path.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as t:
            t.extractall(extract_to)
            logger.info(f"Extracted → {extract_to}")


# ─────────────────────────────────────────────────────────────────────────────
# Session-level chunker (HDFS block-trace aware)
# ─────────────────────────────────────────────────────────────────────────────

def chunk_by_session(
    lines: List[ParsedLine],
    labels: Dict[str, str],
    min_chunk: int = 5,
    max_chunk: int = 50,
) -> List[Document]:
    """
    HDFS-aware chunking: group log lines by block ID (session).
    Each unique block ID forms one document. Anomaly label is applied
    per block from the label dict.

    Falls back to sliding window chunking for datasets without block IDs.
    """
    sessions: Dict[str, List[ParsedLine]] = {}
    no_block: List[ParsedLine] = []

    for line in lines:
        if line.block_ids:
            for bid in line.block_ids:
                sessions.setdefault(bid, []).append(line)
        else:
            no_block.append(line)

    docs = []
    chunk_id = 0

    # Session-based documents
    for bid, session_lines in sessions.items():
        if len(session_lines) < min_chunk:
            continue
        # Large sessions → split into sub-chunks
        for start in range(0, len(session_lines), max_chunk):
            chunk = session_lines[start:start + max_chunk]
            text = "\n".join(l.raw for l in chunk)
            label = labels.get(bid, "Unknown")
            docs.append(Document(
                page_content=text,
                metadata={
                    "chunk_id": chunk_id,
                    "session_id": bid,
                    "block_ids": [bid],
                    "label": label,
                    "levels": list({l.level for l in chunk}),
                    "n_lines": len(chunk),
                    "start_line": chunk[0].line_no,
                    "end_line": chunk[-1].line_no,
                    "chunking": "session",
                },
            ))
            chunk_id += 1

    return docs


def chunk_sliding_window(
    lines: List[ParsedLine],
    labels: Dict,
    chunk_size: int = 20,
    overlap: int = 5,
    label_type: str = "line",   # "line" (BGL) | "block" (HDFS)
) -> List[Document]:
    """Sliding window chunker for datasets without session structure."""
    docs = []
    step = max(1, chunk_size - overlap)

    for chunk_id, start in enumerate(range(0, len(lines), step)):
        chunk = lines[start:start + chunk_size]
        if not chunk:
            break
        text = "\n".join(l.raw for l in chunk)
        block_ids = list({bid for l in chunk for bid in l.block_ids})

        if label_type == "line":
            chunk_labels = {labels.get(l.line_no, "Normal") for l in chunk}
        else:
            chunk_labels = {labels.get(bid, "Normal") for bid in block_ids}

        label = "Anomaly" if "Anomaly" in chunk_labels else "Normal" if chunk_labels else "Unknown"

        docs.append(Document(
            page_content=text,
            metadata={
                "chunk_id": chunk_id,
                "block_ids": block_ids,
                "label": label,
                "levels": list({l.level for l in chunk}),
                "n_lines": len(chunk),
                "start_line": chunk[0].line_no,
                "end_line": chunk[-1].line_no,
                "chunking": "sliding_window",
            },
        ))
    return docs


# ─────────────────────────────────────────────────────────────────────────────
# LogHubLoader — main interface
# ─────────────────────────────────────────────────────────────────────────────

class LogHubLoader:
    """
    Download, extract, parse, and chunk any LogHub labeled dataset.

    Example usage:
        loader = LogHubLoader(data_dir="data/")

        # Download HDFS_v1 (~1.5GB uncompressed, ~130MB zip)
        loader.download("HDFS_v1")
        docs = loader.load("HDFS_v1", max_lines=100_000)

        # Load multiple datasets and combine
        docs = loader.load_multiple(["HDFS_v1", "Hadoop"], max_lines=50_000)

        # Load whatever's available, fall back to synthetic
        docs = loader.load_best_available()

        # Dataset stats
        loader.print_dataset_catalog()
    """

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def print_dataset_catalog(self) -> None:
        """Print all available datasets with their specs."""
        print(f"\n{'Dataset':<15} {'Lines':<15} {'Size':<10} {'Labeled':<10} {'Status'}")
        print("-" * 65)
        for name, spec in DATASETS.items():
            local = self._get_log_path(name)
            status = "✓ downloaded" if (local and os.path.exists(local)) else "not downloaded"
            print(f"{name:<15} {spec.lines:<15} {spec.size_mb}MB{'':<5} {'yes' if spec.labeled else 'no':<10} {status}")
        print()

    def download(self, dataset_name: str, skip_if_exists: bool = True) -> Path:
        """
        Download and extract a LogHub dataset.

        Args:
            dataset_name: Key from DATASETS dict (e.g. "HDFS_v1")
            skip_if_exists: Skip download if log file already extracted

        Returns:
            Path to extracted directory
        """
        if dataset_name not in DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATASETS.keys())}")

        spec = DATASETS[dataset_name]
        extract_dir = self.data_dir / dataset_name
        log_path = self.data_dir / spec.log_file

        if skip_if_exists and log_path.exists():
            logger.info(f"Dataset already extracted: {log_path}")
            return extract_dir

        archive_path = self.data_dir / spec.filename
        download_file(spec.download_url, str(archive_path))
        extract_archive(str(archive_path), str(self.data_dir))
        logger.info(f"Dataset ready: {extract_dir}")
        return extract_dir

    def _get_log_path(self, dataset_name: str) -> Optional[str]:
        spec = DATASETS[dataset_name]
        p = self.data_dir / spec.log_file
        if p.exists():
            return str(p)
        # Fallback: archive may have extracted without the dataset subfolder
        flat = self.data_dir / Path(spec.log_file).name
        if flat.exists():
            logger.debug(f"_get_log_path: expected {p}, using flat fallback {flat}")
            return str(flat)
        return None

    def _get_label_path(self, dataset_name: str) -> Optional[str]:
        spec = DATASETS[dataset_name]
        if not spec.label_file:
            return None
        p = self.data_dir / spec.label_file
        return str(p) if p.exists() else None

    def load(
        self,
        dataset_name: str,
        chunk_size: int = 20,
        overlap: int = 5,
        max_lines: Optional[int] = None,
        session_chunking: bool = True,  # Use block-session chunking for HDFS
    ) -> List[Document]:
        """
        Load a LogHub dataset into LangChain Documents.

        Auto-downloads if not present.
        Falls back to synthetic if download fails (e.g. no internet).

        Args:
            dataset_name:      e.g. "HDFS_v1"
            chunk_size:        Lines per chunk (sliding window mode)
            overlap:           Overlap lines between chunks
            max_lines:         Cap total lines read (None = all)
            session_chunking:  For HDFS: group by block ID instead of sliding window

        Returns:
            List[Document] with metadata including 'label', 'block_ids', 'chunk_id'
        """
        if dataset_name not in DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        spec = DATASETS[dataset_name]
        log_path = self._get_log_path(dataset_name)

        if not log_path:
            logger.info(f"{dataset_name} not found locally. Attempting download...")
            try:
                self.download(dataset_name)
                log_path = self._get_log_path(dataset_name)
            except Exception as e:
                logger.warning(f"Download failed ({e}). Using synthetic data.")
                return self._synthetic_fallback(chunk_size, overlap, max_lines)

        if not log_path:
            logger.warning(f"Could not locate log file for {dataset_name}. Using synthetic.")
            return self._synthetic_fallback(chunk_size, overlap, max_lines)

        label_path = self._get_label_path(dataset_name)
        pattern = re.compile(spec.log_format)

        logger.info(f"Loading {dataset_name} from {log_path}")
        lines = self._read_lines(log_path, pattern, max_lines)
        logger.info(f"Parsed {len(lines):,} valid lines")

        # Load labels
        if dataset_name == "BGL":
            labels = load_bgl_inline_labels(lines)
            label_type = "line"
        elif label_path:
            labels = load_csv_labels(label_path)
            label_type = "block"
        else:
            labels = {}
            label_type = "block"

        # Chunk
        if session_chunking and dataset_name.startswith("HDFS"):
            docs = chunk_by_session(lines, labels)
            if not docs:
                # Fallback: no block IDs found, use sliding window
                docs = chunk_sliding_window(lines, labels, chunk_size, overlap, "block")
        elif dataset_name == "BGL":
            docs = chunk_sliding_window(lines, labels, chunk_size, overlap, "line")
        else:
            docs = chunk_sliding_window(lines, labels, chunk_size, overlap, "block")

        # Attach dataset provenance to all docs
        for doc in docs:
            doc.metadata["dataset"] = dataset_name
            doc.metadata["log_source"] = os.path.basename(log_path)

        n_anomaly = sum(1 for d in docs if d.metadata.get("label") == "Anomaly")
        logger.info(
            f"Created {len(docs):,} chunks from {dataset_name} "
            f"({n_anomaly:,} anomalous, {len(docs)-n_anomaly:,} normal)"
        )
        return docs

    def load_multiple(
        self,
        dataset_names: List[str],
        max_lines_each: Optional[int] = None,
        **kwargs,
    ) -> List[Document]:
        """Load and combine multiple datasets. Chunk IDs are made globally unique."""
        all_docs = []
        offset = 0
        for name in dataset_names:
            try:
                docs = self.load(name, max_lines=max_lines_each, **kwargs)
                for doc in docs:
                    doc.metadata["chunk_id"] += offset
                offset += len(docs)
                all_docs.extend(docs)
                logger.info(f"Added {len(docs)} chunks from {name}")
            except Exception as e:
                logger.warning(f"Failed to load {name}: {e}")
        return all_docs

    def load_best_available(
        self,
        preferred_order: Optional[List[str]] = None,
        **kwargs,
    ) -> List[Document]:
        """
        Load the first dataset that is already downloaded locally.
        Falls back to synthetic if nothing is available.

        Preferred order: HDFS_v1 → Hadoop → BGL → HPC → synthetic
        """
        order = preferred_order or ["HDFS_v1", "Hadoop", "BGL", "HPC", "OpenStack"]
        for name in order:
            log_path = self._get_log_path(name)
            if log_path:
                logger.info(f"Using locally available dataset: {name}")
                return self.load(name, **kwargs)
        logger.info("No local datasets found. Using synthetic data.")
        return self._synthetic_fallback(
            kwargs.get("chunk_size", 20),
            kwargs.get("overlap", 5),
            kwargs.get("max_lines"),
        )

    def _read_lines(
        self,
        log_path: str,
        pattern: re.Pattern,
        max_lines: Optional[int],
    ) -> List[ParsedLine]:
        parsed = []
        with open(log_path, "r", errors="replace") as f:
            for i, raw in enumerate(f):
                if max_lines and i >= max_lines:
                    break
                line = parse_line_generic(raw, i, pattern)
                if line:
                    parsed.append(line)
                elif i < 5:
                    logger.debug(f"Line {i} did not match pattern: {raw[:80]!r}")
        return parsed

    def _synthetic_fallback(
        self,
        chunk_size: int = 20,
        overlap: int = 5,
        max_lines: Optional[int] = None,
    ) -> List[Document]:
        """Generate synthetic HDFS logs as a last resort."""
        from src.ingestion.ingestor import generate_synthetic_hdfs_logs, chunk_logs
        lines = generate_synthetic_hdfs_logs(n_blocks=200, lines_per_block=40)
        path = "/tmp/synthetic_hdfs.log"
        with open(path, "w") as f:
            f.write("\n".join(lines))
        docs = chunk_logs(path, chunk_size=chunk_size, overlap=overlap, max_lines=max_lines)
        for doc in docs:
            doc.metadata["dataset"] = "synthetic"
        return docs

    def dataset_stats(self, docs: List[Document]) -> Dict:
        """Compute summary statistics for a loaded document list."""
        from collections import Counter
        labels = Counter(d.metadata.get("label", "Unknown") for d in docs)
        datasets = Counter(d.metadata.get("dataset", "unknown") for d in docs)
        total_lines = sum(d.metadata.get("n_lines", 0) for d in docs)
        return {
            "total_chunks": len(docs),
            "total_lines": total_lines,
            "label_distribution": dict(labels),
            "datasets": dict(datasets),
            "anomaly_rate": round(labels.get("Anomaly", 0) / max(len(docs), 1), 4),
        }
