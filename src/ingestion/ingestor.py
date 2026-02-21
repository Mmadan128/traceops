# src/ingestion/ingestor.py
# Parses HDFS log files, chunks them into overlapping windows, yields LangChain Documents.

import re
import os
import csv
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# Regex for HDFS log line
LOG_RE = re.compile(
    r"^(?P<date>\d{6})\s+"
    r"(?P<time>\d{6})\s+"
    r"(?P<pid>\d+)\s+"
    r"(?P<level>\w+)\s+"
    r"(?P<component>[\w.$]+):\s+"
    r"(?P<message>.+)$"
)

# Block ID extraction (HDFS-specific)
BLOCK_RE = re.compile(r"blk_-?\d+")


@dataclass
class LogLine:
    date: str
    time: str
    pid: str
    level: str
    component: str
    message: str
    block_ids: List[str]
    raw: str
    line_no: int


def parse_log_line(raw: str, line_no: int) -> Optional[LogLine]:
    """Parse a single HDFS log line, returns None on failure."""
    m = LOG_RE.match(raw.strip())
    if not m:
        return None
    d = m.groupdict()
    return LogLine(
        date=d["date"],
        time=d["time"],
        pid=d["pid"],
        level=d["level"],
        component=d["component"],
        message=d["message"],
        block_ids=BLOCK_RE.findall(d["message"]),
        raw=raw.strip(),
        line_no=line_no,
    )


def load_labels(label_path: str) -> Dict[str, str]:
    """Load anomaly_label.csv, returns {block_id: label}."""
    labels: Dict[str, str] = {}
    if not os.path.exists(label_path):
        logger.warning(f"Label file not found: {label_path}. Proceeding without labels.")
        return labels
    with open(label_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[row["BlockId"]] = row["Label"]
    logger.info(f"Loaded {len(labels)} block labels from {label_path}")
    return labels


def chunk_logs(
    log_path: str,
    chunk_size: int = 20,
    overlap: int = 5,
    label_path: Optional[str] = None,
    max_lines: Optional[int] = None,
) -> List[Document]:
    """Read and chunk a log file into overlapping LangChain Documents."""
    labels = load_labels(label_path) if label_path else {}
    parsed: List[LogLine] = []

    logger.info(f"Reading log file: {log_path}")
    with open(log_path, "r", errors="replace") as f:
        for i, raw in enumerate(f):
            if max_lines and i >= max_lines:
                break
            line = parse_log_line(raw, i)
            if line:
                parsed.append(line)

    logger.info(f"Parsed {len(parsed)} valid log lines")

    documents: List[Document] = []
    step = chunk_size - overlap

    for chunk_idx, start in enumerate(range(0, len(parsed), step)):
        chunk = parsed[start : start + chunk_size]
        if not chunk:
            break

        text = "\n".join(l.raw for l in chunk)
        block_ids = list({bid for l in chunk for bid in l.block_ids})
        levels = list({l.level for l in chunk})

        # Determine anomaly label: if any block in chunk is anomalous, mark chunk
        label = "Unknown"
        if labels:
            chunk_labels = {labels.get(bid, "Normal") for bid in block_ids}
            label = "Anomaly" if "Anomaly" in chunk_labels else "Normal"

        meta = {
            "chunk_id": chunk_idx,
            "start_line": chunk[0].line_no,
            "end_line": chunk[-1].line_no,
            "block_ids": block_ids,
            "levels": levels,
            "label": label,
            "n_lines": len(chunk),
        }
        documents.append(Document(page_content=text, metadata=meta))

    logger.info(f"Created {len(documents)} document chunks (chunk_size={chunk_size}, overlap={overlap})")
    return documents


def generate_synthetic_hdfs_logs(n_blocks: int = 50, lines_per_block: int = 30) -> List[str]:
    """
    Generate synthetic HDFS-format logs when the real dataset is not available.
    Useful for CI/testing.
    """
    import random
    templates = [
        "Receiving block {blk} src: /10.250.19.{a}:{pa} dest: /10.250.19.{b}:{pb}",
        "Served block {blk} to /10.250.19.{a}",
        "PacketResponder {blk} Exception java.io.IOException",
        "writeBlock {blk} received exception java.io.IOException",
        "BLOCK* NameSystem.allocateBlock: /test/file_{f}. {blk}",
        "BLOCK* NameSystem.addStoredBlock: blockMap updated: {blk} is added to {ip} size 67108864",
        "DatanodeRegistration({ip}:50010, storageID=DS-{ds}, infoPort=50075): Heartbeat",
        "Verification succeeded for {blk}",
    ]
    levels = ["INFO", "WARN", "ERROR", "INFO", "INFO", "INFO"]
    components = [
        "dfs.DataNode$PacketResponder",
        "dfs.FSNamesystem",
        "dfs.DataNode$DataXceiver",
        "dfs.NameNode",
    ]

    lines = []
    for b in range(n_blocks):
        blk = f"blk_{random.randint(-9999999999, -1)}"
        for i in range(lines_per_block):
            date = f"08110{random.randint(9,9)}"
            time_str = f"{random.randint(0,23):02d}{random.randint(0,59):02d}{random.randint(0,59):02d}"
            pid = random.randint(10000, 99999)
            level = random.choice(levels)
            component = random.choice(components)
            tmpl = random.choice(templates)
            msg = tmpl.format(
                blk=blk,
                a=random.randint(1, 255),
                b=random.randint(1, 255),
                pa=random.randint(40000, 60000),
                pb=random.randint(40000, 60000),
                f=b,
                ip=f"10.250.19.{random.randint(1,50)}",
                ds=random.randint(100000000, 999999999),
            )
            lines.append(f"{date} {time_str} {pid} {level} {component}: {msg}")
    return lines


def load_or_generate(
    log_path: str,
    label_path: Optional[str] = None,
    chunk_size: int = 20,
    overlap: int = 5,
    max_lines: Optional[int] = None,
) -> List[Document]:
    """Load real HDFS logs if available, otherwise generate synthetic data."""
    if os.path.exists(log_path):
        return chunk_logs(log_path, chunk_size, overlap, label_path, max_lines)

    logger.warning(f"Log file not found at {log_path}. Generating synthetic data.")
    synthetic_path = "/tmp/synthetic_hdfs.log"
    lines = generate_synthetic_hdfs_logs(n_blocks=100, lines_per_block=40)
    with open(synthetic_path, "w") as f:
        f.write("\n".join(lines))
    return chunk_logs(synthetic_path, chunk_size, overlap, label_path=None, max_lines=max_lines)
