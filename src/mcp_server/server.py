
import asyncio
import json
import logging
import os
import sys
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    Tool,
    TextContent,
    CallToolResult,
    ListToolsResult,
)

from src.mcp_server.pipeline import TraceOpsPipeline

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("traceops.mcp")

server = Server("traceops")
_pipeline: TraceOpsPipeline | None = None


def get_pipeline() -> TraceOpsPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("Initialising TraceOps pipeline (first tool call)…")
        _pipeline = TraceOpsPipeline()
        _pipeline.init()
        logger.info("Pipeline ready.")
    return _pipeline


TOOLS: list[Tool] = [
    Tool(
        name="retrieve_logs",
        description=(
            "Hybrid BM25 + FAISS retrieval over the HDFS log corpus with "
            "reciprocal rank fusion and CrossEncoder reranking.  Returns the "
            "top-k most relevant log chunks for the given query."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language query about log events.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default 5).",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 20,
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="score_confidence",
        description=(
            "Compute a calibrated confidence score (0–1) for a candidate "
            "response against a set of retrieved log chunks.  Returns "
            "grounding, consistency, and citation sub-scores plus a "
            "suggest / review / abstain verdict."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "response1": {
                    "type": "string",
                    "description": "Primary candidate response text.",
                },
                "response2": {
                    "type": "string",
                    "description": "Secondary (self-consistency) response text.",
                },
                "context_docs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Retrieved log chunk texts used as evidence.",
                },
            },
            "required": ["response1", "response2", "context_docs"],
        },
    ),
    Tool(
        name="run_agent_query",
        description=(
            "Run a full TraceOps agent query through the LangGraph state "
            "machine: retrieve → reason → confidence → policy → output.  "
            "Returns the final structured answer with confidence metadata."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language question about log events.",
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="knowledge_graph_context",
        description=(
            "Query the log knowledge graph for entity relationships "
            "(block IDs, DataNode hosts, error codes) relevant to the query.  "
            "Returns a short context string suitable for prompt injection."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Entity or event to look up in the knowledge graph.",
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="list_anomalies",
        description=(
            "Return a sample of log chunks labelled as anomalous in the "
            "ingested corpus.  Useful for quick triage."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of anomaly chunks to return (default 10).",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 50,
                },
            },
        },
    ),
    Tool(
        name="pipeline_status",
        description="Return the current initialisation status of the TraceOps pipeline.",
        inputSchema={"type": "object", "properties": {}},
    ),
]


@server.list_tools()
async def list_tools() -> ListToolsResult:
    return ListToolsResult(tools=TOOLS)


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> CallToolResult:
    logger.info(f"Tool call: {name} args={list(arguments.keys())}")

    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None, _dispatch, name, arguments
        )
        return CallToolResult(content=[TextContent(type="text", text=result)])
    except Exception as exc:
        logger.exception(f"Tool {name!r} raised: {exc}")
        error_payload = json.dumps({"error": str(exc), "tool": name})
        return CallToolResult(
            content=[TextContent(type="text", text=error_payload)],
            isError=True,
        )


def _dispatch(name: str, arguments: dict[str, Any]) -> str:
    if name == "pipeline_status":
        status = "ready" if _pipeline is not None else "not_initialised"
        return json.dumps({"status": status})

    pipeline = get_pipeline()

    if name == "retrieve_logs":
        return pipeline.retrieve_logs(
            query=arguments["query"],
            top_k=int(arguments.get("top_k", 5)),
        )

    if name == "score_confidence":
        return pipeline.score_confidence(
            response1=arguments["response1"],
            response2=arguments["response2"],
            context_docs=arguments["context_docs"],
        )

    if name == "run_agent_query":
        return pipeline.run_agent_query(query=arguments["query"])

    if name == "knowledge_graph_context":
        return pipeline.knowledge_graph_context(query=arguments["query"])

    if name == "list_anomalies":
        return pipeline.list_anomalies(limit=int(arguments.get("limit", 10)))

    raise ValueError(f"Unknown tool: {name!r}")


async def main() -> None:
    logger.info("TraceOps MCP server starting (stdio transport)…")
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
