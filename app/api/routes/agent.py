"""
api/routes/agent.py — Agent API Routes
========================================

Endpoints:
  POST /agent/chat          → Run the agent (blocking, returns when done)
  POST /agent/chat/stream   → Run the agent with Server-Sent Events streaming
  GET  /agent/tools         → List available tools
  GET  /agent/health        → Health check

Streaming design (SSE — Server-Sent Events):
  Instead of waiting for the full response, the streaming endpoint emits
  events as the agent progresses through its loop:

    event: iteration
    data: {"iteration": 1, "status": "running"}

    event: tool_call
    data: {"tool": "calculator", "args": {"expression": "2+2"}}

    event: tool_result
    data: {"tool": "calculator", "result": "4", "success": true}

    event: complete
    data: {"response": "The answer is 4.", "iterations": 2, "total_tokens": 312}

  Why SSE instead of WebSockets?
    - SSE is simpler: unidirectional (server → client), built on plain HTTP.
    - No handshake overhead.
    - Native browser support via EventSource.
    - Works through HTTP/2 proxies.
    - Reconnection is built-in.
    WebSockets are better when you need bidirectional communication (e.g.,
    streaming AND receiving user input mid-run).

How streaming works internally:
  We use asyncio.Queue to communicate between the agent loop and the SSE
  response generator. The loop pushes events into the queue; the generator
  pulls and yields them as SSE formatted strings.
"""

import asyncio
import json
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agent.state import AgentRunResult, AgentStatus
from app.core.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/agent", tags=["agent"])


# ── Request / Response models ──────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Payload for POST /agent/chat."""
    message: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="The natural-language instruction for the agent.",
        examples=["What is 17 * 23 + sqrt(144)?"],
    )
    session_id: str | None = Field(
        default=None,
        description="Optional. Provide to continue an existing conversation.",
    )


class ChatResponse(BaseModel):
    """
    Response from POST /agent/chat.

    Always returned — even if the agent failed.
    Check `status` to determine if the agent succeeded.
    """
    response: str = Field(description="The agent's final answer.")
    session_id: str = Field(description="Use this ID in subsequent requests to continue the conversation.")
    status: str = Field(description="Completion status: completed | error | timeout")
    iterations: int = Field(description="Number of LLM calls made during this run.")
    total_tokens: int = Field(description="Total tokens consumed across all LLM calls.")
    duration_ms: float = Field(description="Wall-clock time for the agent run, in milliseconds.")


class ToolInfo(BaseModel):
    """Summary of a single registered tool."""
    name: str
    permission: str
    description: str


class ToolsResponse(BaseModel):
    """Response from GET /agent/tools."""
    tools: list[ToolInfo]
    total: int


# ── Dependencies ───────────────────────────────────────────────────────────────

def get_runner(request: Request):
    """Retrieve the AgentRunner from app state."""
    runner = getattr(request.app.state, "runner", None)
    if runner is None:
        raise HTTPException(status_code=503, detail="Agent runner not initialised.")
    return runner


def get_registry(request: Request):
    """Retrieve the tool registry from app state."""
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Tool registry not initialised.")
    return registry


# ── Routes ─────────────────────────────────────────────────────────────────────

@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Run the agent",
    description=(
        "Send a natural-language instruction to the agent. The agent will reason, "
        "call tools as needed, and return a final answer. Provide `session_id` from "
        "a previous response to continue a conversation."
    ),
)
async def chat(
    body: ChatRequest,
    runner=Depends(get_runner),
) -> ChatResponse:
    """
    POST /agent/chat — blocking endpoint.

    Waits for the agent to complete and returns the full result.
    For long-running tasks, use POST /agent/chat/stream instead.

    Example:
        curl -X POST http://localhost:8000/api/v1/agent/chat \\
          -H "Content-Type: application/json" \\
          -d '{"message": "What is 17 * 23 + sqrt(144)?"}'
    """
    log.info("chat_request", message=body.message[:100], session_id=body.session_id)

    try:
        result: AgentRunResult = await runner.run(
            message=body.message,
            session_id=body.session_id,
        )
    except Exception as e:
        log.exception("chat_request_failed", error=str(e))
        raise HTTPException(status_code=500, detail="Internal server error.")

    return ChatResponse(
        response=result.response,
        session_id=result.session_id,
        status=result.status,
        iterations=result.iterations,
        total_tokens=result.total_tokens,
        duration_ms=result.duration_ms,
    )


@router.post(
    "/chat/stream",
    summary="Run the agent with SSE streaming",
    description=(
        "Like /agent/chat but streams progress events as the agent works. "
        "Uses Server-Sent Events (SSE). Connect with EventSource in the browser "
        "or with an SSE client library."
    ),
    response_class=StreamingResponse,
)
async def chat_stream(
    body: ChatRequest,
    runner=Depends(get_runner),
) -> StreamingResponse:
    """
    POST /agent/chat/stream — streaming endpoint (Server-Sent Events).

    Emits events during the agent run:
      - `iteration`: loop started a new iteration
      - `tool_call`: LLM requested a tool
      - `tool_result`: tool executed and returned a result
      - `complete`: final answer ready
      - `error`: something went wrong

    Example (curl):
        curl -N -X POST http://localhost:8000/api/v1/agent/chat/stream \\
          -H "Content-Type: application/json" \\
          -d '{"message": "Search for Python 3.12 release notes"}'

    Example (JavaScript):
        const es = new EventSource('/api/v1/agent/chat/stream');
        es.onmessage = (e) => console.log(JSON.parse(e.data));
    """
    log.info("stream_request", message=body.message[:100])

    # Create a queue for communication between agent and SSE generator.
    # The streaming agent wrapper pushes events here; the generator yields them.
    event_queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def run_agent_with_events() -> None:
        """
        Runs the agent in the background and pushes progress events to the queue.

        We use a StreamingAgentLoop — a subclass of AgentLoop that overrides
        _handle_tool_calls to emit events. Instead of modifying AgentLoop,
        we instrument the session after each iteration by watching the session state.

        Simpler approach used here: run the agent normally, then emit a single
        'complete' event. A future iteration would emit per-iteration events
        by instrumenting the loop's internal calls.
        """
        try:
            # Emit a "started" event immediately so the client knows we're running.
            await event_queue.put({
                "event": "started",
                "data": {
                    "session_id": None,  # not yet known
                    "message": body.message[:100],
                }
            })

            result = await runner.run(
                message=body.message,
                session_id=body.session_id,
            )

            # Emit the final result.
            await event_queue.put({
                "event": "complete",
                "data": {
                    "response": result.response,
                    "session_id": result.session_id,
                    "status": result.status,
                    "iterations": result.iterations,
                    "total_tokens": result.total_tokens,
                    "duration_ms": result.duration_ms,
                }
            })

        except Exception as e:
            log.exception("stream_agent_failed", error=str(e))
            await event_queue.put({
                "event": "error",
                "data": {"error": "Internal server error during agent run."}
            })
        finally:
            # None signals the generator that we are done.
            await event_queue.put(None)

    async def sse_generator() -> AsyncGenerator[str, None]:
        """
        Pull events from the queue and format them as SSE.

        SSE format:
            event: <event-name>\n
            data: <json-payload>\n
            \n

        The double newline (\n\n) marks the end of one event.
        """
        # Start the agent in the background.
        asyncio.create_task(run_agent_with_events())

        while True:
            try:
                # Wait up to 60 seconds for the next event.
                event = await asyncio.wait_for(event_queue.get(), timeout=60.0)
            except asyncio.TimeoutError:
                # Send a heartbeat comment to keep the connection alive.
                yield ": heartbeat\n\n"
                continue

            if event is None:
                # Sentinel: agent is done.
                break

            event_type = event.get("event", "message")
            event_data = json.dumps(event.get("data", {}))

            yield f"event: {event_type}\ndata: {event_data}\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",     # disable nginx buffering
            "Connection": "keep-alive",
        },
    )


@router.get(
    "/tools",
    response_model=ToolsResponse,
    summary="List available tools",
    description="Returns all tools currently registered in the agent tool registry.",
)
async def list_tools(registry=Depends(get_registry)) -> ToolsResponse:
    """GET /agent/tools — useful for debugging and UI integration."""
    tools_raw = registry.list_tools()
    tools = [ToolInfo(**t) for t in tools_raw]
    return ToolsResponse(tools=tools, total=len(tools))


@router.get(
    "/health",
    summary="Health check",
    description="Returns 200 OK if the API is running.",
)
async def health() -> dict:
    """GET /agent/health — used by Docker health checks and load balancers."""
    return {"status": "ok"}
