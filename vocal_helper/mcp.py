"""
Vocal Helper — Model Context Protocol (MCP) surface.

Adapter that exposes the FastAPI app defined in :mod:`vocal_helper.api`
as MCP tools so any MCP-aware host (agent runtimes, IDE
integrations, custom shells) can call ``transcribe`` / ``pipeline`` as
first-class tools. Uses :mod:`fastmcp`
(https://github.com/PrefectHQ/fastmcp) — one line wraps the whole
existing HTTP surface, so we never duplicate the route definitions.

Install the extra to pull in ``fastmcp``::

    pip install 'vocal-helper[api,mcp]'

Then run the MCP server::

    vocal-helper-mcp                 # entry point (see pyproject)
    # or, equivalently:
    python -m vocal_helper.mcp

Usage Example
-------------
>>> # Register http://127.0.0.1:8000/mcp in your client. It publishes the
>>> # routes under fastmcp's operation ids:
>>> #   transcribe_transcribe_post / pipeline_pipeline_post
>>> #   health_health_get / gui_gui_get
>>> # …with the same argument names as the FastAPI routes.

Author
------
Warith Harchaoui, Ph.D. , https://linkedin.com/in/warith-harchaoui/
"""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

try:
    from fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover
    _msg = (
        "The MCP surface requires the [mcp] extra. "
        "Install with: pip install 'vocal-helper[api,mcp]'"
    )
    # Run as the console script, a traceback would bury this one useful line;
    # a library import keeps the ImportError its callers catch.
    if os.path.basename(sys.argv[0]).startswith("vocal-helper-mcp"):
        raise SystemExit(_msg) from None
    raise ImportError(_msg) from exc

# Reuse the exact same FastAPI app — MCP is a thin wrapper on top.
from vocal_helper.api import app

# ``FastMCP`` mounts an MCP endpoint on the existing FastAPI app; we
# store the wrapped instance at module scope so downstream code (tests,
# ASGI runners) can access both the FastAPI app and the MCP handler.
mcp = FastMCP.from_fastapi(
    app=app,
    name="vocal-helper",
    instructions=(
        "Vocal Helper MCP tools: transcribe an audio file, or run the full "
        "offline pipeline (VAD + diarization + STT + optional Gemma summary)."
    ),
)
_mcp_app = mcp.http_app(path="/mcp", json_response=True)
_orig_lifespan = app.router.lifespan_context


@asynccontextmanager
async def _mcp_lifespan(target_app: Any) -> AsyncIterator[None]:
    """Run the API's own lifespan and FastMCP's together, the MCP one inside.

    FastMCP's session manager only starts in its app's lifespan, which a mounted
    sub-app never gets: without this wrapper ``/mcp`` has no session manager
    to serve its requests.
    """
    async with _orig_lifespan(target_app), _mcp_app.lifespan(target_app):
        yield


app.router.lifespan_context = _mcp_lifespan
for _route in _mcp_app.routes:
    app.router.routes.append(_route)


def main(argv: list[str] | None = None) -> None:
    """
    Entry point for the ``vocal-helper-mcp`` console script.

    Boots the FastAPI app (which now serves both the ``/…`` HTTP routes
    and the MCP endpoint) with ``uvicorn`` in single-worker mode. Meant
    for local / container usage; behind a real load balancer use
    ``uvicorn`` / ``gunicorn`` directly. The bind comes from ``--host`` /
    ``--port`` or ``VOCAL_HELPER_HOST`` / ``VOCAL_HELPER_PORT``. A click
    command, so ``--help`` answers instead of starting the server.
    """
    import click

    @click.command(context_settings={"help_option_names": ["-h", "--help"]})
    @click.option("--host", envvar="VOCAL_HELPER_HOST", default="0.0.0.0", show_default=True)
    @click.option("--port", envvar="VOCAL_HELPER_PORT", default=8000, type=int, show_default=True)
    def serve(host: str, port: int) -> None:
        """Serve the vocal-helper HTTP API with its MCP endpoint."""
        import logging

        import os_helper as osh
        import uvicorn

        # Warnings and errors reach stderr through one handler.
        osh.init_logging(level=logging.WARNING, stdout=False)
        # Single worker keeps whisper.cpp + pyannote model instances in a
        # shared process (no reload storms across workers).
        uvicorn.run(app, host=host, port=port, workers=1)

    serve.main(args=argv, prog_name="vocal-helper-mcp")


if __name__ == "__main__":  # pragma: no cover
    main()
