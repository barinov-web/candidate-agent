"""ASGI entry point: `uvicorn candidate_agent.app:app`."""

from .factory import create_app

app = create_app()
