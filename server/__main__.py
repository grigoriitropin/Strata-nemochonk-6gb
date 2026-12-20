"""Entry point for `python3 -m server`."""
from __future__ import annotations

from server.openai_server import main

if __name__ == "__main__":
    raise SystemExit(main())
