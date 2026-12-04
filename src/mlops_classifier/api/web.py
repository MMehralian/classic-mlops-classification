"""Serving of the browser interface, kept separate from the JSON API.

The interface is static: three files and a generated JSON schema, handed to the
browser unchanged. All prediction logic stays behind ``/predict`` -- the page
calls the same endpoint any other client does, so there is no second code path
that could disagree with it, and nothing here touches the model.

Static files live inside the package rather than at the repository root so that
``pip install .`` carries them into the wheel, and therefore into the container
image, which installs the package rather than copying the tree.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"


class StaticAssetsMissingError(RuntimeError):
    """The packaged static assets are absent, so the interface cannot be served."""

    def __init__(self, path: Path) -> None:
        super().__init__(
            f"static assets not found at {path}. They ship inside the package; "
            "an editable install needs no action, but a wheel built without them "
            "indicates a packaging problem."
        )


def register_web(app: FastAPI) -> None:
    """Mount the static assets and serve the interface at the root path.

    Called after the API router is included, so the explicit API routes keep
    precedence and this adds only ``/`` and ``/static/*``.

    Raises:
        StaticAssetsMissingError: if the assets are not present. Failing at
            startup rather than returning 404s per request makes a packaging
            mistake visible in the container's first log line.
    """
    if not INDEX_FILE.is_file():
        raise StaticAssetsMissingError(INDEX_FILE)

    # `html=False`: this mount serves assets only. The root page is its own
    # route below, so there is exactly one way to reach the interface.
    app.mount("/static", StaticFiles(directory=STATIC_DIR, html=False), name="static")

    @app.get(
        "/",
        include_in_schema=False,
        response_class=FileResponse,
        summary="The prediction interface",
    )
    async def index() -> FileResponse:
        """Serve the single-page interface.

        Excluded from the OpenAPI schema: it returns HTML for a browser, and
        listing it alongside the JSON endpoints would misrepresent the API's
        machine-readable surface. ``/docs`` remains the API's own entry point.
        """
        # No caching header. The page is small, and a stale copy after a deploy
        # would pair new JavaScript with an old schema -- the one failure mode
        # that is confusing rather than merely slow.
        return FileResponse(INDEX_FILE, media_type="text/html")
