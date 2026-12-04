"""Application factory.

A factory rather than a module-level ``app`` so that importing this module has
no side effects: tests construct an application with their own settings, and
nothing deserialises a model at import time.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from mlops_classifier import __version__
from mlops_classifier.api.routes import router
from mlops_classifier.api.state import lifespan
from mlops_classifier.api.web import register_web
from mlops_classifier.config import Settings, get_settings
from mlops_classifier.logging_config import configure_logging, get_logger
from mlops_classifier.service import PredictionError

logger = get_logger(__name__)

DESCRIPTION = (
    "Breast Cancer Wisconsin classification. The positive class is **malignant**, "
    "encoded as `1` -- inverted from the raw scikit-learn dataset so that recall "
    "describes missed malignant cases. See `/model-info` for the class mapping."
)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application, wiring configuration, logging, and routes."""
    settings = settings or get_settings()
    configure_logging(settings)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.include_router(router)

    # After the router, so the JSON endpoints are matched first and the browser
    # interface only adds `/` and `/static/*`.
    register_web(app)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
        """Return 422 describing what was wrong, without echoing the values back.

        FastAPI's default handler includes the rejected ``input`` in the body.
        Two reasons not to: these are patient measurements, which have no place
        in an error payload or a log aggregator, and the value is not always
        serialisable -- a rejected NaN or Infinity makes the default handler
        raise ``ValueError`` while rendering the response, turning a clean 422
        into an unhandled 500.
        """
        details = [
            {"type": item["type"], "loc": list(item["loc"]), "msg": item["msg"]}
            for item in error.errors()
        ]
        logger.warning(
            "request validation failed",
            extra={
                "error_count": len(details),
                "error_types": sorted({d["type"] for d in details}),
            },
        )
        return JSONResponse(status_code=422, content={"detail": details})

    @app.exception_handler(PredictionError)
    async def _handle_prediction_error(_: Request, error: PredictionError) -> JSONResponse:
        """Return a 500 with the cause, instead of an unhandled traceback.

        Reached only by a model that cannot score input the schema accepted, so
        the message describes a server-side contract problem and is safe to
        return; it contains no request data.
        """
        logger.exception("prediction failed", exc_info=error)
        return JSONResponse(status_code=500, content={"detail": str(error)})

    return app
