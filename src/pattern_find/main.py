from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError

from pattern_find.api.routes import router
from pattern_find.domain.exceptions import ExternalServiceError, NotFoundError, PatternFindError, ValidationError
from pattern_find.infrastructure.binance import BinanceFuturesClient
from pattern_find.infrastructure.config import load_settings
from pattern_find.infrastructure.database import create_engine, create_session_factory
from pattern_find.infrastructure.logging import configure_logging
from pattern_find.infrastructure.models import Base
from pattern_find.infrastructure.repositories import ReferenceRepository
from pattern_find.infrastructure.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = load_settings()
    configure_logging(settings.app.log_level)
    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.binance_client = BinanceFuturesClient(settings.binance)
    app.state.vector_store = QdrantVectorStore(settings.qdrant)
    if hasattr(engine, "begin") and not hasattr(engine, "run_sync"):
        if engine.__class__.__module__.startswith("sqlalchemy.engine"):
            Base.metadata.create_all(engine)
        else:
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)
    else:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
    async with session_factory() as session:
        await ReferenceRepository(session).seed_defaults(settings.research.symbols, settings.research.timeframes)
        await session.commit()
    try:
        yield
    finally:
        await app.state.binance_client.close()
        await app.state.vector_store.close()
        dispose = engine.dispose()
        if hasattr(dispose, "__await__"):
            await dispose


def create_app() -> FastAPI:
    app = FastAPI(
        title="Pattern Find",
        version="0.1.0",
        description="Retrieval-augmented probabilistic pattern matching for Binance Futures.",
        lifespan=lifespan,
    )
    root = Path(__file__).resolve().parent
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=root / "views" / "static"), name="static")
    app.mount("/exports", StaticFiles(directory=Path("exports"), check_dir=False), name="exports")
    templates = Jinja2Templates(directory=root / "views" / "templates")

    @app.exception_handler(NotFoundError)
    async def not_found_handler(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ValidationError)
    async def validation_handler(_: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = []
        for error in exc.errors():
            clean = {key: value for key, value in error.items() if key != "ctx"}
            if "ctx" in error:
                clean["context"] = {key: str(value) for key, value in error["ctx"].items()}
            errors.append(clean)
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(ExternalServiceError)
    async def external_service_handler(_: Request, exc: ExternalServiceError) -> JSONResponse:
        logger.warning("external service unavailable: %s", exc)
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(SQLAlchemyError)
    async def database_error_handler(_: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.exception("database error")
        return JSONResponse(status_code=500, content={"detail": "Database operation failed."})

    @app.exception_handler(PatternFindError)
    async def app_error_handler(_: Request, exc: PatternFindError) -> JSONResponse:
        logger.exception("application error")
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unexpected error")
        return JSONResponse(status_code=500, content={"detail": "Unexpected server error."})

    @app.get("/", response_class=HTMLResponse)
    async def dashboard(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "dashboard.html")

    @app.get("/gallery", response_class=HTMLResponse)
    async def gallery_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "gallery.html")

    @app.get("/{page_name}", response_class=HTMLResponse)
    async def named_page(request: Request, page_name: str) -> HTMLResponse:
        known = {
            "downloader": "downloader.html",
            "embeddings": "embeddings.html",
            "vector-database": "vector_database.html",
            "search": "search.html",
            "analysis": "analysis.html",
            "sessions": "sessions.html",
            "settings": "settings.html",
        }
        template = known.get(page_name, "dashboard.html")
        return templates.TemplateResponse(request, template)

    return app
