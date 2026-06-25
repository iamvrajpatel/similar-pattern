from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy import create_engine as create_sync_engine
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, sessionmaker

from pattern_find.infrastructure.config import Settings


class SyncSessionAdapter:
    """Async-shaped wrapper used only for local synchronous SQLite development."""

    def __init__(self, session: Session):
        self._session = session

    def add(self, instance: object) -> None:
        self._session.add(instance)

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        return self._session.execute(*args, **kwargs)

    async def scalar(self, *args: Any, **kwargs: Any) -> Any:
        return self._session.scalar(*args, **kwargs)

    async def scalars(self, *args: Any, **kwargs: Any) -> Any:
        return self._session.scalars(*args, **kwargs)

    async def get(self, *args: Any, **kwargs: Any) -> Any:
        return self._session.get(*args, **kwargs)

    async def flush(self) -> None:
        self._session.flush()

    async def commit(self) -> None:
        self._session.commit()

    async def rollback(self) -> None:
        self._session.rollback()

    async def close(self) -> None:
        self._session.close()

    def get_bind(self) -> Any:
        return self._session.get_bind()


class SyncSessionContext:
    def __init__(self, factory: sessionmaker[Session]):
        self._factory = factory
        self._adapter: SyncSessionAdapter | None = None

    async def __aenter__(self) -> SyncSessionAdapter:
        self._adapter = SyncSessionAdapter(self._factory())
        return self._adapter

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._adapter is not None:
            await self._adapter.close()


class SyncSessionFactory:
    def __init__(self, factory: sessionmaker[Session]):
        self._factory = factory

    def __call__(self) -> SyncSessionContext:
        return SyncSessionContext(self._factory)


def is_sync_sqlite_url(url: str) -> bool:
    return url.startswith("sqlite://")


def create_engine(settings: Settings) -> AsyncEngine | Engine:
    if is_sync_sqlite_url(settings.database.url):
        return create_sync_engine(settings.database.url, future=True)
    return create_async_engine(settings.database.url, pool_pre_ping=True, future=True)


def create_session_factory(
    engine: AsyncEngine | Engine,
) -> async_sessionmaker[AsyncSession] | SyncSessionFactory:
    if isinstance(engine, Engine):
        return SyncSessionFactory(sessionmaker(engine, expire_on_commit=False, autoflush=False))
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def session_scope(session_factory: Any) -> AsyncIterator[Any]:
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
