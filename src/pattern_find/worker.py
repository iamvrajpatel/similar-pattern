from __future__ import annotations

import asyncio
import logging

from pattern_find.infrastructure.config import load_settings
from pattern_find.infrastructure.logging import configure_logging


async def main() -> None:
    settings = load_settings()
    configure_logging(settings.app.log_level)
    logging.getLogger(__name__).info("worker ready; invoke API jobs for now")
    while True:
        await asyncio.sleep(3600)


if __name__ == "__main__":
    asyncio.run(main())

