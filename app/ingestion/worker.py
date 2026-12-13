"""Placeholder worker. The real ingestion loop arrives in Step 5."""

import logging
import time

from app.core.config import get_settings
from app.core.logging import configure_logging

logger = logging.getLogger(__name__)


def main() -> None:
    configure_logging(get_settings().log_level)
    logger.info("worker started (placeholder, nothing to do yet)")
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
