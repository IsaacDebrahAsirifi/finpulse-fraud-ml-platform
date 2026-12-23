"""Configuration for logging for Finpulse application."""

import logging
import sys


def configure_logging(level: int = logging.INFO) -> None:
    """Send application logs to standard error."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
