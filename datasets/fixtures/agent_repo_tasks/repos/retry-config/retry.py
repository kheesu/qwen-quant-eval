"""Retry scheduling driven by config.json (no sleeping; pure calculation)."""

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).with_name("config.json")


def load_config():
    return json.loads(CONFIG_PATH.read_text())


def delays():
    """The delay before each retry attempt, in seconds."""
    config = load_config()
    base = config["base_delay_seconds"]
    factor = config["backoff_factor"]
    return [base * factor**attempt for attempt in range(config["max_retries"])]


def total_wait():
    return sum(delays())
