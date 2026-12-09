import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import structlog

from trackforge.telemetry.jsonl import JsonlWriter


@dataclass
class RunContext:
    run_id: str = "-"
    global_step: int = 0
    tier: int | None = None
    level: int = logging.INFO
    module_levels: dict[str, int] = field(default_factory=dict)
    writer: JsonlWriter | None = None
    console: bool = True


CONTEXT = RunContext()


def _inject(_, method_name, event_dict):
    event_dict["run_id"] = CONTEXT.run_id

    event_dict["global_step"] = CONTEXT.global_step

    event_dict["tier"] = CONTEXT.tier

    event_dict["wall_time"] = round(time.time(), 3)

    event_dict["level"] = "warning" if method_name == "warn" else method_name

    return event_dict


def _filter(_, __, event_dict):
    module = event_dict.get("module", "")

    threshold = CONTEXT.module_levels.get(module, CONTEXT.level)

    if logging.getLevelName(event_dict["level"].upper()) < threshold:
        raise structlog.DropEvent

    return event_dict


def _tee(_, __, event_dict):
    if CONTEXT.writer is not None:
        CONTEXT.writer.write(event_dict)

    if not CONTEXT.console:
        raise structlog.DropEvent

    return event_dict


def _console_view(_, __, event_dict):
    hidden = {"run_id", "wall_time", "ts", "module", "config", "packages"}

    return {k: v for k, v in event_dict.items() if k not in hidden}


def configure(console: bool = True) -> None:
    CONTEXT.console = console

    structlog.configure(
        processors=[
            _inject,
            _filter,
            structlog.processors.TimeStamper(fmt="iso", key="ts"),
            _tee,
            _console_view,
            structlog.dev.ConsoleRenderer(sort_keys=False),
        ],
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=False,
    )


def start_run_logging(run_dir: Path, run_id: str, level: str, module_levels: dict[str, str], console: bool) -> None:
    CONTEXT.run_id = run_id

    CONTEXT.level = logging.getLevelName(level.upper())

    CONTEXT.module_levels = {k: logging.getLevelName(v.upper()) for k, v in module_levels.items()}

    CONTEXT.writer = JsonlWriter(run_dir / "logs" / "train.jsonl")

    configure(console)


def stop_run_logging() -> None:
    if CONTEXT.writer is not None:
        CONTEXT.writer.close()

        CONTEXT.writer = None


def set_step(global_step: int, tier: int | None = None) -> None:
    CONTEXT.global_step = int(global_step)

    if tier is not None:
        CONTEXT.tier = int(tier)


def get_logger(module: str):
    return structlog.get_logger().bind(module=module)


configure()
