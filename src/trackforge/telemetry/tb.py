import numbers
from pathlib import Path

from stable_baselines3.common.logger import KVWriter, Logger
from torch.utils.tensorboard import SummaryWriter


class PurgingTensorBoardWriter(KVWriter):
    def __init__(self, folder: str | Path, purge_step: int | None = None):
        self.writer = SummaryWriter(log_dir=str(folder), purge_step=purge_step)

    def write(self, key_values, key_excluded, step: int = 0) -> None:
        for key, value in key_values.items():
            excluded = key_excluded.get(key) or ()

            if "tensorboard" in excluded:
                continue

            if isinstance(value, numbers.Number) and not isinstance(value, bool):
                self.writer.add_scalar(key, float(value), step)

        self.writer.flush()

    def close(self) -> None:
        self.writer.close()


def make_logger(tb_dir: Path | None, purge_step: int | None) -> Logger:
    formats = [] if tb_dir is None else [PurgingTensorBoardWriter(tb_dir, purge_step)]

    return Logger(folder=None if tb_dir is None else str(tb_dir), output_formats=formats)
