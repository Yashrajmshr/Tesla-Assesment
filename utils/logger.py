"""
Logger utility -- wraps TensorBoard SummaryWriter + CSV fallback.
Handles mixed-key rows (train metrics vs eval metrics) without crashing.
"""

import os
import csv
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False


class Logger:
    """
    Dual-output logger:
      - TensorBoard (if available)
      - CSV file (always)

    Handles rows with different key sets (train vs eval metrics) by
    tracking all fieldnames ever seen and rewriting the CSV header
    whenever new columns appear.
    """

    def __init__(self, log_dir: str = "logs"):
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.csv_path     = os.path.join(log_dir, "training_" + ts + ".csv")
        self._all_fields  = []      # grows as new metric keys are discovered
        self._rows_buffer = []      # in-memory buffer, flushed every N rows
        self._csv_written = False   # True once at least one flush has occurred

        if _TB_AVAILABLE:
            tb_dir = os.path.join(log_dir, "tb_" + ts)
            self.writer = SummaryWriter(log_dir=tb_dir)
            print("[Logger] TensorBoard logs -> " + tb_dir)
        else:
            self.writer = None
            print("[Logger] TensorBoard not available - CSV only.")

        print("[Logger] CSV logs -> " + self.csv_path)

    def log(self, episode: int, **metrics):
        """
        Log a dictionary of scalar metrics for a given episode.
        New columns (e.g. eval/* keys that appear at ep 100) are added safely.
        """
        row = {"episode": episode}
        row.update(metrics)

        # Accumulate all fieldnames ever seen (preserves insertion order)
        for k in row:
            if k not in self._all_fields:
                self._all_fields.append(k)

        self._rows_buffer.append(row)

        # Flush every 10 rows
        if len(self._rows_buffer) >= 10:
            self._flush_csv()

        # TensorBoard scalar logging
        if self.writer is not None:
            for k, v in metrics.items():
                try:
                    self.writer.add_scalar(k, float(v), global_step=episode)
                except (ValueError, TypeError):
                    pass

    def close(self):
        """Flush remaining rows and close all handles."""
        self._flush_csv()
        if self.writer is not None:
            self.writer.close()

    def _flush_csv(self):
        """
        Rewrite the CSV file with the full (possibly expanded) header.
        All previously written rows are re-read and combined with the buffer.
        This is safe and fast since RL log CSVs are tiny (<5 MB).
        """
        if not self._rows_buffer:
            return

        existing_rows = []
        if self._csv_written and os.path.exists(self.csv_path):
            with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                existing_rows = list(reader)

        all_rows = existing_rows + self._rows_buffer

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=self._all_fields,
                extrasaction="ignore",
                restval="",
            )
            writer.writeheader()
            writer.writerows(all_rows)

        self._rows_buffer = []
        self._csv_written = True
