from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

from pattern_find.infrastructure.config import ExportSettings


class ImageExportService:
    def __init__(self, settings: ExportSettings):
        self.settings = settings

    def export_occurrence(
        self,
        symbol: str,
        timeframe: str,
        current_window: pd.DataFrame,
        historical_window: pd.DataFrame,
        future_window: pd.DataFrame,
        metadata: dict[str, Any],
    ) -> list[dict[str, Any]]:
        date = str(metadata.get("historical_date", "unknown"))[:10]
        folder = Path(self.settings.folder) / symbol / timeframe / date
        folder.mkdir(parents=True, exist_ok=True)
        specs = [
            ("current_window", current_window, None),
            ("historical_matching_window", historical_window, None),
            ("overlay_comparison", historical_window, current_window),
            ("future_movement", future_window, None),
            ("full_context", pd.concat([historical_window, future_window]), None),
        ]
        exports: list[dict[str, Any]] = []
        for image_type, primary, overlay in specs:
            path = folder / f"{metadata.get('pattern_number', 0)}_{image_type}.png"
            self._render(path, primary, overlay, f"{symbol} {timeframe} {image_type}", metadata)
            exports.append({"image_type": image_type, "path": str(path), "metadata": metadata})
        return exports

    def _render(
        self,
        path: Path,
        primary: pd.DataFrame,
        overlay: pd.DataFrame | None,
        title: str,
        metadata: dict[str, Any],
    ) -> None:
        frame = primary.copy()
        frame["open_time"] = pd.to_datetime(frame["open_time"])
        x_axis = list(range(len(frame)))
        fig, axes = plt.subplots(4, 1, figsize=(self.settings.image_width / 160, self.settings.image_height / 160), sharex=True)
        ax_price, ax_volume, ax_atr, ax_rsi = axes
        self._draw_candles(ax_price, frame)
        if "ema_12" in frame:
            ax_price.plot(x_axis, frame["ema_12"], label="EMA 12", linewidth=0.9)
        if overlay is not None and not overlay.empty:
            normalized_primary = frame["close"] / frame["close"].iloc[0] - 1
            normalized_overlay = overlay["close"].astype(float).reset_index(drop=True) / float(overlay["close"].iloc[0]) - 1
            ax_price.clear()
            ax_price.plot(range(len(normalized_primary)), normalized_primary, label="historical")
            ax_price.plot(range(len(normalized_overlay)), normalized_overlay, label="current")
        ax_price.set_title(
            f"{title} | similarity={metadata.get('similarity_score', 'n/a')} | return={metadata.get('future_return', 'n/a')}"
        )
        ax_price.legend(loc="best")
        ax_volume.bar(x_axis, frame["volume"], color="#63748a", width=0.8)
        ax_volume.set_ylabel("Volume")
        if "atr" in frame:
            ax_atr.plot(x_axis, frame["atr"], color="#b56b45")
        ax_atr.set_ylabel("ATR")
        if "rsi" in frame:
            ax_rsi.plot(x_axis, frame["rsi"], color="#467a69")
            ax_rsi.axhline(70, color="#a94442", linestyle="--", linewidth=0.8)
            ax_rsi.axhline(30, color="#3c763d", linestyle="--", linewidth=0.8)
        ax_rsi.set_ylabel("RSI")
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)

    @staticmethod
    def _draw_candles(axis: plt.Axes, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        width = 0.6
        for index, row in frame.reset_index(drop=True).iterrows():
            color = "#0f766e" if float(row["close"]) >= float(row["open"]) else "#b45309"
            low = float(row["low"])
            high = float(row["high"])
            open_price = float(row["open"])
            close_price = float(row["close"])
            body_low = min(open_price, close_price)
            body_height = max(abs(close_price - open_price), 1e-9)
            axis.vlines(index, low, high, color=color, linewidth=0.9)
            axis.add_patch(
                Rectangle(
                    (index - width / 2, body_low),
                    width,
                    body_height,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.85,
                )
            )
        axis.plot(range(len(frame)), frame["close"].astype(float), color="#17202a", linewidth=0.7, alpha=0.65, label="close")
        axis.set_xlim(-1, len(frame) + 1)
