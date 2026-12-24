# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Record experiment loss measurements and render a plot at the end of training."""

import json
import math
from pathlib import Path

from typing_extensions import NotRequired, TypedDict

from rlinf.utils.logging import get_logger


class LossPoint(TypedDict):
    step: int
    train_loss: float
    validation_loss: NotRequired[float]


class LossHistory:
    """Save non-overlapping SFT loss averages and plot them at training end."""

    def __init__(self, directory: Path, *, restored_step: int, window: int):
        directory.mkdir(parents=True, exist_ok=True)
        self._window = window
        self._losses: list[float] = []
        self._path = directory / "loss_history.jsonl"
        self._plot_path = directory / "loss_curves.png"
        self._points: list[LossPoint] = []
        if self._path.is_file():
            points = [
                json.loads(line)
                for line in self._path.read_text().splitlines()
                if line.strip()
            ]
            self._points = [point for point in points if point["step"] <= restored_step]
            if len(self._points) != len(points):
                self._write_history()

    def update(
        self,
        step: int,
        loss: float,
        *,
        final: bool,
        validation_loss: float | None = None,
    ) -> None:
        """Record a completed step and flush at window boundaries or training end."""
        self._losses.append(float(loss))
        if step % self._window and not final and validation_loss is None:
            return
        train_loss = math.fsum(self._losses) / len(self._losses)
        self._losses.clear()
        if self._points and step <= self._points[-1]["step"]:
            raise ValueError(
                f"Expected a loss measurement after step {self._points[-1]['step']}, got {step}."
            )
        point: LossPoint = {"step": step, "train_loss": train_loss}
        if validation_loss is not None:
            point["validation_loss"] = float(validation_loss)
        self._points.append(point)
        self._write_history()

    def _write_history(self) -> None:
        pending = self._path.with_suffix(".tmp")
        pending.write_text(
            "".join(json.dumps(point, allow_nan=False) + "\n" for point in self._points)
        )
        pending.replace(self._path)

    def save_plot(self) -> None:
        """Write the training curve and the validation curve when available."""
        if not self._points:
            get_logger().warning(
                "No recorded loss measurements for %s.", self._plot_path.parent
            )
            return

        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(9, 5), dpi=160, layout="constrained")
        axes = figure.subplots()
        axes.plot(
            [point["step"] for point in self._points],
            [point["train_loss"] for point in self._points],
            marker=".",
            label="Training loss",
        )
        validation = [point for point in self._points if "validation_loss" in point]
        if validation:
            axes.plot(
                [point["step"] for point in validation],
                [point["validation_loss"] for point in validation],
                marker=".",
                label="Validation loss",
            )
        axes.set(xlabel="Training step", ylabel="Loss")
        axes.xaxis.set_major_formatter("{x:,.0f}")
        axes.grid(alpha=0.25)
        axes.legend()
        pending = self._plot_path.with_suffix(".tmp")
        FigureCanvasAgg(figure).print_png(pending)
        pending.replace(self._plot_path)
        get_logger().info("Saved loss curves to %s.", self._plot_path)
