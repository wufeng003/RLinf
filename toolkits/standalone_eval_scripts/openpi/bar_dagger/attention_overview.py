# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Combine a completed rollout's attention images into a single overview."""

from pathlib import Path
import re
import tempfile

from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont


def _font(size: int):
    for name in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def save_attention_overview(attention_dir: Path, rollout_stem: str) -> Path:
    """Save the original left and right panels in prediction order, without scaling."""
    pattern = re.compile(rf"{re.escape(rollout_stem)}_prediction_(\d+)")
    predictions = []
    for path in attention_dir.iterdir():
        match = pattern.fullmatch(path.name)
        if path.is_dir() and match:
            predictions.append((int(match.group(1)), path))
    predictions.sort(key=lambda item: item[0])
    if not predictions:
        raise ValueError(f"No attention predictions found in {attention_dir}")

    with Image.open(predictions[0][1] / "left.png") as first:
        width, height = first.size
    margin, gap, header, row_header, row_gap = 28, 20, 112, 40, 16
    canvas = Image.new(
        "RGB",
        (margin * 2 + width * 2 + gap, header + len(predictions) * (row_header + height + row_gap) + margin),
        "#eef1f5",
    )
    draw = ImageDraw.Draw(canvas)
    title_font, column_font, row_font = _font(32), _font(23), _font(20)
    draw.text(
        (margin, 14),
        f"Rollout {rollout_stem.removeprefix('rollout_')} · 注意力热力图总览",
        font=title_font,
        fill="#192435",
    )
    draw.text((margin, 64), "左相机 / Left camera", font=column_font, fill="#35465b")
    draw.text((margin + width + gap, 64), "右相机 / Right camera", font=column_font, fill="#35465b")
    for index, (number, prediction_dir) in enumerate(predictions):
        y = header + index * (row_header + height + row_gap)
        draw.text((margin, y + 4), f"预测 {number:02d}  /  Prediction {number:02d}", font=row_font, fill="#1b2b3c")
        for side_index, side in enumerate(("left", "right")):
            with Image.open(prediction_dir / f"{side}.png") as image:
                if image.size != (width, height):
                    raise ValueError(f"Inconsistent image size: {prediction_dir / (side + '.png')}")
                canvas.paste(image.convert("RGB"), (margin + side_index * (width + gap), y + row_header))

    output = attention_dir / f"{rollout_stem}_左右相机注意力总图.png"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".attention_overview_", suffix=".png", dir=attention_dir, delete=False
        ) as f:
            temporary = Path(f.name)
            canvas.save(f, format="PNG", compress_level=1)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output
