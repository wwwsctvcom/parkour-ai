"""Shared ROI masking and aspect-preserving input preprocessing."""

from __future__ import annotations

from typing import Iterable

from PIL import Image, ImageDraw


Region = tuple[int, int, int, int]


def validate_region(region: Iterable[int] | None, size: tuple[int, int], name: str) -> Region | None:
    if region is None:
        return None
    values = tuple(int(value) for value in region)
    if len(values) != 4:
        raise ValueError(f"{name} must be [left, top, width, height]")
    left, top, width, height = values
    screen_width, screen_height = size
    if left < 0 or top < 0 or width <= 0 or height <= 0:
        raise ValueError(f"{name} requires left/top >= 0 and width/height > 0")
    if left + width > screen_width or top + height > screen_height:
        raise ValueError(f"{name} {values} exceeds image size {size}")
    return values


def crop_game_view(
    image: Image.Image,
    capture_region: Iterable[int] | None = None,
    exclude_regions: Iterable[Iterable[int]] = (),
) -> Image.Image:
    """Crop the main game ROI and cover optional full-screen areas irrelevant to the policy."""
    source = image.convert("RGB")
    region = validate_region(capture_region, source.size, "capture_region")
    if region:
        left, top, width, height = region
        source = source.crop((left, top, left + width, top + height))
        offset_x, offset_y = left, top
    else:
        offset_x, offset_y = 0, 0

    draw = ImageDraw.Draw(source)
    for index, excluded in enumerate(exclude_regions):
        left, top, width, height = validate_region(excluded, image.size, f"exclude_regions[{index}]")
        x0, y0 = max(left, offset_x), max(top, offset_y)
        x1, y1 = min(left + width, offset_x + source.width), min(top + height, offset_y + source.height)
        if x0 < x1 and y0 < y1:
            draw.rectangle((x0 - offset_x, y0 - offset_y, x1 - 1 - offset_x, y1 - 1 - offset_y), fill=(0, 0, 0))
    return source


def crop_top_fraction(image: Image.Image, fraction: float) -> Image.Image:
    """Remove the fixed top HUD band before policy input preprocessing."""
    if not 0.0 <= fraction < 0.45:
        raise ValueError("crop_top_fraction must be between 0 and 0.45")
    source = image.convert("RGB")
    top = round(source.height * fraction)
    if top <= 0:
        return source
    if top >= source.height:
        raise ValueError("crop_top_fraction removes the whole image")
    return source.crop((0, top, source.width, source.height))


def letterbox_to(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize without distortion and pad to an explicit rectangle."""
    if width < 32 or height < 32:
        raise ValueError("letterbox width/height must be at least 32")
    source = image.convert("RGB")
    scale = min(width / source.width, height / source.height)
    resized_width = max(1, round(source.width * scale))
    resized_height = max(1, round(source.height * scale))
    resized = source.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(resized, ((width - resized_width) // 2, (height - resized_height) // 2))
    return canvas


def letterbox(image: Image.Image, image_size: int) -> Image.Image:
    """Resize without distortion and pad to a square using a constant neutral border."""
    if image_size < 32:
        raise ValueError("image_size must be at least 32")
    return letterbox_to(image, image_size, image_size)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def model_input_array(image: Image.Image, image_size: int) -> "np.ndarray":
    """Torch-free NCHW float32 preprocessing shared by the OpenVINO backend."""
    import numpy as np

    array = np.asarray(letterbox(image, image_size), dtype=np.float32) / 255.0
    array = (array - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])
