"""Render simple, local editorial illustrations from Gemini image plans."""

import base64
import io
import re
import textwrap

from PIL import Image, ImageDraw, ImageFont

from schemas import ImageSpec


def _display_text(value: str, max_chars: int = 72) -> str:
    safe = value.encode("ascii", "ignore").decode("ascii").strip()
    safe = re.sub(r"\s+", " ", safe)
    return safe[:max_chars] or "A visual idea for this article"


def render_image(spec: ImageSpec, article_title: str) -> dict:
    """Create an embedded PNG card; no third-party image service is required."""
    width, height = 1200, 675
    image = Image.new("RGB", (width, height), "#10243A")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((46, 46, width - 46, height - 46), radius=34, fill="#183B56")
    draw.ellipse((820, -90, 1320, 410), fill="#1F7894")
    draw.ellipse((930, 350, 1260, 680), fill="#F2A65A")
    draw.rounded_rectangle((94, 102, 136, 570), radius=18, fill="#65D6C4")

    title_font = ImageFont.load_default(size=54)
    body_font = ImageFont.load_default(size=27)
    eyebrow_font = ImageFont.load_default(size=20)
    draw.text((178, 132), "BLOG VISUAL", fill="#A9E9DF", font=eyebrow_font)

    title = _display_text(article_title, 58)
    title_lines = textwrap.wrap(title, width=27)[:2]
    y = 205
    for line in title_lines:
        draw.text((178, y), line, fill="#F8FAFC", font=title_font)
        y += 68

    caption = _display_text(spec.prompt, 86)
    caption_lines = textwrap.wrap(caption, width=48)[:3]
    y += 20
    for line in caption_lines:
        draw.text((180, y), line, fill="#D5E4EF", font=body_font)
        y += 39

    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return {
        "image_id": spec.image_id,
        "alt_text": spec.alt_text,
        "placement_after": spec.placement_after,
        "data_uri": f"data:image/png;base64,{encoded}",
    }
