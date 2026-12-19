"""Render monochrome #000000/#FFFFFF potato PNG and multi-size Windows ICO icons."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer


def render_svg_to_image(svg_path: Path, size: int) -> Image.Image:
    renderer = QSvgRenderer(str(svg_path))
    if not renderer.isValid():
        raise RuntimeError(f"Invalid SVG: {svg_path}")

    qimg = QImage(size, size, QImage.Format.Format_RGBA8888)
    qimg.fill(Qt.GlobalColor.transparent)
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter)
    painter.end()

    raw_bytes = bytes(qimg.bits())
    return Image.frombytes("RGBA", (size, size), raw_bytes, "raw", "RGBA")


def main() -> None:
    assets_dir = Path(__file__).resolve().parent
    potato_svg = assets_dir / "potato.svg"
    tray_svg = assets_dir / "potato_tray.svg"

    app_png = render_svg_to_image(potato_svg, 256)
    app_png.save(assets_dir / "potato.png", format="PNG")

    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    ico_frames = [render_svg_to_image(potato_svg, s) for s in ico_sizes]
    ico_frames[-1].save(
        assets_dir / "potato.ico",
        format="ICO",
        append_images=ico_frames[:-1],
    )

    tray_png = render_svg_to_image(tray_svg, 128)
    tray_png.save(assets_dir / "potato_tray.png", format="PNG")
    print("Generated potato.png, potato.ico, and potato_tray.png")


if __name__ == "__main__":
    main()
