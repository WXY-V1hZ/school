from pathlib import Path

import cairo
import gi

gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg

WIDTH, HEIGHT = 1600, 900


def export(folder, names, pdf=None):
    for name in names:
        svg = Rsvg.Handle.new_from_file(str(folder / f"{name}.svg"))
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH * 2, HEIGHT * 2)
        surface.set_device_scale(2, 2)
        viewport = Rsvg.Rectangle()
        viewport.width, viewport.height = WIDTH, HEIGHT
        svg.render_document(cairo.Context(surface), viewport)
        surface.write_to_png(str(folder / f"{name}.png"))
        if pdf is not None:
            svg.render_document(cairo.Context(pdf), viewport)
            pdf.show_page()


def render(root):
    for group, names in [
        ("formal", ("gap", "paired", "convergence", "behavior")),
        ("effort", ("overview", "tradeoff")),
    ]:
        folder = root / group
        with cairo.PDFSurface(str(folder / f"{group}.pdf"), WIDTH, HEIGHT) as pdf:
            export(folder, names, pdf)
    for path in (root / "effort").glob("*/eil51.svg"):
        export(path.parent, ("eil51",))


if __name__ == "__main__":
    render(Path(__file__).resolve().parents[1] / "figures" / "exp1")
