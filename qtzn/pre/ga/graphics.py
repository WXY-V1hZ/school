from xml.sax.saxutils import escape


class Canvas:
    def __init__(self):
        self.parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" '
            'viewBox="0 0 1600 900" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">'
        ]
        self.box(0, 0, 1600, 900, "white")

    def text(self, x, y, value, size=23, color="#142f42", bold=False, anchor="start"):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def box(self, x, y, w, h, fill, r=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>')

    def dot(self, x, y, r, color):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def line(self, x, y, x2, y2, color="#dce5eb", width=1, dash="none"):
        self.polyline([(x, y), (x2, y2)], color, width, dash)

    def polyline(self, points, color="#dae3e9", width=1.5, dash="none"):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.parts.append(
            f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" '
            f'stroke-dasharray="{dash}" fill="none" stroke-linejoin="round"/>'
        )

    def svg(self):
        return "".join(self.parts) + "</svg>"
