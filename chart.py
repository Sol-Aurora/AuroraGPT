"""Render the study with no browser or plotting dependency."""
import json
import sys
from pathlib import Path


def render(report):
    runs = report["runs"]
    rows = runs["restart"]["metrics"]["history"]
    full = runs["full"]["metrics"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 470">',
           '<title>Training and held-out cross-entropy by update</title>',
           '<rect width="660" height="470" rx="16" fill="#10182b"/>',
           '<g font-family="system-ui,sans-serif" fill="#eef4ff" font-size="15">',
           '<text x="32" y="39" font-size="22" font-weight="bold">What changes after a restart?</text>',
           '<text x="32" y="66">Cross-entropy in nats per character · lower is better</text>']
    for label, x, color in [("Held out", 32, "#64edcf"), ("Train", 160, "#ffbb72"),
                            ("Continuous probes", 260, "#e3eaff")]:
        svg.append(f'<text x="{x}" y="99" fill="{color}">{label}</text>')
    for tick in range(5):
        y = 400 - tick * 65
        svg.append(f'<path d="M60 {y}h540" stroke="#33425b"/>'
                   f'<text x="32" y="{y+5}">{tick}</text>')
    for step in range(0, 201, 40):
        svg.append(f'<text x="{60+step*2.7}" y="427" text-anchor="middle">{step}</text>')
    svg.append('<text x="330" y="454" text-anchor="middle">Optimizer updates</text>'
               '<path d="M330 140V400" stroke="#e7aaff" stroke-dasharray="4 5"/>'
               '<text x="330" y="129" fill="#e7aaff" text-anchor="middle">Restart at 100</text>')
    for label in ("unigram", "bigram"):
        y = 400 - 65 * full["nats"][label]
        svg.append(f'<path d="M60 {y}h540" stroke="#9caecc" stroke-dasharray="5 5"/>'
                   f'<text x="598" y="{y-6}" text-anchor="end" fill="#bdcce4">{label}</text>')
    for key, color in [("training", "#ffbb72"), ("validation", "#64edcf")]:
        points = " ".join(f'{60+r["step"]*2.7},{400-65*r[key]}' for r in rows)
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for r in full["history"]:
            x, y = 60 + r["step"] * 2.7, 400 - 65 * r[key]
            svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#10182b" stroke="#e3eaff" stroke-width="2"/>')
        svg.append(f'<text x="609" y="{y+5}" fill="{color}">{r[key]:.2f}</text>')
    svg.append("</g></svg>")
    return "\n".join(svg)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.with_suffix(".svg").write_text(render(json.loads(path.read_text())), encoding="utf8")
