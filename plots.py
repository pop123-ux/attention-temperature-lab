"""Hand-written SVG charts for the experiment."""
import math

from attention import entropy, entropy_terms, softmax_attention

INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
TEMP_COLORS = ("#84b9f3", "#257de0", "#0f4a96")   # one blue, light to dark
TOKEN_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")


def _text(x, y, s, size=13, color=INK, anchor="middle", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def _rect(x, y, w, h, color, tip):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{color}"><title>{tip}</title></rect>')


def _line(x1, y1, x2, y2, color=GRID, dash=""):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}"{extra}/>'


def _svg(width, height, label, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="sans-serif" role="img" '
            f'aria-label="{label}">\n<rect width="100%" height="100%" fill="#ffffff"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def weights_svg(logits, temperatures):
    """One panel per temperature, all on the same 0-1 scale."""
    base, height = 300, 220
    body = [_text(380, 28, "Attention weights: same logits, three temperatures", 17, weight="bold")]
    for tick in (0, 0.25, 0.5, 0.75, 1):
        y = base - tick * height
        body += [_line(50, y, 740, y), _text(42, y + 4, f"{tick:g}", 11, MUTED, "end")]
    for i, (t, color) in enumerate(zip(temperatures, TEMP_COLORS)):
        left = 60 + i * 230
        weights = softmax_attention(logits, t)
        body.append(_rect(left + 45, 46, 12, 12, color, f"T = {t:g}"))
        body.append(_text(left + 65, 57, f"T = {t:g}", 14, anchor="start", weight="bold"))
        for j, (z, p) in enumerate(zip(logits, weights)):
            x = left + j * 52
            body.append(_rect(x, base - p * height, 40, p * height, color,
                              f"T={t:g}, logit {z:g}: weight {p:.3f}"))
            body.append(_text(x + 20, base - p * height - 5, f"{p:.3f}", 11))
            body.append(_text(x + 20, base + 18, f"{z:g}", 12))
            body.append(_text(x + 20, base + 36, f"{z / t:g}", 12, MUTED))
    body.append(_text(380, base + 60, "Under each bar: logit (black), then logit / T (grey), "
                      "which is what softmax sees", 12, MUTED))
    return _svg(760, 380, "Attention weights at each temperature", body)


def entropy_svg(logits, temperatures):
    """Stacked bars: how much each token adds to the entropy."""
    ceiling = math.log(len(logits))
    base, scale = 320, 170
    body = [_text(300, 28, "Entropy, split into each token's -p ln p (nats)", 17, weight="bold")]
    for tick in (0, 0.5, 1.0):
        y = base - tick * scale
        body += [_line(50, y, 470, y), _text(42, y + 4, f"{tick:g}", 11, MUTED, "end")]
    top = base - ceiling * scale
    body.append(_line(50, top, 470, top, MUTED, "5 4"))
    body.append(_text(50, top - 6, f"maximum ln {len(logits)} = {ceiling:.3f} (all weights equal)",
                      11, MUTED, "start"))
    for i, t in enumerate(temperatures):
        x = 90 + i * 130
        weights = softmax_attention(logits, t)
        y = base
        for z, p, term, color in zip(logits, weights, entropy_terms(weights), TOKEN_COLORS):
            h = term * scale
            y -= h
            body.append(_rect(x, y, 70, max(h - 2, 0.5), color,
                              f"T={t:g}, logit {z:g}: p={p:.3f}, -p ln p={term:.3f}"))
        body.append(_text(x + 35, y - 6, f"H = {entropy(weights):.3f}", 13, weight="bold"))
        body.append(_text(x + 35, base + 18, f"T = {t:g}", 13))
    for j, (z, color) in enumerate(zip(logits, TOKEN_COLORS)):
        y = 140 + j * 24
        body += [_rect(490, y, 12, 12, color, f"logit {z:g}"),
                 _text(508, y + 11, f"logit {z:g}", 12, anchor="start")]
    return _svg(600, 360, "Entropy of the attention weights at each temperature", body)
