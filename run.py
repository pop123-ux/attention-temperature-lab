"""Run the experiment: print the numbers and write the SVG plots."""
from pathlib import Path

from attention import LOGITS, TEMPERATURES, entropy, softmax_attention
from plots import entropy_svg, weights_svg

OUT = Path(__file__).parent / "plots"


def main():
    OUT.mkdir(exist_ok=True)
    for t in TEMPERATURES:
        weights = softmax_attention(LOGITS, t)
        shown = ", ".join(f"{p:.3f}" for p in weights)
        print(f"T={t:<4g} weights=[{shown}]  entropy={entropy(weights):.3f} nats")
    for name, draw in (("weights.svg", weights_svg), ("entropy.svg", entropy_svg)):
        (OUT / name).write_text(draw(LOGITS, TEMPERATURES), encoding="utf-8")
        print(f"wrote plots/{name}")


if __name__ == "__main__":
    main()
