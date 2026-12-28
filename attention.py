"""Softmax attention with temperature, and the entropy of its weights."""
import math

LOGITS = (2.0, 1.0, 0.0, -1.0)  # synthetic scores, chosen by hand
TEMPERATURES = (0.5, 1.0, 2.0)


def softmax_attention(logits, temperature):
    """Return softmax(logits / temperature) as a list of weights."""
    if not logits:
        raise ValueError("logits must not be empty")
    if not (temperature > 0 and math.isfinite(temperature)):
        raise ValueError("temperature must be a positive finite number")
    if not all(math.isfinite(z) for z in logits):
        raise ValueError("logits must be finite numbers")
    top = max(logits)
    # Shift by the maximum before dividing, so a tiny temperature cannot give inf - inf.
    scaled = []
    for z in logits:
        gap = z - top
        if math.isfinite(gap):
            scaled.append(gap / temperature)
        else:  # the gap itself overflowed: opposite signs, so dividing first is safe
            scaled.append(z / temperature - top / temperature)
    exps = [math.exp(s) for s in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def entropy_terms(weights):
    """Each weight's share of the entropy, -p ln p, in nats (0 for p = 0)."""
    return [-p * math.log(p) if p > 0 else 0.0 for p in weights]


def entropy(weights):
    return sum(entropy_terms(weights))
