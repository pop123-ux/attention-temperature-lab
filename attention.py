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
    scaled = [z / temperature for z in logits]
    top = max(scaled)  # subtracting it leaves the result unchanged and avoids overflow
    exps = [math.exp(s - top) for s in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def entropy_terms(weights):
    """Each weight's share of the entropy, -p ln p, in nats (0 for p = 0)."""
    return [-p * math.log(p) if p > 0 else 0.0 for p in weights]


def entropy(weights):
    return sum(entropy_terms(weights))
