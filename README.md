# attention-temperature-lab

How temperature changes softmax attention, on four fixed synthetic logits `[2, 1, 0, -1]`.
The logits were chosen by hand; no dataset or trained model is involved.

## Run

Python 3, standard library only. No packages to install.

```bash
python3 run.py                  # prints the numbers, writes plots/*.svg
python3 -m unittest discover -s tests -t .
```

## Results

| T | weights | entropy (nats) | top / second |
|---|---|---|---|
| 0.5 | 0.865, 0.117, 0.016, 0.002 | 0.455 | 7.389 |
| 1 | 0.644, 0.237, 0.087, 0.032 | 0.948 | 2.718 |
| 2 | 0.455, 0.276, 0.167, 0.102 | 1.245 | 1.649 |

![Attention weights](plots/weights.svg)

![Entropy](plots/entropy.svg)

## Why it happens

Softmax only sees `z / T`, and the ratio of two weights is

    p_i / p_j = exp((z_i - z_j) / T)

The top two logits are 1 apart, so their ratio is `exp(1 / T)`. A small `T` stretches the
gaps and one token takes most of the weight. A large `T` shrinks them and the weights even out.

Entropy `H = -sum(p ln p)` measures that spread. It is 0 when one token has all the weight
and `ln 4 = 1.386` when all four are equal. More precisely, writing `beta = 1 / T`,

    dH/dT = Var_p(z) / T^3

where `Var_p(z)` is the variance of the logits under the attention weights. It is never
negative, so raising `T` never lowers entropy. It is zero only when all logits are equal.

## Numerical safety

Logits and temperature must be finite, and the temperature positive; otherwise
`softmax_attention` raises `ValueError`. This includes `-inf`, so masking a position
that way is not supported. The maximum logit is subtracted before dividing by `T`,
which keeps very small temperatures from producing `inf - inf = NaN`.

## Limits

One hand-picked logit vector, one query, no keys or values. It shows the mechanism; it says
nothing about how temperature affects a trained model's quality.
