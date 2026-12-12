# Exact Released Algorithm

This note describes `pullback/adapter.py` and the corresponding unchanged
`training/moe1b/code/pullback_math.py`. It is a description, not a replacement
implementation. All indices below follow the code: the first successful inner
optimizer step has counter `t = 0`.

## 1. Capture the Base Update

Before the base optimizer step, save the FP32 master matrix `W_old`. After its
ordinary decoupled weight decay and update, let the resulting matrix be `W`.
Define `h = lr * wd` and observe the signed displacement

```text
D = (1 - h) W_old - W.
```

Thus a positive `D` is the quantity subtracted by the base optimizer. It is not
the raw gradient, and already includes the optimizer's step size and direction.
Using the displacement preserves the native optimizer's exact arithmetic.
The hooks run before the master weights are copied back into the BF16 model.

## 2. Scheduled Coefficients

Let `T` be the total number of steps, `s = floor(.2 T)`, `p = floor(.3 T)`:

```text
u_t = 0                                      if t < s
u_t = min(1, (t - s + 1) / max(1, p - s))     if s <= t < p
u_t = (1 + cos(pi * clip((t-p+1)/(T-p),0,1)))/2   otherwise
f_t = u_t * clip(lr / max_lr, 0, 1)
a_t = gamma * linear_scale * f_t
b_t = gamma * f_t.
```

If both coefficients are zero, the hook makes no weight correction. Counters
still advance with the ordinary inner optimizer step. There is no late
negative-coefficient contraction stage in this two-phase variant.

## 3. Logical Matrix and Depth Scaling

For zero-based layer `l` in an `L`-layer model:

```text
d_l = 2 * (1 - (l + .5) / L).
```

Split group-interleaved QKV according to `num_query_groups`, heads and head
dimension; do not divide the rows into three contiguous thirds. Split SwiGLU
FC1 into gate/up halves. Apply the same correction function independently to
Q, K, V, O, gate, up and down. For MoE, do so independently for each local expert.
Write fused-matrix results back explicitly because reshape/split may copy.

## 4. Shape and Adaptive Norm Compensation

For one logical matrix, with scalar epsilon `1e-12`:

```text
r = max(||W||_F, epsilon)
X = W / r
candidate(c) = r * Y(c) / max(||Y(c)||_F, epsilon)
Y(c) = X + c a_t d_l X - c b_t d_l X X^T X
R = ||D||_F / (h r + epsilon)
alpha = R / (1 + R)
P = candidate(1) * (1 + alpha h).
```

For `h >= 0`, `alpha` is between zero and one, so the nominal norm multiplier
is between `1` and `1 + h`. It compensates for at most part of the ordinary
decay at this step; it does not replace or disable that decay. No extra
`0.75` floor or earlier manual sensitivity table is present in this version.

For a nonzero normalized singular value `x_i`, the polynomial multiplies it by
`1 + a_t d_l - b_t d_l x_i^2` before norm restoration. Norm restoration couples
these changes: a larger effective rank does not imply that every absolute
singular value increases, nor does it guarantee improved generalization.

## 5. Module-Adaptive Protection

```text
cost = <D, P - W>_F
slope = <D, W>_F
c = 1                                  if cost <= 0
c = min(1, h * max(0, -slope) / cost)    otherwise.
```

If `c <= 0`, return `W` unchanged (including skipping compensation).
If `0 < c < 1`, recompute `candidate(c)` and then multiply by `1 + alpha h`.
Otherwise use `P`. This is the actual implemented protection; it is not a
second norm-budget constraint or a guarantee that the nonlinear loss cannot
increase. In particular, the compensation multiplier is not additionally
multiplied by `c`, and the code does not perform a second acceptance test after
recomputing the smaller polynomial correction.

## 6. Checkpoint State

`pullback_step` and the serialized config live in native optimizer parameter
groups. The handle rejects mismatched configuration and duplicate attachment.
Install hooks before optimizer-state loading. Full reproducibility additionally
requires the data-position and RNG semantics described in REPRODUCIBILITY.md.
