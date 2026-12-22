# Signed confidence limits for the W-jet discriminant

[Supplement, Secs. S2.4–S2.5](paper/supplement.pdf#page=5) · [Implementation](../../src/inpac_certifier_core.py#L265-L291) · [Support and curvature checks](analysis/w_checks.py) · [All 512 signed records](records/w/sides.csv)

## Reduction to two bounded scores

Condition on training. For $s=+1$ bound the upper endpoint, and for $s=-1$ negate the bound to obtain the lower endpoint. The response is fixed in this test. Under the tested law the nonnegative density ratio has $E_0 w=1$ and $E_0 w^2\le 1+B^2$. Write $Z_i=s(h_W-g(Y_i))-t$, $z=E[Z_i\mid X]$, and $\psi(x)=(x_+)^2/(2\eta)$ for $\eta>0$. By $wz\le\psi(z)+\eta w^2/2$,

$$
sE_P h_W\le t+\eta(1+B^2)/2+E_0\psi(z)+E_Q[sg(Y)] .
$$

The MC score must have conditional expectation at least $\psi(z)$. The single simulation uses $\psi(Z_1)$ by Jensen. For the paired score we use the following bound on the conditional mean.

## Proposal and curvature

Fit a truth-space linear spline to the mean of the two predictions on the first 2,400 training pairs. It uses one-dimensional hat functions, selected interactions and a ridge of 0.002 excluding the intercept, with numerical diagonal stabilization of $10^{-7}$. Clip to the analytic range $[g_-,g_+]$, then to the range of predictions on the remaining 1,600 training pairs, expanded by 0.02 within the analytic range. These are the proposal and interval-tuning subsets of the training data. The original predictor itself uses a separate 2,600/1,400 subdivision of those same 4,000 training pairs. Nothing is learned from the 12,000 evaluation pairs.

Let $a=s(h_W-\hat m(X))-t$. Both $a$ and $Z_i$ lie in $[\ell,u]$. For $s=+1$ this is $[-g_+-t,1-g_--t]$, and for $s=-1$ it is $[g_--1-t,g_+-t]$. The observation score is $G=sg(Y)$ with $M_G=g_+$ or $-g_-$ respectively. Define

$$
\eta L(a)=
\begin{cases}
1 & a>0,\\
0 & a\le0,\ u\le0,\\
(u/(u-a))^2 & a\le0<u .
\end{cases}
$$

$$
S=\psi(a)+\psi'(a)((Z_1+Z_2)/2-a)+L(a)(Z_1-a)(Z_2-a)/2.
$$

Conditional independence turns the product into $(z-a)^2$ in expectation. For $a>0$ the quadratic equals $z^2/(2\eta)$. For $a\le0$ the tangent vanishes, and $x/(x-a)$ is nondecreasing for $0<x\le u$. Thus $E[S\mid X]\ge\psi(z)$ also when the proposal is inaccurate. This establishes the score inequality in Eq. (S7) under the conditional independence assumption.

## Deterministic caps and replay

For fixed $a$, the paired score is affine in each argument separately, so its maximum occurs at a corner of the square. At a mixed corner the product is nonpositive and the tangent is bounded by $\psi((\ell+u)/2)$. At an equal corner $x$, use $L(a)\le1/\eta$. The resulting bound

$$
F(x,a)=\psi(a)+\psi'(a)(x-a)+(x-a)^2/(2\eta)
$$

is $x^2/(2\eta)$ for $a\ge0$ and $(x-a)^2/(2\eta)$ otherwise. At $x=u$ its maximum is attained at $a=\ell$. At $x=\ell$ a maximizer is $a=u$. Hence the deterministic cap is

$$
M_S=\max\{F(u,\ell),F(\ell,u),\psi((\ell+u)/2)\}.
$$

Single uses $M_S=\psi(u)$. With the exact 85/15 evaluation quotas the per-observation weights are $1/9000$, also for control data. Apply Theorem S2.7 with the fixed-stratum argument in S2.5, $\delta=0.02$ per sign, and reserve 0.01 for the independent reference. The effective dose is the minimum of the training dose, $0.95m/(M_S-c_S)$ and $0.95n_Q/(M_G-c_Q)$. All betting factors are at least 0.05. For the held-out simulation and observation scores the two log sums have terms $\log(1+D(c_S-S_i)/m)$ and $\log(1+D(c_Q-G_j)/n_Q)$.

In the [signed records](records/w/sides.csv), add constant, mean_s, mean_g, log_penalty, bend_s and bend_q to get value. The two bend terms are the log corrections. The field plain refers to the underlying unstratified routine. For any frozen side use its own $\eta$ and add $\eta(B'^2-0.376^2)/2$ to value. Then negate the lower side, intersect with [0,1], and flag any empty intersection. The [radius table](records/results/frozen_radius.csv) uses this rule with no refitting. The background test requires the assumption at the null. The injected blocks measure empirical sensitivity and do not establish coverage for the injected law.
