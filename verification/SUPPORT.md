# Positive-part calculation for the revised Fig. 3(c)

## Counterexample

Let $r$ take values $-1,+1$ with equal probabilities. Independently for each readout, add an error from $-20,0,20$ with probabilities $0.005,0.99,0.005$. The error variance is 4. Let $Z=(R_1+R_2)/(2\sqrt{3})$. Then $\mathrm{Var}(Z)=1$. Direct enumeration of the 18 outcomes gives

$$
\mathbb E[(Z+1.75)_+^2]=3.8965252521,\qquad
2\{\sqrt{(1+0.465^2)\mathbb E[(Z+1.75)_+^2]}-1.75\}=0.8538725.
$$

The normalized nonnegative weights $1\pm 0.465r$ attain 0.930. Rescaling thus fails as an upper bound. The original diagnostic is absent from the revised panel.

## Replacement

Write $R_i=h(X)-g(Y_i)$ for a frozen bounded predictor, with common conditional mean $r$ and two independent readouts given $X$. The expectation below is under the nominal law. For $w\geq0$, $\mathbb E w=1$, $\mathbb E(w-1)^2\leq B^2$, any sign $s$, real threshold $\lambda$ and frozen nonnegative $d(X)$, let

$$
T_s=(sR_1+\lambda+d)(sR_2+\lambda+d).
$$

The expectation conditional on $X$ equals $(sr+\lambda+d)^2$, which dominates $(sr+\lambda)_+^2$ pointwise. Dropping the negative part and applying Cauchy–Schwarz gives

$$
\mathbb E[w\,sr]\leq\sqrt{(1+B^2)\mathbb E[(sr+\lambda)_+^2]}-\lambda
\leq\sqrt{(1+B^2)\mathbb E[T_s]}-\lambda.
$$

For the example, $d=0$ and $\lambda=1/B$ return exactly $B$ per side. An unrescaled alternative follows from conditional Jensen using the mean of the two readouts.

## Finite-sample step

For the checks with $h,g,\widehat m\in[0,1]$, $\lambda\geq0$ and $0\le d\le[-s(h-\widehat m)-\lambda]_+$, one has $T_s\le U=(1+\lambda)^2$. The realized product can be negative. For independent evaluation rows, use

$$
K(u)=\prod_i\left(1+0.95\frac{u-T_{s,i}}{U-u}\right),\quad 0\leq u<U.
$$

The factors are positive and nondecreasing in $u$. At $u=\mathbb E T_s<U$ the product has expectation one. Invert the threshold $1/\delta$ for an upper bound, using $U$ if there is no crossing. If the mean is $U$, all observations equal $U$ almost surely. The numerical comparison uses 47,998 held-out pairs, 0.05/16 per signed check within that experiment, and 160 GeV as the physical unit. The 7.646 and 6.090 GeV entries at $B=0.465$ concern only the residual component. The model lower bounds in the last row refer to a separate Gaussian reference experiment.

Run `python -B verify.py 5`. See [signed scores](evidence/05/prospective/scores.csv), [paired implementation](manuscript/src/paired_support.py), [tests](manuscript/tests/test_paired_support.py) and [plotted values](evidence/08/figure3.csv).

![Updated panel including the paired-product comparison](figures/fig3.png)
