# Sharp Lipschitz thresholds and an exact contraction metric for Riemann–Liouville Dirichlet problems

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25330656.svg)](https://doi.org/10.5281/zenodo.25330656)

This repository contains the code and the numerical results for the article

> A. T. Zaidi, *Sharp Lipschitz thresholds and an exact contraction metric for Riemann–Liouville Dirichlet problems*, submitted for publication, 2026.

The article studies uniform existence and uniqueness for the two-point problem

$$-D_{a+}^{\alpha}u(t)=f(t,u(t)),\qquad u(a)=0,\quad u(b)=M_2,\qquad 1<\alpha\le 2,$$

when $f$ is globally Lipschitz in $u$ with constant $K$. The sharp condition is $K<\lambda_1=z_\alpha/L^{\alpha}$, where $z_\alpha$ is the smallest positive zero of $E_{\alpha,\alpha}(-z)$. The script reproduces every number, table and figure coordinate of the numerical section of the article, together with additional experiments that are reported only here. It also computes the certified enclosures of $z_\alpha$, which are proved in ball arithmetic.

## Contents

| File or folder | Description |
|---|---|
| `numerics_fractional_bvp.py` | Main script: all numerical experiments and the certified enclosures |
| `check_certificates.py` | Independent check of the certificate files in exact rational arithmetic |
| `requirements.txt` | Package versions used for the reported run |
| `numerical_results/` | CSV files, the certificate of the near-order-one example and two PDF plots of the reported run |
| `logs/` | Output of the reported runs of both scripts |
| `CITATION.cff` | Citation metadata |
| `LICENSE` | MIT licence |

## Installation

Python 3.9 or later is required. The reported run used Python 3.13.18 on Linux.

```bash
git clone https://github.com/abdelhamidzaidi/sharp-lipschitz-rl-dirichlet.git
cd sharp-lipschitz-rl-dirichlet
python -m pip install -r requirements.txt
```

The packages are NumPy, SciPy, mpmath, Matplotlib and python-flint (the Python interface to the Arb ball-arithmetic library).

## Usage

```bash
python numerics_fractional_bvp.py --certificates-only   # certified enclosures only, about 10 s
python numerics_fractional_bvp.py                       # all results, about 10 min on one core
python check_certificates.py                            # checks the certificate files
```

Both modes write to `numerical_results/` and overwrite the files supplied with the repository; the regenerated files should coincide with them except for the timing column of the certificate files. For a clean run, delete the folder first. Running times are approximate and machine dependent.

Both modes start with regression tests of the Taylor coefficients used in the certificates, including the endpoint value $g_d^{(K)}(1)/K!=\binom{d}{K+1}$ and the case $d=2$, $K=1$. The program stops if a test fails, and it writes no certificate whose proof fails.

`check_certificates.py` verifies, in exact rational arithmetic, that the reported end points satisfy $L\le 1/c_+\le 1/c_-\le U$, the outward rounding, the relative widths, the numbers of rows and the orders in the certificate files, the containment of $\pi^2$ at $\alpha=2$, and the inequality $10.650\,c_+<1$ of the near-order-one example. After a full run it also checks that the 18 numerical reference zeros lie in their certified enclosures and that the proved gain bounds at $\alpha=1.001$ exceed 11.08 and 7.88. It does not re-prove the cell inequalities, which are established by the ball-arithmetic routine of the main script. Its last line states which checks were made:

- `all certificate and numerical root checks passed` after a full run;
- `certificate arithmetic checks passed; numerical root containment was not checked` after the certificate-only mode.

## Output files

The descriptions below refer to the content of the files rather than to table numbers, which depend on the version of the article. The file `certificate_example_7_2.txt` keeps the name it received in the first version; it contains the certificate of the example at $\alpha=1.001$ with Lipschitz constant $10$.

| File | Content |
|---|---|
| `certified_enclosures.csv` | Certified enclosures of $z_\alpha$, $n=20$, at twelve orders (appendix table of certified enclosures) |
| `certified_near_one.csv` | Certified enclosures near order one, $n=20$ (table of thresholds near order one) |
| `near_one_n12.csv`, `certificate_example_7_2.txt` | Certified bound $z_{1.001}\ge 1/c_+>10.650$, $n=12$ (example at $\alpha=1.001$) |
| `thresholds.csv` | Thresholds $1/\mathcal V_\alpha$, $1/\sqrt{\mathcal H_\alpha}$, $z_\alpha$ at twelve orders |
| `zero_checks.csv` | Brackets, residuals and precisions of the numerical zeros |
| `admissible_regions.csv` | Coordinates of the admissible regions (Figure 1) |
| `elementary_bounds.csv`, `dense_W_vs_HS.csv`, `lyapunov.csv` | Elementary bounds, comparison with the Hilbert–Schmidt threshold and with the Lyapunov-type bound |
| `z_minimum.csv` | Numerical minimum of $z_\alpha$ |
| `mixed_norms.csv`, `mixed_norms_sensitivity.csv` | Numerically optimized mixed norms |
| `near_one.csv` | Numerical gains near order one and proved lower bounds of the gains (rounded down) |
| `grid.csv`, `perron_checks.csv` | Product-integration eigenvalues on refined grids and Perron diagnostics |
| `example_near_one.csv` | Nonlinear iteration at $\alpha=1.001$ |
| `norms.csv` | Unweighted and adapted matrix norms (discrete exact-norm identity) |
| `contraction.csv`, `traces.csv` | Linear eigenmode experiment near resonance |
| `nonlinear.csv`, `solution.csv` | Nonlinear problem of order 3/2 |
| `manufactured.csv` | Manufactured solution |
| `branch.csv`, `branch_coefficient.csv` | Discrete bifurcating branch of $u=K A\tanh(u)$ |
| `versions.csv` | Python and package versions of the run |
| `thresholds.pdf`, `contraction.pdf` | Plots of the admissible regions and of the eigenmode experiment |

## Precision

Special functions are evaluated with mpmath at 45 decimal digits. The certified enclosures use 400-bit ball arithmetic, Taylor polynomials of degree 11 with a remainder of order 12, and exact decimal candidates $c_-$ and $c_+$; the printed end points are rounded outward. Matrix computations and scalar optimization are carried out in double precision. Computed maxima and minima ($W_\alpha$, $\mathcal V_{\alpha,2}$, the optimized mixed norms and the minimizer of $z_\alpha$) are numerical estimates; only the files `certified_*.csv`, `near_one_n12.csv` and the proved gain columns of `near_one.csv` contain proved bounds.

## Citation

If you use this code, please cite the article above; `CITATION.cff` gives the metadata. The article DOI will be added once it is published. Each release is archived on Zenodo; the concept DOI https://doi.org/10.5281/zenodo.25330656 always resolves to the latest version.

## Licence

The code is released under the MIT licence; see `LICENSE`.
