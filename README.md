# Strong Converse and Non-Stabilizer Separations on the Seven-Site Crossed Bell Graph

Manuscript source, compiled PDF, and standalone zero-float exact symbolic verification script by Jing Qian (ORCID: 0009-0009-2961-3648).

| Directory | Paper | Hexagon | Zenodo |
|---|---|---|---|
| `paper_7site` | Strong Converse and Non-Stabilizer Separations on the Seven-Site Crossed Bell Graph | [hexagon:2612.12374](https://hexagonmath.org/2612.12374) | [10.5281/zenodo.25797725](https://doi.org/10.5281/zenodo.25797725) |

## Main Results

- **Exponential strong converse (Theorem 1):** For every trace-nonincreasing separable map on the seven-site crossed Bell graph $G_7(b,w)$ ($0 \le w \le 3b$, $\Delta = 3b - w$),
  $p^{1/4} F \le 2^{4b - \Delta/24} / K$.
  At $w = 2b$ this answers Willy Nilsson's seven-site open question (`certxiv:2612.00075v3`, Section 8) in the negative:
  $23/6 \le C_{\mathrm{CKA}} = C_{\mathrm{GHZ}}^{\mathrm{LOCC}} \le C_{\mathrm{GHZ}}^{\mathrm{SEP}} \le 95/24 < 4 = \tau$,
  with stability under Nilsson-pattern variable weights and exact pure catalysis, plus the finite-block bound $F_{\mathrm{SEP}}^*(16) \le 2^{-1/12}$ at $b=1, w=2$. Determining the exact capacity inside $[23/6, 95/24]$ remains open.
- **Direct decoding and CKA converse (Theorem 2):** Coherent dilation, seven-site Gaussian erasure, random binning, and mirror symmetrization give $\sum_t (\sum_j \sqrt{p_{t,j}})^2 \le 2^{4b-\Delta/24}$, $R_{\mathrm{obs}} \le 4b - \Delta/24$ (deterministic), and one-shot $K(1-\epsilon)^2 \le 2^{4b-\Delta/24}$.
- **Exact restricted capacities (Theorem 3):** $11/3$ for the two-cut isometric relaxation and $15/4$ for public LOCC with port-factorizing effects at $B, C$.
- **Methodological obstructions (Theorem 4):** Scalar spectral filters of $T=(K/D)\rho_W^\Gamma$ incur $\Omega(b^{-7})$ split-norm error even under tensor-power regularization; separate marginal fidelities on a common physical tensor can stay at least $1/768$ at zero overlap.
- **Finite-length non-stabilizer separations (Theorem 5):** Exact algebraic three-round interactive Bell-triangle protocol achieving $F \ge \frac{3\sqrt{3}}{2}-2 > 0.598076$, zero-terminal-communication four-cycle protocol achieving $F > 0.57198$ at $(1,2,16)$, exact heralded $K=12$ ($p=1/3$) at $b=1$, exact heralded optimum $27$ bits ($p=1/4$) at $b=7$, and heralded rate $4$ via Strassen--Behrend sets.

## Run the Exact Symbolic Verifier

Uses only the Python 3.9+ standard library (zero floats, zero built-in complex numbers, zero third-party packages). Keep assertions enabled (do not pass `-O`).

```sh
(cd paper_7site && python3 -B verify_7site.py)
```

The script exits with status `0`, empty standard error, and terminal line `PASS` in roughly one second. The bundled `verify_7site.log` is captured directly from this command.

## Scope

All dimension-independent inequalities, limiting tensor-power arguments, and analytic proofs are established in `paper_7site/main.tex`. The script `paper_7site/verify_7site.py` independently certifies all finite algebraic identities, exact radical/ring arithmetic certificates, tree inventories, packing inequalities, and combinatorial constructions cited in the paper.

Released under the MIT License.
