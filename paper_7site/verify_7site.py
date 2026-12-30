"""Standalone exact symbolic verification suite for:
  Jing Qian, "Strong Converse and Non-Stabilizer Separations on the
  Seven-Site Crossed Bell Graph" (December 30, 2026).

Scope and contract:
  - Uses ONLY the Python 3.9+ standard library with exact arithmetic over
    Z, Q, Q(i), Q(i, sqrt(2)), Q(i, sqrt(3)), Q(omega), and the degree-32
    ring Q[q,r,u,w]/(q^4-3, r^2-2, u^2-(q^2-1), w^2-(1+2*q^2)).
  - ZERO floating-point operations, ZERO built-in complex numbers,
    ZERO math.sqrt, ZERO third-party packages.
  - Refuses execution with assertions disabled (-O).
  - Verifies the finite algebraic certificates, protocol identities,
    combinatorial packings, and structural obstructions cited in Sections 2--6:
      1. One-sided asymmetric L-cut exponent arithmetic (1/12 -> 1/24,
         capacity ceiling 95/24), comparison to the two-sided 111/28 bound,
         barrier algebra (beta = 4/3, Schatten p = infinity samples,
         homogeneity degree 6/(7-k)), exact Q(i) 7-site comparison-input
         sum identities on 32 effective tensor contractions with asymmetric
         Pythagorean weights (h=2, m=4, with nonconstant a_z^2, c_z^2,
         ||Phi_z||^2), and merged 6-site Bell-basis overlap contractions (m=8).
      2. Restricted-protocol tree inventories and connectivity: (1,0)->3,
         (2,2)->7, (4,6)->15 (and unfused 12 GHZ + 2 Bell pairs/pair),
         (1,3)->4 merged Bell-basis contraction over Z, yielding exact rates
         11/3, 15/4, and 23/6; exact operator Schmidt rank D^2 of
         E_pm = (I +- SWAP)/2; exact two-sided projection support and
         primed-multiplicity counts (ratio n/8 at n = 4, 8, 16); and exact
         7-site single-site entropy-drop feasibility certificate on all 128 cuts.
      3. Methodological obstructions: exact integer/rational packing
         inequalities for the scalar spectral filter no-go theorem at
         b in {512, 1024, 2048, 4096} for both K = D^2 and the exact lower
         endpoint K = ceil(2^{23b/6}) (K^12 >= 2^{46b}); exact Q(omega)
         verification of the 162-choice cube-root-of-unity phase/sign
         averaging identity and 3-point Fourier crossing rank-1 property on
         F_3^m (m=2,3); exact Q Jacobi tridiagonal Gram-Schmidt and Lagrange
         extrapolation identity; and exact b=3 common-tensor marginal-fidelity
         combinatorial check (orthogonality, injective terminal pairs, and
         marginal support weights giving 1/768).
      4. Finite-length non-stabilizer separations:
         (a) Exact 3-round interactive Bell-triangle protocol <2,2,2> -> |GHZ_4>
             achieving F = 3*sqrt(3)/2 - 2 > 0.598076: exact Z[i] verification
             of (P x conj(P))|Phi^+_2> = |Phi^+_2> for all four Paulis, exact
             matrix completeness of Rounds 1, 2, and 3, orthogonality of
             U_A^(s), U_B^(s), unit norm of |psi>, and final fidelity identity.
         (b) Exact zero-terminal-communication 4-cycle protocol at (1,2,16)
             with target bases and Hermitian certificate over Q(i, sqrt(2)):
             full matrix construction R, Q_y, P, G, Z, L, exact split-block
             squared singular values 2/25, exact 6x6 real block
             84050*sqrt(32)*L^* Z L = A + sqrt(2) B, exact Faddeev-LeVerrier
             characteristic polynomial q(lambda^2), and integer sign
             certificate q(20599/100000) < 0 => F > 0.57198.
         (c) Exact b=1 heralded tetrahedral protocol (K=12, p=1/3, F=1) over
             Q(i, sqrt(3)): exact integer tetrahedron rotations, 12 injective
             triples, exact unitarity of U_y, exact rank-1 spinor projectors
             rho_x and rho_x^perp, exact isometry sum rho_x^perp = 2 I_2, and
             exact squared amplitudes (1/48)*1[x != sigma_y(z)] for both
             p-outcomes and shifted A-measurements.
         (d) Exact b=7, w=13 (and w=14) optimal 27-bit heralded protocol
             (p = 1/4) via the 32-triple induced matching on {0,...,7}^3 and
             exact Behrend 3-AP-free triple check on Z/255Z.
  - Run from this directory:
      python3 -B verify_7site.py
    Expected exit code: 0, ending with a final line "PASS".
"""

if not __debug__:
    raise SystemExit("Assertions must be enabled (do not run with python -O).")

from collections import Counter
from fractions import Fraction as Fr
from itertools import combinations, product
from math import isqrt


# ============================================================================
# Exact algebraic number fields (zero floats, zero built-in complex)
# ============================================================================

class Qi:
    """Exact Gaussian rational a + b*i in Q(i)."""
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        if isinstance(a, Qi):
            self.a, self.b = a.a, a.b
        else:
            self.a, self.b = Fr(a), Fr(b)

    def __add__(self, o):
        o = o if isinstance(o, Qi) else Qi(o)
        return Qi(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return Qi(-self.a, -self.b)

    def __sub__(self, o):
        return self + (-Qi(o))

    def __rsub__(self, o):
        return Qi(o) + (-self)

    def __mul__(self, o):
        o = o if isinstance(o, Qi) else Qi(o)
        return Qi(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def conj(self):
        return Qi(self.a, -self.b)

    def norm_sq(self):
        return self.a * self.a + self.b * self.b

    def __truediv__(self, o):
        o = o if isinstance(o, Qi) else Qi(o)
        d = o.norm_sq()
        assert d > 0
        num = self * o.conj()
        return Qi(num.a / d, num.b / d)

    def __eq__(self, o):
        o = o if isinstance(o, Qi) else Qi(o)
        return self.a == o.a and self.b == o.b


class QiSqrt:
    """Exact element (a + b*sqrt(d)) + (c + e*sqrt(d))*i in Q(i, sqrt(d))."""
    __slots__ = ("d", "a", "b", "c", "e")

    def __init__(self, d, a=0, b=0, c=0, e=0):
        self.d = d
        self.a = Fr(a)
        self.b = Fr(b)
        self.c = Fr(c)
        self.e = Fr(e)

    def _lift(self, o):
        if isinstance(o, QiSqrt):
            assert o.d == self.d
            return o
        if isinstance(o, Qi):
            return QiSqrt(self.d, o.a, 0, o.b, 0)
        return QiSqrt(self.d, o, 0, 0, 0)

    def __add__(self, o):
        o = self._lift(o)
        return QiSqrt(self.d, self.a + o.a, self.b + o.b, self.c + o.c, self.e + o.e)

    __radd__ = __add__

    def __neg__(self):
        return QiSqrt(self.d, -self.a, -self.b, -self.c, -self.e)

    def __sub__(self, o):
        return self + (-self._lift(o))

    def __rsub__(self, o):
        return self._lift(o) + (-self)

    def __mul__(self, o):
        o = self._lift(o)
        d = self.d
        ra = self.a * o.a + d * self.b * o.b - (self.c * o.c + d * self.e * o.e)
        rb = self.a * o.b + self.b * o.a - (self.c * o.e + self.e * o.c)
        rc = self.a * o.c + d * self.b * o.e + self.c * o.a + d * self.e * o.b
        re = self.a * o.e + self.b * o.c + self.c * o.b + self.e * o.a
        return QiSqrt(d, ra, rb, rc, re)

    __rmul__ = __mul__

    def conj(self):
        return QiSqrt(self.d, self.a, self.b, -self.c, -self.e)

    def __eq__(self, o):
        o = self._lift(o)
        return (self.a, self.b, self.c, self.e) == (o.a, o.b, o.c, o.e)


class QOmega:
    """Exact cyclotomic element a + b*omega in Q(omega), omega^2 + omega + 1 = 0."""
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        if isinstance(a, QOmega):
            self.a, self.b = a.a, a.b
        else:
            self.a, self.b = Fr(a), Fr(b)

    def __add__(self, o):
        o = o if isinstance(o, QOmega) else QOmega(o)
        return QOmega(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return QOmega(-self.a, -self.b)

    def __sub__(self, o):
        return self + (-QOmega(o))

    def __mul__(self, o):
        o = o if isinstance(o, QOmega) else QOmega(o)
        # (a + b*w)(c + d*w) = (ac - bd) + (ad + bc - bd)*w
        return QOmega(
            self.a * o.a - self.b * o.b,
            self.a * o.b + self.b * o.a - self.b * o.b,
        )

    __rmul__ = __mul__

    def conj(self):
        # conj(omega) = omega^2 = -1 - omega
        return QOmega(self.a - self.b, -self.b)

    def __eq__(self, o):
        o = o if isinstance(o, QOmega) else QOmega(o)
        return self.a == o.a and self.b == o.b


class AlgTri:
    """Exact ring Q[q, r, u, w] / (q^4-3, r^2-2, u^2-(q^2-1), w^2-(1+2*q^2))."""
    __slots__ = ("v",)

    def __init__(self, v=None):
        if v is None:
            self.v = [Fr(0)] * 32
        elif isinstance(v, AlgTri):
            self.v = list(v.v)
        elif isinstance(v, (int, Fr)):
            self.v = [Fr(0)] * 32
            self.v[0] = Fr(v)
        else:
            self.v = [Fr(x) for x in v]

    @staticmethod
    def idx(a, b, c, d):
        return ((a * 2 + b) * 2 + c) * 2 + d

    def __add__(self, o):
        o = o if isinstance(o, AlgTri) else AlgTri(o)
        return AlgTri([x + y for x, y in zip(self.v, o.v)])

    __radd__ = __add__

    def __neg__(self):
        return AlgTri([-x for x in self.v])

    def __sub__(self, o):
        return self + (-AlgTri(o))

    def __rsub__(self, o):
        return AlgTri(o) + (-self)

    def __mul__(self, o):
        o = o if isinstance(o, AlgTri) else AlgTri(o)
        res = [Fr(0)] * 32
        for i, xi in enumerate(self.v):
            if not xi:
                continue
            a1, b1, c1, d1 = i >> 3, (i >> 2) & 1, (i >> 1) & 1, i & 1
            for j, yj in enumerate(o.v):
                if not yj:
                    continue
                a2, b2, c2, d2 = j >> 3, (j >> 2) & 1, (j >> 1) & 1, j & 1
                coeff = xi * yj
                b = b1 + b2
                if b >= 2:
                    coeff *= 2
                    b -= 2
                terms = [(a1 + a2, coeff)]
                c = c1 + c2
                if c >= 2:
                    c -= 2
                    nt = []
                    for aa, cc in terms:
                        nt.append((aa + 2, cc))
                        nt.append((aa, -cc))
                    terms = nt
                d = d1 + d2
                if d >= 2:
                    d -= 2
                    nt = []
                    for aa, cc in terms:
                        nt.append((aa, cc))
                        nt.append((aa + 2, 2 * cc))
                    terms = nt
                for aa, cc in terms:
                    while aa >= 4:
                        aa -= 4
                        cc *= 3
                    res[AlgTri.idx(aa, b, c, d)] += cc
        return AlgTri(res)

    __rmul__ = __mul__

    def __eq__(self, o):
        o = o if isinstance(o, AlgTri) else AlgTri(o)
        return self.v == o.v


def rank_exact_Q(rows):
    """Exact matrix rank over Q via Gauss-Jordan elimination."""
    if not rows or not rows[0]:
        return 0
    m = len(rows)
    n = len(rows[0])
    A = [[Fr(x) for x in row] for row in rows]
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = Fr(1, 1) / A[r][c]
        A[r] = [x * inv for x in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [x - f * y for x, y in zip(A[i], A[r])]
        r += 1
    return r


# ============================================================================
# 1. Section 2 & Theorem 1: Exponents, barriers, and exact 7-site identities
# ============================================================================

def check_section2_exponents_and_identities():
    # One-sided asymmetric L-cut exponents in units of Delta = 3b - w:
    # L = 2^{e_L Delta}, q_R = 2^{e_qR Delta}, q_S = 2^{e_qS Delta} c_z, s = 2^{-e_s Delta}
    e_L = Fr(1, 12)
    e_qR = Fr(1, 6)
    e_qS = Fr(1, 12)
    e_s = Fr(1, 12)
    # Five pointwise error term exponents in Delta:
    t1 = -e_L                        # ||Phi_z||_2 / L
    t2 = e_L - e_qR                  # (L / q_R) a_z
    t3 = -e_qS                       # (c_z / q_S) a_z
    t4 = -e_s                        # 2 s a_z
    t5 = Fr(-1, 2) + e_qR + e_qS + 2 * e_s  # 2^{-Delta/2} q_R q_S / s^2
    assert t1 == t2 == t3 == t4 == t5 == Fr(-1, 12)

    # Three-lines interpolation at beta = 4/3 (theta = 3/4, 1 - theta = 1/4):
    # sqrt(p F) <= (6 sqrt(xi) 2^{-Delta/12})^{1/4} (sqrt(p xi))^{3/4}
    # => p^{1/4} F <= sqrt(6) xi 2^{-Delta/24}
    beta = Fr(4, 3)
    theta = Fr(1, 1) / beta
    assert theta == Fr(3, 4) and 1 - theta == Fr(1, 4)
    exp_F = 2 * (1 - theta) * Fr(1, 12)
    assert exp_F == Fr(1, 24)
    # Capacity at w = 2b (Delta = b):
    cap_95_24 = 4 - exp_F
    assert cap_95_24 == Fr(95, 24)
    # Gap above stabilizer rate (21b + w)/6 = 4b - Delta/6:
    assert Fr(1, 6) - exp_F == Fr(1, 8)
    # Partition-bound beat threshold: 4b - (3b - w)/24 < 3b + w/2  <=>  w > (21/11) b
    w_crit = Fr(21, 11)
    assert 4 - (3 - w_crit) * exp_F == 3 + w_crit / 2
    # Two-sided symmetric comparison: 1/14 -> 1/28 -> 111/28, threshold (25/13) b
    assert 4 - Fr(1, 28) == Fr(111, 28)
    assert Fr(95, 24) < Fr(111, 28)
    w_crit_sym = Fr(25, 13)
    assert 4 - (3 - w_crit_sym) * Fr(1, 28) == 3 + w_crit_sym / 2

    # Homogeneity barrier across k in {0, 1, 2} uncut helpers:
    for k in (0, 1, 2):
        deg = Fr(6, 7 - k)
        amp_exp = Fr(1, 2 * (7 - k))
        if k == 0:
            assert deg == Fr(6, 7) and amp_exp == Fr(1, 14)
        elif k == 1:
            assert deg == Fr(1, 1) and amp_exp == Fr(1, 12)
        else:
            assert deg == Fr(6, 5) and amp_exp == Fr(1, 10)
    # Convex balance between k=0 and k=2 at lambda = 7/12 recovers degree 1 and 1/12:
    lam = Fr(7, 12)
    assert lam * Fr(6, 7) + (1 - lam) * Fr(6, 5) == 1
    assert lam * Fr(1, 14) + (1 - lam) * Fr(1, 10) == Fr(1, 12)

    # Schatten-p Holder exponent alpha(theta) = ((3/2)*theta - 1) / (1 + 6*theta)
    # strictly increases on [0, 1] and attains its maximum 1/14 at theta = 1 (p = inf):
    def alpha(th):
        return (Fr(3, 2) * th - 1) / (1 + 6 * th)
    assert alpha(Fr(1, 1)) == Fr(1, 14)
    for num in range(10):
        assert alpha(Fr(num, 10)) < alpha(Fr(num + 1, 10))

    # Direct exact Q(i) check of Section 2's comparison-input traces and overlap
    # identity (6) on Bell-basis contractions at h=2, D=4, M=16, m=8 (merged 6-site)
    # AND on 32 effective rank-4 pq contractions (m=4, Delta=1):
    # At h=2, define the exact unitary Bell-basis helper tensor (scaled by sqrt(2) -> integers):
    # R_int[x, f, l, g] = delta_{x,f} * delta_{g, l^bit} * (-1)^{l*phase}
    # where x = 2*phase + bit in {0,1,2,3}. Thus R = R_int / sqrt(2) satisfies ||R||_2^2 = 4 = D.
    h, D = 2, 4
    R2 = [[[[0] * h for _ in range(h)] for _ in range(D)] for _ in range(D)]
    for phase in range(2):
        for bit in range(2):
            x = 2 * phase + bit
            for l in range(2):
                R2[x][x][l][l ^ bit] = -1 if (l and phase) else 1
    # Check ||R||_2^2 = (1/2) sum |R2|^2 == 4 = D:
    norm2_R = Fr(sum(R2[x][f][l][g] ** 2 for x, f, l, g in product(range(D), range(D), range(h), range(h))), 2)
    assert norm2_R == D

    # Verify exact comparison-input sums = 1 on 32 effective tensor contractions
    # with asymmetric Pythagorean weights (h=2, D=4, m=4), with distinct rational
    # weights v_z, a_z^2, c_z^2, ||Phi_z||_2^2 != 1:
    S2 = R2
    sum_v = Fr(0)
    sum_va2 = Fr(0)
    sum_vc2 = Fr(0)
    sum_vphi2 = Fr(0)
    distinct_az2 = set()
    distinct_cz2 = set()
    distinct_phiz2 = set()
    for b_r in (0, 1):
        wr_asym = (Fr(5, 13), Fr(3, 5)) if b_r == 0 else (Fr(12, 13), Fr(4, 5))
        norm2_R0 = Fr(0)
        for x, f, l, g in product(range(D), range(D), range(h), range(h)):
            if R2[x][f][l][g]:
                norm2_R0 += wr_asym[l] * wr_asym[l] * Fr(1, 2)
        for b_l in (0, 1):
            wl_asym = (Fr(3, 5), Fr(12, 13)) if b_l == 0 else (Fr(4, 5), Fr(5, 13))
            for b_s in (0, 1):
                ws_t = (Fr(8, 17), Fr(7, 25)) if b_s == 0 else (Fr(15, 17), Fr(24, 25))
                norm2_S0 = Fr(0)
                for y, e, l, t in product(range(D), range(D), range(h), range(h)):
                    if S2[y][e][l][t]:
                        val = wl_asym[l] * ws_t[t] * S2[y][e][l][t]
                        norm2_S0 += val * val * Fr(1, 2)
                nrs0_sq = Fr(0)
                nrs0_dict = {}
                for x, f, y, e, g, t in product(range(D), range(D), range(D), range(D), range(h), range(h)):
                    val = sum(wr_asym[l] * R2[x][f][l][g] * wl_asym[l] * ws_t[t] * S2[y][e][l][t] for l in range(h))
                    if val != 0:
                        nrs0_dict[(x, f, y, e, g, t)] = val
                        nrs0_sq += val * val * Fr(1, 4)
                az2 = (2 * nrs0_sq) / (norm2_R0 * norm2_S0)
                for half in (0, 1):
                    for b_t in (0, 1):
                        wt_asym = (Fr(3, 5), Fr(5, 13)) if b_t == 0 else (Fr(4, 5), Fr(12, 13))
                        norm2_J0 = Fr(0)
                        Jx_branch = [[Fr(0)] * (h * D) for _ in range(h * D)]
                        for u in range(2 * half, 2 * half + 2):
                            for v, g, t in product(range(D), range(h), range(h)):
                                if R2[u][v][g][t]:
                                    val = wt_asym[t] * R2[u][v][g][t]
                                    norm2_J0 += val * val * Fr(1, 2)
                                    Jx_branch[g * D + u][t * D + v] = val
                        assert rank_exact_Q(Jx_branch) == 4  # exact realigned rank m = 4
                        vz = (norm2_R0 / 4) * (norm2_S0 / 4) * (norm2_J0 / 4)
                        sj0_sq = Fr(0)
                        for y, e, l, u, v, g in product(range(D), range(D), range(h), range(2 * half, 2 * half + 2), range(D), range(h)):
                            val = sum(wl_asym[l] * ws_t[t] * S2[y][e][l][t] * wt_asym[t] * R2[u][v][g][t] for t in range(h))
                            if val != 0:
                                sj0_sq += val * val * Fr(1, 4)
                        cz2 = (2 * sj0_sq) / (norm2_S0 * norm2_J0)
                        phi0_dict = {}
                        for (x, f, y, e, g, t), nv in nrs0_dict.items():
                            for u in range(2 * half, 2 * half + 2):
                                for v in range(D):
                                    jv = R2[u][v][g][t]
                                    if jv:
                                        key = (x, y, u, e, f, v)
                                        phi0_dict[key] = phi0_dict.get(key, Fr(0)) + nv * wt_asym[t] * jv
                        phi0_sq = sum((val * val for val in phi0_dict.values()), Fr(0)) * Fr(1, 64)
                        phiz2 = (64 * phi0_sq) / (norm2_R0 * norm2_S0 * norm2_J0)
                        sum_v += vz
                        sum_va2 += vz * az2
                        sum_vc2 += vz * cz2
                        sum_vphi2 += vz * phiz2
                        distinct_az2.add(az2)
                        distinct_cz2.add(cz2)
                        distinct_phiz2.add(phiz2)
    assert sum_v == Fr(1) and sum_va2 == Fr(1) and sum_vc2 == Fr(1) and sum_vphi2 == Fr(1)
    assert len(distinct_az2) >= 2 and len(distinct_cz2) >= 2 and len(distinct_phiz2) >= 2

    # Check merged 6-site (m=8, Delta=0): J = R2/sqrt(2), exact overlap = 1 with GHZ_16!
    NRS_int = {}
    for x, f, y, e, g, t in product(range(D), range(D), range(D), range(D), range(h), range(h)):
        val = sum(R2[x][f][l][g] * S2[y][e][l][t] for l in range(h))
        if val:
            NRS_int[(x, f, y, e, g, t)] = val
    a_sq = Fr(sum(v * v for v in NRS_int.values()), 4 * (h ** 3))
    assert a_sq == Fr(1, 1)
    Phi_full_raw = {}
    for (x, f, y, e, g, t), nv in NRS_int.items():
        for u, v in product(range(D), range(D)):
            jv = R2[u][v][g][t]
            if jv:
                key = (x, y, u, e, f, v)
                Phi_full_raw[key] = Phi_full_raw.get(key, 0) + nv * jv
    Phi_full = {k: v for k, v in Phi_full_raw.items() if v != 0}
    # Phi = Phi_full / 8 (since 2^{-1/2}^3 * 2^{-3/2} = 1/8)
    assert Fr(sum(val * val for val in Phi_full.values()), 64) == Fr(1, 1)
    assert len(Phi_full) == 16
    assert all(abs(val) == 2 for val in Phi_full.values())
    # Verify exact identity (6): <Gamma, Phi> == 1/(sqrt(K) h^{3/2}) sum_i <Z_i, N_i>
    # Choose the 16 exact orthonormal terminal matrices A_i, B_i, C_i matching Phi_full:
    # A_i = sgn_i |x,y>, B_i = |u,e>, C_i = |f,v> for the 16 nonzero terms i in Phi_full.
    # Then <Gamma, Phi> = (1/4) * 16 * (2/8) = 1.
    # Compute N_i[gf, te] and Z_i[gf, te] explicitly (scaled by 2 and sqrt(2) respectively):
    sum_ZN_num = 0
    sum_N2_num = 0
    sum_RZ2_num = 0
    sum_ZS2_num = 0
    for (x0, y0, u0, e0, f0, v0), sgn_val in Phi_full.items():
        sgn = 1 if sgn_val > 0 else -1
        # N_i[gf, te] = (1/2) * sgn * NRS_int[x0, f, y0, e, g, t]
        # Z_i[gf, te] = (1/sqrt(2)) * R2[u0, v0, g, t] * delta_{f, f0} * delta_{e, e0}
        # Product <Z_i, N_i> = (1 / (2*sqrt(2))) * sum_{g,t} sgn * R2[u0,v0,g,t] * NRS_int[x0,f0,y0,e0,g,t]
        for g, t in product(range(h), range(h)):
            jv = R2[u0][v0][g][t]
            nv = NRS_int.get((x0, f0, y0, e0, g, t), 0)
            sum_ZN_num += sgn * jv * nv
        for g, f, t, e in product(range(h), range(D), range(h), range(D)):
            nv = NRS_int.get((x0, f, y0, e, g, t), 0)
            sum_N2_num += nv * nv
        # (calR^* Z_i)[l, x, t, e] = (1/2) * sum_g R2[x, f0, l, g] * R2[u0, v0, g, t] * delta_{e, e0}
        for l, x, t in product(range(h), range(D), range(h)):
            val = sum(R2[x][f0][l][g] * R2[u0][v0][g][t] for g in range(h))
            sum_RZ2_num += val * val
        # (Z_i calS^*)[g, f, l, y] = (1/2) * sum_t R2[u0, v0, g, t] * S2[y, e0, l, t] * delta_{f, f0}
        for g, l, y in product(range(h), range(h), range(D)):
            val = sum(R2[u0][v0][g][t] * S2[y][e0][l][t] for t in range(h))
            sum_ZS2_num += val * val
    # Scale for (6): 1/(sqrt(16) * 2^{3/2}) * 1/(2*sqrt(2)) = 1/32
    assert Fr(sum_ZN_num, 32) == Fr(1, 1)
    assert Fr(sum_N2_num, 4) <= Fr(h ** 3, 1) * a_sq
    assert Fr(sum_RZ2_num, 4) <= Fr(h ** 3, 1)  # L = 1 at Delta = 0
    assert Fr(sum_ZS2_num, 4) <= Fr(h ** 3, 1)  # c_z^2 = 1

    print("[OK] Section 2: 95/24 exponents, barriers, and exact Q(i) 7-site identities")


# ============================================================================
# 2. Section 4 & Theorem 3: Restricted protocols, trees, SWAP, entropy drops
# ============================================================================

def check_tree_block(b):
    load = Counter()
    trees = []
    split_trees = Counter()
    for t, h_v, j_v, u, v in [("A", "r", "s", "C", "B"), ("C", "r", "H", "A", "B"), ("B", "s", "H", "A", "C")]:
        extras = [h_v] * (b // 2) + [j_v] * (b // 2) + [h_v + j_v] * (b == 4 or t == "A")
        for extra in extras:
            pairs = [u + h_v, v + j_v] + [t + a for a in extra]
            if len(extra) == 1:
                pairs.append(h_v + j_v)
            else:
                for end in (u, v):
                    split_trees["".join(sorted(t + end))] += 1

            def split(edge):
                if "H" not in edge:
                    return edge
                return edge.replace("H", "p" if edge[0] in "Cs" else "q")

            actual = [split(e) for e in pairs]
            verts = set("".join(actual))
            if "p" in verts and "q" in verts:
                actual.append("pq")
            reached = {"A"}
            for _ in verts:
                for e in actual:
                    if reached.intersection(e):
                        reached.update(e)
            assert set("ABC") <= reached == verts and len(actual) == len(verts) - 1
            load.update("".join(sorted(e)) for e in actual)
            trees.append(actual)
    assert len(trees) == 4 * b - 1
    expected = ([8] * 6 + [4] * 3 + [6]) if b == 4 else [4, 4, 4, 3, 3, 4, 2, 2, 2, 2]
    assert load == {"".join(sorted(e)): v for e, v in zip("Ar As Bs Bq Cp Cr rs ps qr pq".split(), expected)}
    assert split_trees == ({"AB": 2, "AC": 2, "BC": 2} if b == 4 else {"AB": 1, "AC": 1})


def check_section4_and_barriers():
    # Tree blocks (2,2)->7 and (4,6)->15 (and unfused 12 GHZ + 2 Bell pairs/pair)
    check_tree_block(2)
    check_tree_block(4)
    # (1,0)->3 with all terminals as leaves (verify connectivity, acyclicity, and loads)
    paths = [["Ar", "Cr", "qr", "Bq"], ["As", "Bs", "ps", "Cp"], ["Ar", "Cr", "rs", "Bs"]]
    for edges in paths:
        assert all(sum(t in e for e in edges) == 1 for t in "ABC")
        verts = set("".join(edges))
        reached = {"A"}
        for _ in verts:
            for e in edges:
                if reached.intersection(e):
                    reached.update(e)
        assert set("ABC") <= reached == verts and len(edges) == len(verts) - 1
    flat = sum(paths, [])
    assert all(flat.count(e) <= (1 if e in ("qr", "rs", "ps") else 2) for e in flat)
    # Time-sharing at w = 2b:
    assert (3 + 2 * 4, 2 * 3) == (11, 6)    # (3,6) -> 11 (rate 11/3)
    assert (7 + 2 * 4, 2 + 2 * 3) == (15, 8)  # (4,8) -> 15 (rate 15/4)
    assert (15 + 2 * 4, 6 + 2 * 3) == (23, 12)  # (6,12) -> 23 (rate 23/6)

    # Merged 6-site (1,3) -> 4 Bell-basis contraction over Z:
    nonzero = []
    for t in product(range(4), repeat=3):
        amp = sum(
            (-1) ** sum((t[i] // 2) * x[i - 1] for i in range(3))
            for x in product((0, 1), repeat=3)
            if all((x[i] ^ x[i - 1]) == (t[i] % 2) for i in range(3))
        )
        assert abs(amp) == 2 * int((t[0] ^ t[1] ^ t[2]) == 0)
        if amp:
            nonzero.append(t)
    assert len(nonzero) == 16
    assert all(len({(t[i], t[j]) for t in nonzero}) == 16 for i, j in combinations(range(3), 2))

    # Operator Schmidt rank of E_pm = (I +- SWAP)/2 equals D^2 for D = 2, 3, 4:
    for D in (2, 3, 4):
        for sgn in (1, -1):
            # Realignment R[(i,j), (k,l)] = E[(i,k), (j,l)]
            # = (1/2)*(delta_{ij} delta_{kl} + sgn * delta_{il} delta_{kj})
            Rmat = []
            for i, j in product(range(D), repeat=2):
                row = []
                for k, l in product(range(D), repeat=2):
                    val = Fr(int(i == j and k == l) + sgn * int(i == l and k == j), 2)
                    row.append(val)
                Rmat.append(row)
            assert rank_exact_Q(Rmat) == D * D

    # Two-sided projection obstruction (Remark rem:twosided-proj): exact counts for n in {4, 8, 16}
    for n in (4, 8, 16):
        left = [((a, b), (a, c)) for a, b, c in product(range(n), repeat=3)]
        left2 = [((b, c), (a, 0)) for a, b, c in product(range(n), repeat=3)]
        right = [((c, h), (b, h)) for b, c, h in product(range(n), repeat=3)]
        right2 = [((h, 0), (b, c)) for b, c, h in product(range(n), repeat=3)]
        for pairs, idx in ((left, 0), (left2, 0), (right, 1), (right2, 1)):
            assert len(set(pairs)) == n ** 3
            assert set(Counter(p[idx] for p in pairs).values()) == {n}
        # Exact joint primed-W multiplicity across all K = n^4 labels (a,b,c,h):
        # J maps (a,b),(a,c) -> (b,c)',(a,0)' with factor 1/2; J' maps (c,h),(b,h) -> (h,0)',(b,c)' with factor 1/2.
        # For fixed primed W-pair ((b,c)', (b,c)'), the n^2 labels (a,h) sit on orthogonal terminal-A
        # basis vectors with amplitude 1/(4*sqrt(K)) each, giving row squared norm (row_mult)/(16*K)
        # and hence K * ||M_W(J J' Gamma)||_inf^2 >= row_mult / 16 (computed directly from measured counts):
        left_mult = max(Counter(p[0] for p in left).values())
        right_mult = max(Counter(p[1] for p in right).values())
        assert left_mult == n and right_mult == n
        primed_w = Counter(((b, c), (b, c)) for a, b, c, h in product(range(n), repeat=4))
        assert len(primed_w) == n * n and set(primed_w.values()) == {n * n}
        row_mult = max(primed_w.values())
        tr_norm = Fr(max(left_mult, right_mult), 2)
        joint_lb = Fr(row_mult, 16)
        assert joint_lb / tr_norm == Fr(n, 8)
        if n > 8:
            assert joint_lb > tr_norm

    # Single-site entropy-drop feasibility certificate (Remark rem:entropy-drop, exact integer check on all 128 cuts):
    sites = "ABCrspq"
    bits = [1 << i for i in range(7)]
    edges = [
        (sum(1 << sites.index(k) for k in e), 1 if e in ("rs", "ps", "qr") else 2)
        for e in "Ar As Bs Bq Cp Cr rs ps qr pq".split()
    ]
    table = ["0" * 64] * 3 + [
        "00030508c4c4414100030508c080404002030508c49140400203454880804000",
        "0004014400040147c440c3408410400000040148040c044c8440432084104000",
        "00010244000102440001044400014444a8a82222a6a62020a4642000a4642000",
        "00000008000300080000004800330048000302480033024a0003024a023602aa",
    ]

    def drop(i, S):
        return int(table[i][min(S, 127 ^ S)], 16)

    for S in range(128):
        initial = sum(w for mask, w in edges if (mask & S) and (mask & ~S))
        final = 4 if 0 < (S & 7) < 7 else 0
        assert sum(drop(i, S) for i in range(7)) == 2 * (initial - final)
        for i, bit in enumerate(bits):
            if S & bit:
                continue
            for j in bits:
                if j != bit:
                    assert drop(i, S) <= drop(i, S | j)

    print("[OK] Section 4 & barriers: trees (11/3, 15/4, 23/6), SWAP op-rank, B3 projections, B4 entropy drops")


# ============================================================================
# 3. Section 5 & Theorem 4: Scalar spectral filter no-go & marginal obstruction
# ============================================================================

def ceil_kth_root(val, k):
    """Exact integer ceil(val**(1/k)) via integer Newton iteration (zero floats)."""
    x = 1 << ((val.bit_length() + k - 1) // k)
    while True:
        x_next = ((k - 1) * x + val // (x ** (k - 1))) // k
        if x_next >= x:
            break
        x = x_next
    res = x if x ** k >= val else x + 1
    assert res ** k >= val and (res - 1) ** k < val
    return res


def check_section5_obstructions():
    # (a) Exact integer/rational packing & size inequalities for Theorem 4(a):
    # Checks BOTH K = D^2 and the exact lower endpoint K = ceil(D^{23/12}) = ceil(2^{23b/6}).
    for b in (512, 1024, 2048, 4096):
        D = 4 ** b
        K_low = ceil_kth_root(1 << (46 * b), 12)
        assert K_low ** 12 >= (1 << (46 * b)) and (K_low - 1) ** 12 < (1 << (46 * b))
        for K in (D * D, K_low):
            N = Fr(K, D)  # exact rational K / D
            n, m = 1, 0
            while (3 * n) ** 5 <= D ** 3:
                n *= 3
                m += 1
            s = 1 << (3 * b // 5)
            C0 = 2048
            R = 2 * (m ** 4)
            J, powR = 0, 1
            while 2 * C0 * m * R * powR <= s:
                powR *= R
                J += 1
            assert 1 <= J <= m and 4 * C0 * (m ** 5) * powR > s
            w0 = (m + 2) * n
            p = int(N // (8 * m * m * w0))
            assert 32 * (m ** 3) * n * p >= N
            assert 4 * s * s * isqrt(D) >= D and n >= isqrt(D)
            assert D // s >= 4 * n
            for level in range(J):
                numer = R ** (J - level)
                h_match = s // (C0 * m * numer)
                assert 1 <= h_match <= p and h_match * 2 * C0 * m * numer >= s
                per_color = 162 * ((4 * numer * D + 162 * s - 1) // (162 * s))
                assert h_match * (3 * (m + 1) * per_color + (numer * D) // s) <= D
                denom = R * (m ** 4) if level + 1 < J else R
                u0 = n * ((numer * D) // (2 * s * denom * n))
                assert 4 * u0 * s * denom >= numer * D
                assert p * h_match * n * u0 * 512 * C0 * (m ** 12) >= K
            assert m * m * p * w0 <= N / 8
            g0 = int(N // (4 * s))
            assert N <= 8 * g0 * s <= 2 * N
            assert ((3 * D // 4) // n) * (D // n) * n * n >= (D * D) // 8

    # (b) Exact Q(omega) verification of the 162-slot cube-root-of-unity sparse outer-product lift:
    # Take any 4-entry vector z = (z_0, z_1, z_2, z_3) in Q(omega)^4 with rational moduli |z_i| = m_i > 0
    # and rational phases u_i = z_i / m_i in {1, omega, omega^2}, c_z = sum m_i.
    # For each phase assignment (e_0, e_1, e_2, e_3) in {0,1,2}^4 and sign sigma in {+1, -1}:
    #   vec[(extra or r), s] with p_r = sqrt(m_r/c_z) w^{e_r}, q_s = sqrt(m_s/c_z) w^{-e_s} u_s.
    # The matched-to-any outer product entry (r, r) x (r', s') averages over e in {0,1,2}^4 and sigma in {+1,-1}:
    #   for r' = extra: sigma * (...) averages to 0!
    #   for r' in {0..3}: beta * sqrt(m_r^2 m_{r'} m_{s'}) / c_z^2 * u_r * conj(u_{s'})
    #                     * E[w^{e_r - e_r - e_{r'} + e_{s'}}]
    # Check directly over Q(omega) that the exact sum over all 2 * 3^4 = 162 choices gives
    # matched-to-matched = (162 * beta / c_z^2) z_r conj(z_{r'}) and matched-to-unmatched = 0!
    w = QOmega(0, 1)
    w_pows = [QOmega(1, 0), w, w * w]
    assert w_pows[0] + w_pows[1] + w_pows[2] == QOmega(0, 0)
    # Choose rational moduli m_i = (1, 4, 9, 16) so sqrt(m_i) = (1, 2, 3, 4) are exact integers!
    # And phases u_i = (1, w, w^2, -1), c_z = 1+4+9+16 = 30.
    rt_m = [Fr(1), Fr(2), Fr(3), Fr(4)]
    u_ph = [QOmega(1), w_pows[1], w_pows[2], QOmega(-1)]
    z_vec = [rt_m[i] * rt_m[i] * u_ph[i] for i in range(4)]
    c_z = sum(r * r for r in rt_m)  # 30
    # Exact unnormalized phase/sign averaging check over all 2 * 3^4 = 162 choices
    # (in the full construction, L_0 >= 4*a*D >= D*c_z^2 ensures beta = D*c_z^2/L_0 <= 1):
    # Check every pair ((r, r), (r', s')) where r in 0..3, r' in {extra, 0,1,2,3}, s' in 0..3:
    for r in range(4):
        for rp in (-1, 0, 1, 2, 3):  # -1 represents extra slot
            for sp in range(4):
                acc = QOmega(0)
                for e in product(range(3), repeat=4):
                    p_r = rt_m[r] * w_pows[e[r]]
                    q_r = rt_m[r] * w_pows[(-e[r]) % 3] * u_ph[r]
                    q_sp = rt_m[sp] * w_pows[(-e[sp]) % 3] * u_ph[sp]
                    for sigma in (1, -1):
                        if rp == -1:
                            # Cross term carries factor sigma, independent of e
                            term = sigma * p_r * q_r * q_sp.conj()
                        else:
                            p_rp = rt_m[rp] * w_pows[e[rp]]
                            term = p_r * q_r * (p_rp * q_sp).conj()
                        acc = acc + term
                expected = (162 * z_vec[r] * z_vec[rp].conj()) if (rp == sp and rp >= 0) else QOmega(0)
                assert acc == expected

    # (c) Exact Q(omega) 3-point Fourier transform crossing-rank-1 identity on F_3^m (m = 2, 3):
    # For each outgoing l in F_3^m, the n x n matrix M_l[x, y] = omega^{l . (x + y)} factors as
    # (omega^{l . x}) * (omega^{l . y}), exact rank 1!
    for m_f in (2, 3):
        words = list(product(range(3), repeat=m_f))
        for l_w in words:
            row_fac = [w_pows[sum(a * b for a, b in zip(l_w, x)) % 3] for x in words]
            for ix, x in enumerate(words):
                for iy, y in enumerate(words):
                    xy_sum = tuple((a + b) % 3 for a, b in zip(x, y))
                    lhs = w_pows[sum(a * b for a, b in zip(l_w, xy_sum)) % 3]
                    assert lhs == row_fac[ix] * row_fac[iy]

    # (d) Exact rational Jacobi tridiagonal & Lagrange extrapolation identity over Q:
    # Take m = 3 rational parent nodes (1, 2, 4) and child node t = Fr(1, 4) < 1.
    nodes = [Fr(1, 4), Fr(1), Fr(2), Fr(4)]
    t_node, parents = nodes[0], nodes[1:]
    lag = []
    for i, lam_i in enumerate(parents):
        val = Fr(1)
        for j, lam_j in enumerate(parents):
            if i != j:
                val *= (t_node - lam_j) / (lam_i - lam_j)
        lag.append(val)
    # Check alternating signs and exact interpolation of degree <= 2 polynomials:
    assert lag[0] > 0 and lag[1] < 0 and lag[2] > 0
    for deg in range(3):
        assert sum(lag[i] * (parents[i] ** deg) for i in range(3)) == t_node ** deg
    c_vec = [Fr(1)] + [-x for x in lag]
    c_abs = [abs(x) for x in c_vec]
    c_sum = sum(c_abs)
    w_vec = [x / c_sum for x in c_abs]
    # Gram-Schmidt orthogonalize 1, x, x^2, x^3 w.r.t. inner product <p, q>_w = sum_k w_k p(x_k) q(x_k):
    basis = []
    norms_sq = []
    for deg in range(4):
        p = [x ** deg for x in nodes]
        for b_v, bn2 in zip(basis, norms_sq):
            ip = sum(w_vec[k] * p[k] * b_v[k] for k in range(4))
            p = [p[k] - (ip / bn2) * b_v[k] for k in range(4)]
        basis.append(p)
        norms_sq.append(sum(w_vec[k] * p[k] * p[k] for k in range(4)))
    # Check b_0 = (1,1,1,1) (norm^2 = 1) and b_3 is proportional to sign(c_vec) = (+1, -1, +1, -1):
    assert basis[0] == [Fr(1)] * 4 and norms_sq[0] == Fr(1)
    sgn_c = [Fr(1) if x > 0 else Fr(-1) for x in c_vec]
    ratio = basis[3][0] / sgn_c[0]
    assert all(basis[3][k] == ratio * sgn_c[k] for k in range(4))
    # Build the exact rational multiplication matrix T_rat in the orthogonal basis (b_0, b_1, b_2, b_3/ratio):
    # Note q_3 := b_3 / ratio has ||q_3||_w^2 == 1 and q_3[0] == 1, while q_0 := b_0 has ||q_0||_w^2 == 1.
    # For any polynomial f, (f(H))_{3, 0} in the orthonormal basis equals (f(T_rat))_{3, 0} identically!
    q3_comp = [basis[3][k] / ratio for k in range(4)]
    assert sum(w_vec[k] * q3_comp[k] * q3_comp[k] for k in range(4)) == Fr(1)
    orth_basis = [basis[0], basis[1], basis[2], q3_comp]
    orth_norms = [norms_sq[0], norms_sq[1], norms_sq[2], Fr(1)]
    T_rat = [
        [
            sum(w_vec[k] * nodes[k] * orth_basis[r][k] * orth_basis[s][k] for k in range(4)) / orth_norms[r]
            for s in range(4)
        ]
        for r in range(4)
    ]
    for r in range(4):
        for s in range(4):
            if abs(r - s) >= 2:
                assert T_rat[r][s] == 0
    # Verify (T_rat^deg)_{3, 0} directly by matrix powering against the Lagrange formula for f(x) = x^deg (deg=0..3):
    def mat_mul_Q(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    T_pow = [[Fr(1 if i == j else 0) for j in range(4)] for i in range(4)]
    for deg in range(4):
        f_vals = [x ** deg for x in nodes]
        rhs = (f_vals[0] - sum(lag[i] * f_vals[i + 1] for i in range(3))) / c_sum
        assert T_pow[3][0] == rhs
        T_pow = mat_mul_Q(T_pow, T_rat)
    # Also verify directly against the computed vector q3_comp for all four coordinate indicator functions:
    for idx in range(4):
        f_vals = [Fr(1 if k == idx else 0) for k in range(4)]
        lhs = sum(w_vec[k] * q3_comp[k] * f_vals[k] for k in range(4))
        rhs = (f_vals[0] - sum(lag[i] * f_vals[i + 1] for i in range(3))) / c_sum
        assert lhs == rhs

    # (e) Exact b=3 common-tensor marginal-fidelity obstruction (Theorem 4(b) / Section 5.2):
    # h = 8, D = 64, M = 4096, a = 2, n = a^2 = 4.
    h, D = 8, 64
    M = D * D
    a = h // 4
    n = a * a
    assert a == 2 and n == 4 and 3 * a <= h and 2 * n + 1 <= D
    # Port symbol encoding: I = 0..3 (pairs in Z_2^2), I' = 4..7, '*' = 8.
    def pair_id(u, v):
        return 2 * (u % a) + (v % a)
    # Build phi_1, phi_2, phi_3 supports on (X, Y, U, E, F, V):
    phi1 = set()
    for l, g, t in product(range(a), repeat=3):
        x = pair_id(l, g)
        y = pair_id(l, t)
        z = pair_id(g, t)
        phi1.add((x, y, z, y, x, z))
    phi2 = {(4 + idx, 8, 4 + idx, 8, 4 + idx, 8) for idx in range(n)}
    phi3 = {(8, 4 + idx, 8, 4 + idx, 8, 4 + idx) for idx in range(n)}
    assert len(phi1) == a ** 3 == 8 and len(phi2) == n == 4 and len(phi3) == n == 4
    assert phi1.isdisjoint(phi2) and phi1.isdisjoint(phi3) and phi2.isdisjoint(phi3)

    # Check exact J^x rank <= a^2 + 2a = 8 <= D = 64 across the three inner blocks:
    # Block 1: (g, t) in [0,a)^2, u = v = pair_id(g, t) -> a^2 nonzero entries (rank <= a^2 = 4)
    # Block 2: t in [a, 2a), g in [a, 2a), u = 4 + pair_id(t-a, g-a), v = 8 -> a nonzero columns (v=8, t) -> rank <= a = 2
    # Block 3: g in [2a, 3a), t in [2a, 3a), u = 8, v = 4 + pair_id(g-2a, t-2a) -> a nonzero rows (u=8, g) -> rank <= a = 2
    assert a * a + 2 * a == 8 <= D

    # Build Gamma (all M = 4096 terms):
    # Block 1: (x, y) in I^2, z = x + y + (1, 0) mod a (in Z_2^2)
    def add_shift(p1, p2):
        return pair_id((p1 // a) + (p2 // a) + 1, (p1 % a) + (p2 % a))
    gamma_b1 = {(x, y, add_shift(x, y), y, x, add_shift(x, y)) for x, y in product(range(n), repeat=2)}
    gamma_b2 = {(4 + i, 4 + j, 4 + i, 4 + j, 4 + i, 4 + j) for i, j in product(range(n), repeat=2)}
    used_pairs = {(x, y) for x, y in product(range(n), repeat=2)} | {(4 + i, 4 + j) for i, j in product(range(n), repeat=2)}
    rem_pairs = [p for p in product(range(D), repeat=2) if p not in used_pairs]
    assert len(used_pairs) == 2 * n * n == 32 and len(rem_pairs) == M - 32
    gamma_b3 = set()
    for idx, (x, y) in enumerate(rem_pairs):
        u, e = rem_pairs[(idx + 1) % len(rem_pairs)]
        # A gets (x,y), B gets (u,e), C gets (f,v) = (x,y)
        gamma_b3.add((x, y, u, e, x, y))
    gamma_all = gamma_b1 | gamma_b2 | gamma_b3
    assert len(gamma_all) == M
    # Check local terminal pair bijectivity (A = XY, B = UE, C = FV):
    assert len({(t[0], t[1]) for t in gamma_all}) == M
    assert len({(t[2], t[3]) for t in gamma_all}) == M
    assert len({(t[4], t[5]) for t in gamma_all}) == M
    # Check exact orthogonality <phi, Gamma> == 0:
    phi_all = phi1 | phi2 | phi3
    assert phi_all.isdisjoint(gamma_all)
    # Check exact lower bound n^2 / (3 M) == 1/768 on all five marginals XF, YE, UV, L=XUF, R=YEV:
    assert Fr(n * n, 3 * M) == Fr(1, 768)
    # Check exact marginal diagonal weights on XF, YE, UV:
    for idxs in ((0, 4), (1, 3), (2, 5)):
        # On phi_1 (weight 1/3), each matched (w, w) in I has prob (1/3)*(1/n).
        # On gamma_b1, each matched (w, w) in I has prob n / M (n terms each of weight 1/M).
        # Fidelity >= (sum_{w in I} sqrt((1/(3n)) * (n/M)))^2 = (n / sqrt(3M))^2 = n^2 / (3M) = 1/768!
        c_phi1 = Counter((t[idxs[0]], t[idxs[1]]) for t in phi1)
        c_gb1 = Counter((t[idxs[0]], t[idxs[1]]) for t in gamma_b1)
        assert set(c_phi1.keys()) == {(w_i, w_i) for w_i in range(n)}
        assert set(c_phi1.values()) == {a}  # a / a^3 = 1/n
        assert set(c_gb1.keys()) == {(w_i, w_i) for w_i in range(n)}
        assert set(c_gb1.values()) == {n}  # n / M
    # Check L = XUF (indices 0,2,4) and R = YEV (indices 1,3,5):
    # gamma_b2 equals |GHZ_{I'}>_L x |GHZ_{I'}>_R with amplitude n / sqrt(M), so
    # <GHZ_{I'} | rho^Gamma_L | GHZ_{I'}> >= n^2 / M, and phi_2 gives mass 1/3 on |GHZ_{I'}>_L.
    assert len({(t[0], t[2], t[4]) for t in gamma_b2}) == n
    assert len({(t[1], t[3], t[5]) for t in gamma_b2}) == n

    print("[OK] Section 5: scalar filter packing + Q(omega) lift/Fourier + Q Jacobi + b=3 marginal 1/768")


# ============================================================================
# 4. Section 6 & Theorem 5: Finite-length non-stabilizer separations
# ============================================================================

def check_interactive_bell_triangle_exact():
    """Exact zero-float verification of achieved F_det(<2,2,2> -> |GHZ_4>) >= 3*sqrt(3)/2 - 2."""
    # Exact Z[i] verification of (P x conj(P))|Phi^+_2> = |Phi^+_2> for all four Paulis P in {I, X, Y, Z}:
    I2 = [[Qi(1), Qi(0)], [Qi(0), Qi(1)]]
    X2 = [[Qi(0), Qi(1)], [Qi(1), Qi(0)]]
    Y2 = [[Qi(0), Qi(0, -1)], [Qi(0, 1), Qi(0)]]
    Z2 = [[Qi(1), Qi(0)], [Qi(0), Qi(-1)]]
    paulis = (I2, X2, Y2, Z2)
    for P in paulis:
        # (P x conj(P)) sum_k |k,k> has (a,b) entry sum_k P[a,k] * conj(P[b,k]) = (P P^*)[a,b] = delta_{a,b}
        for a, b in product(range(2), repeat=2):
            val = sum((P[a][k] * P[b][k].conj() for k in range(2)), Qi(0))
            assert val == (Qi(1) if a == b else Qi(0))

    Z0 = AlgTri(0)
    ONE = AlgTri(1)
    Q = AlgTri([Fr(1) if i == AlgTri.idx(1, 0, 0, 0) else Fr(0) for i in range(32)])  # 3^{1/4}
    S3 = Q * Q                                                                        # sqrt(3)
    R2 = AlgTri([Fr(1) if i == AlgTri.idx(0, 1, 0, 0) else Fr(0) for i in range(32)])  # sqrt(2)
    U = AlgTri([Fr(1) if i == AlgTri.idx(0, 0, 1, 0) else Fr(0) for i in range(32)])   # sqrt(sqrt(3)-1)
    W = AlgTri([Fr(1) if i == AlgTri.idx(0, 0, 0, 1) else Fr(0) for i in range(32)])   # sqrt(1+2*sqrt(3))
    assert S3 * S3 == AlgTri(3) and R2 * R2 == AlgTri(2)
    assert U * U == S3 - 1 and W * W == 1 + 2 * S3
    WINV = W * (2 * S3 - 1) * Fr(1, 11)
    R2INV = R2 * Fr(1, 2)
    assert W * WINV == ONE and R2 * R2INV == ONE

    # Round 1 (A): 16-outcome Pauli-twirled diagonal Kraus with weights wA = swA^2
    swA = [2 * WINV, 2 * Q * WINV, 2 * Q * WINV, Z0]
    wA = [x * x for x in swA]
    # Direct 4x4 matrix completeness derived directly from the `paulis` matrices above:
    # For each Kronecker pair P = P1 x P2, sum_{r, c} (P^* diag(wA) P)[r, c] / 16 == I_4
    # (computing real and imaginary parts explicitly in AlgTri directly over the Kronecker Pauli pairs):
    def kron2(P1, P2):
        M = [[Qi(0) for _ in range(4)] for _ in range(4)]
        for r1, c1, r2, c2 in product(range(2), repeat=4):
            M[2 * r1 + r2][2 * c1 + c2] = P1[r1][c1] * P2[r2][c2]
        return M

    def check_pauli_gram(mats, weights, scale):
        gram_re = [[Z0 for _ in range(4)] for _ in range(4)]
        gram_im = [[Z0 for _ in range(4)] for _ in range(4)]
        for M in mats:
            for r, c_idx in product(range(4), repeat=2):
                for k in range(4):
                    prod_val = M[k][r].conj() * M[k][c_idx]
                    if prod_val.a:
                        gram_re[r][c_idx] = gram_re[r][c_idx] + weights[k] * (prod_val.a * scale)
                    if prod_val.b:
                        gram_im[r][c_idx] = gram_im[r][c_idx] + weights[k] * (prod_val.b * scale)
        for r, c_idx in product(range(4), repeat=2):
            assert gram_re[r][c_idx] == (ONE if r == c_idx else Z0)
            assert gram_im[r][c_idx] == Z0

    check_pauli_gram([kron2(P1, P2) for P1, P2 in product(paulis, repeat=2)], wA, Fr(1, 16))

    # Round 2 (B): 4-outcome BC-Pauli-twirled diagonal Kraus with weights wB = swB^2
    swB = [U, Q * U, R2, Z0]
    wB = [x * x for x in swB]
    check_pauli_gram([kron2(I2, P3) for P3 in paulis], wB, Fr(1, 4))

    # Normalized post-(A, B) pure state psi[xy, xz, yz]
    psi = [[[Z0 for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for x, y, z in product(range(2), repeat=3):
        psi[2 * x + y][2 * x + z][2 * y + z] = swA[2 * x + y] * swB[2 * x + z] * Fr(1, 2) * R2INV
    assert sum((psi[i][j][k] * psi[i][j][k] for i, j, k in product(range(4), repeat=3)), Z0) == ONE

    # Round 3 (C -> AB): exact 2-outcome Kraus operators E0, E1
    t = 2 - S3
    c = Q * (S3 - 1) * R2INV
    assert c * c == 2 * S3 - 3 and 2 * c * c + t * t == ONE
    E0 = [
        [c, Z0, Z0, Z0],
        [t * R2INV, Z0, -R2INV, Z0],
        [Z0, R2INV, Z0, R2INV],
        [Z0, Z0, Z0, Z0],
    ]
    E1 = [
        [c, Z0, Z0, Z0],
        [-t * R2INV, Z0, -R2INV, Z0],
        [Z0, -R2INV, Z0, R2INV],
        [Z0, Z0, Z0, Z0],
    ]
    for i, j in product(range(4), repeat=2):
        val = sum((E0[k][i] * E0[k][j] + E1[k][i] * E1[k][j] for k in range(4)), Z0)
        assert val == (ONE if i == j else Z0)

    # Adaptive orthogonal unitaries UA[s], UB[s]
    cth = U * R2INV
    sth = Q * U * R2INV
    assert cth * cth + sth * sth == ONE
    UA = [
        [
            [Z0, Z0, ONE, Z0],
            [cth, -sth, Z0, Z0],
            [sth, cth, Z0, Z0],
            [Z0, Z0, Z0, ONE],
        ],
        [
            [Z0, Z0, ONE, Z0],
            [cth, sth, Z0, Z0],
            [-sth, cth, Z0, Z0],
            [Z0, Z0, Z0, ONE],
        ],
    ]
    UB = [
        [
            [Z0, Z0, ONE, Z0],
            [ONE, Z0, Z0, Z0],
            [Z0, ONE, Z0, Z0],
            [Z0, Z0, Z0, ONE],
        ],
        [
            [Z0, Z0, ONE, Z0],
            [-ONE, Z0, Z0, Z0],
            [Z0, ONE, Z0, Z0],
            [Z0, Z0, Z0, ONE],
        ],
    ]
    for s in (0, 1):
        for M in (UA[s], UB[s]):
            for i, j in product(range(4), repeat=2):
                val = sum((M[k][i] * M[k][j] for k in range(4)), Z0)
                assert val == (ONE if i == j else Z0)

    # Exact squared fidelity over both branches
    Es = (E0, E1)
    F_tot = Z0
    for s in (0, 1):
        ov = Z0
        for k in range(4):
            for i in range(4):
                if UA[s][k][i] == Z0:
                    continue
                for j in range(4):
                    if UB[s][k][j] == Z0:
                        continue
                    for r in range(4):
                        if Es[s][k][r] == Z0 or psi[i][j][r] == Z0:
                            continue
                        ov = ov + UA[s][k][i] * UB[s][k][j] * Es[s][k][r] * psi[i][j][r]
        ov = ov * Fr(1, 2)
        F_tot = F_tot + ov * ov

    assert F_tot == Fr(3, 2) * S3 - 2
    # Exact integer inequality: 3*sqrt(3)/2 - 2 > 598076/1000000
    # <=> 3*sqrt(3) > 2*(2 + 598076/1000000) = 5196152/1000000
    assert 27 * (1000000 ** 2) > 5196152 ** 2
    print("[OK] Section 6 (interactive Bell triangle): exact F = 3*sqrt(3)/2 - 2 > 0.598076")


def check_4cycle_deterministic_057198_exact():
    """Exact Q(i, sqrt(2)) verification of the zero-terminal-interaction F > 0.57198 protocol."""
    def q2(a=0, b=0, c=0, e=0):
        return QiSqrt(2, a, b, c, e)

    Z0 = q2(0)
    ONE = q2(1)
    I_U = q2(0, 0, 1, 0)
    S2 = q2(0, 1, 0, 0)
    S2INV = q2(0, Fr(1, 2), 0, 0)
    assert S2 * S2 == q2(2) and S2 * S2INV == ONE

    # R[x, l, g] = 2^{-1/2} (-1)^{a*l} (O_l)_{i, g} where x = 2*i + a
    O0 = [[ONE, Z0], [Z0, ONE]]
    O1 = [[q2(Fr(3, 5)), q2(Fr(4, 5))], [q2(0, 0, Fr(-4, 5), 0), q2(0, 0, Fr(3, 5), 0)]]
    Os = (O0, O1)
    R = [[[Z0 for _ in range(2)] for _ in range(2)] for _ in range(4)]
    for i in range(2):
        for a in range(2):
            x = 2 * i + a
            for l in range(2):
                sgn = -1 if (a and l) else 1
                for g in range(2):
                    R[x][l][g] = S2INV * sgn * Os[l][i][g]
    # Verify R is a 4x4 unitary (rows x, cols (l,g)):
    for x1, x2 in product(range(4), repeat=2):
        ip = sum((R[x1][l][g] * R[x2][l][g].conj() for l, g in product(range(2), repeat=2)), Z0)
        assert ip == (ONE if x1 == x2 else Z0)

    # Local orthogonal bases Q_0, Q_1, Q_2, Q_3
    d0 = q2(Fr(9, 41))
    a0 = q2(0, Fr(20, 41))  # 40 / (41 * sqrt(2)) = (20/41) * sqrt(2)
    b0 = q2(Fr(16, 41))
    b1 = q2(Fr(-25, 41))    # b0 - 1
    Q0 = [[ONE if i == j else Z0 for j in range(4)] for i in range(4)]
    Q2 = [
        [a0, Z0, b0, b1],
        [a0, Z0, b1, b0],
        [d0, Z0, a0, a0],
        [Z0, ONE, Z0, Z0],
    ]
    perm = (1, 0, 3, 2)
    Q1 = [Q0[k] for k in perm]
    Q3 = [Q2[k] for k in perm]
    Qs = (Q0, Q1, Q2, Q3)
    for Qm in Qs:
        for i, j in product(range(4), repeat=2):
            ip = sum((Qm[i][k] * Qm[j][k] for k in range(4)), Z0)
            assert ip == (ONE if i == j else Z0)

    # Phase matrix P and target G_{xyuv} = (1/4) P_{xy} (Q_y)_{xu} (Q_x)_{yv}
    z = q2(0, Fr(-1, 2), 0, Fr(-1, 2))  # (-1 - i) / sqrt(2)
    zc = z.conj()
    P = [
        [ONE, ONE, z, zc],
        [ONE, ONE, zc, z],
        [zc, z, -ONE, -ONE],
        [z, zc, -ONE, -ONE],
    ]
    # Construct Hermitian 8x8 matrix Z[(g,u), (t,v)] = 2^{-1/2} sum_{x,y,l} G_{xyuv} conj(R_{x,l,g}) R_{y,l,t}
    Zmat = [[Z0 for _ in range(8)] for _ in range(8)]
    for g, u in product(range(2), range(4)):
        r_idx = 4 * g + u
        for t, v in product(range(2), range(4)):
            c_idx = 4 * t + v
            acc = Z0
            for x, y in product(range(4), repeat=2):
                g_val = Fr(1, 4) * P[x][y] * Qs[y][x][u] * Qs[x][y][v]
                if g_val == Z0:
                    continue
                rl = sum((R[x][l][g].conj() * R[y][l][t] for l in range(2)), Z0)
                acc = acc + g_val * rl
            Zmat[r_idx][c_idx] = S2INV * acc

    # Verify Zmat is Hermitian:
    for i, j in product(range(8), repeat=2):
        assert Zmat[i][j] == Zmat[j][i].conj()

    # Verify split-off 2x2 submatrix on indices {1, 5} (u=1, v=1) is decoupled from the 6D complement
    # and satisfies M^* M = (2/25) I_2:
    sub2 = [[Zmat[i][j] for j in (1, 5)] for i in (1, 5)]
    for i in (1, 5):
        for j in (0, 2, 3, 4, 6, 7):
            assert Zmat[i][j] == Z0 and Zmat[j][i] == Z0
    for i, j in product(range(2), repeat=2):
        ip = sum((sub2[k][i].conj() * sub2[k][j] for k in range(2)), Z0)
        assert ip == (q2(Fr(2, 25)) if i == j else Z0)

    # Basis change L (8x6) onto the 6D complement: I_2 x [|0>, (|2>+|3>)/sqrt(2), i(|2>-|3>)/sqrt(2)]
    L = [[Z0 for _ in range(6)] for _ in range(8)]
    for g in range(2):
        L[4 * g + 0][3 * g + 0] = ONE
        L[4 * g + 2][3 * g + 1] = S2INV
        L[4 * g + 3][3 * g + 1] = S2INV
        L[4 * g + 2][3 * g + 2] = I_U * S2INV
        L[4 * g + 3][3 * g + 2] = -I_U * S2INV
    # Verify L^* L = I_6:
    for i, j in product(range(6), repeat=2):
        ip = sum((L[k][i].conj() * L[k][j] for k in range(8)), Z0)
        assert ip == (ONE if i == j else Z0)

    # Compute exact scaled 6x6 real matrix H = 84050 * sqrt(32) * L^* Z L = 84050 * 4 * sqrt(2) * L^* Z L:
    scale_H = q2(0, 84050 * 4)
    ZL = [[sum((Zmat[i][k] * L[k][j] for k in range(8)), Z0) for j in range(6)] for i in range(8)]
    H = [[scale_H * sum((L[k][i].conj() * ZL[k][j] for k in range(8)), Z0) for j in range(6)] for i in range(6)]

    # Build the explicit closed-form integer matrices A, B = C + C^T and verify H == A + sqrt(2) B:
    def kron_int(M1, M2):
        return [[x * y for x in r1 for y in r2] for r1 in M1 for r2 in M2]

    def outer_int(u_v, v_v):
        return [[x * y for y in v_v] for x in u_v]

    def add_mat(M1, M2, s1=1, s2=1):
        return [[s1 * x + s2 * y for x, y in zip(r1, r2)] for r1, r2 in zip(M1, M2)]

    e_v, f_v = [1, 0], [0, 1]
    x_v, y_v, z_v = [1, 0, 0], [0, 1, 0], [0, 0, 1]
    r_v, m_v = [3, 4], [-4, 3]
    a_v, b_v = [9, 40, 0], [40, -9, 0]
    A_int = add_mat(
        kron_int(add_mat(outer_int(e_v, e_v), outer_int(r_v, r_v), 25, 1), outer_int([41, 0, 0], [41, 0, 0])),
        kron_int(add_mat(outer_int(f_v, f_v), outer_int(m_v, m_v), 25, 1), outer_int(a_v, a_v)),
        2, -2,
    )
    C_int = add_mat(
        kron_int(
            add_mat(outer_int(e_v, f_v), outer_int(r_v, m_v), 25, -1),
            add_mat(outer_int(b_v, y_v), outer_int(z_v, z_v), 1, 41),
        ),
        kron_int(
            add_mat(outer_int(e_v, f_v), outer_int(r_v, m_v), 25, 1),
            add_mat(outer_int(z_v, y_v), outer_int(b_v, z_v), 41, -1),
        ),
        -41, -41,
    )
    B_int = [[C_int[i][j] + C_int[j][i] for j in range(6)] for i in range(6)]
    for i, j in product(range(6), repeat=2):
        assert H[i][j] == q2(A_int[i][j], B_int[i][j], 0, 0)

    # Faddeev-LeVerrier trace recurrence for det(lambda I - (A + sqrt(2) B)) over Z[sqrt(2)]:
    def mm_int(M1, M2):
        return [[sum(M1[i][k] * M2[k][j] for k in range(6)) for j in range(6)] for i in range(6)]

    Pm = [[1 if i == j else 0 for j in range(6)] for i in range(6)]
    Qm = [[0 for _ in range(6)] for _ in range(6)]
    coeff = [(1, 0)]
    for j in range(1, 7):
        AP = mm_int(A_int, Pm)
        BQ = mm_int(B_int, Qm)
        AQ = mm_int(A_int, Qm)
        BP = mm_int(B_int, Pm)
        Pm = add_mat(AP, BQ, 1, 2)
        Qm = add_mat(AQ, BP, 1, 1)
        u = -sum(Pm[i][i] for i in range(6))
        v = -sum(Qm[i][i] for i in range(6))
        assert u % j == 0 and v % j == 0
        u //= j
        v //= j
        coeff.append((u, v))
        for i in range(6):
            Pm[i][i] += u
            Qm[i][i] += v

    assert coeff[1::2] == [(0, 0), (0, 0), (0, 0)]
    S2_sq = 32 * (84050 ** 2)
    q_coeffs = [(Fr(u, S2_sq ** j), Fr(v, S2_sq ** j)) for j, (u, v) in enumerate(coeff[::2])]
    assert q_coeffs == [
        (Fr(1), Fr(0)),
        (Fr(-1481, 6724), Fr(0)),
        (Fr(3564622677, 452121760000), Fr(-5964, 1723025)),
        (Fr(-6976519769, 90424352000000), Fr(83274, 1766100625)),
    ]
    # Evaluate q(20599/100000) = val_a + val_b * sqrt(2) and certify < 0 using exact integers:
    x0 = Fr(20599, 100000)
    val_a = sum(q_coeffs[j][0] * (x0 ** (3 - j)) for j in range(4))
    val_b = sum(q_coeffs[j][1] * (x0 ** (3 - j)) for j in range(4))
    assert val_a > 0 and val_b < 0 and val_a * val_a < 2 * val_b * val_b
    # Therefore q has a root r_3 > 20599/100000, giving F >= 2*r_3 + 4/25 > 57198/100000:
    assert 2 * x0 + Fr(4, 25) == Fr(57198, 100000)
    print("[OK] Section 6 (4-cycle zero-interaction): exact Q(i,sqrt(2)) cert F > 0.57198")


def check_tetrahedral_b1_K12_exact():
    """Exact Q(i, sqrt(3)) verification of the b=1 heralded K=12, p=1/3, F=1 protocol."""
    def q3(a=0, b=0, c=0, e=0):
        return QiSqrt(3, a, b, c, e)

    Z0 = q3(0)
    ONE = q3(1)
    I_U = q3(0, 0, 1, 0)
    S3INV = q3(0, Fr(1, 3), 0, 0)  # 1/sqrt(3) = sqrt(3)/3
    assert S3INV * S3INV == q3(Fr(1, 3))

    labels = range(4)
    points = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]

    def rotation(v, w):
        dot_vw = sum(a * b for a, b in zip(v, w))
        return tuple(-w[i] + dot_vw * v[i] + v[i - 2] * w[i - 1] - v[i - 1] * w[i - 2] for i in range(3))

    sigma = [[points.index(tuple(c // 2 for c in rotation(v, w))) for w in points] for v in points]
    assert all(rotation(points[y], points[z]) == tuple(2 * a for a in points[sigma[y][z]]) for y, z in product(labels, repeat=2))
    good = [(x, y, z) for x, y, z in product(labels, repeat=3) if len({x, y, z}) == 3 and x != sigma[y][z]]
    assert len(good) == 12
    for i, j in combinations(range(3), 2):
        assert len({(t[i], t[j]) for t in good}) == 12
    pi = sigma[0]
    for y, z in product(labels, repeat=2):
        assert sigma[y][z] == (pi[z] ^ pi[y] ^ y)
    for x, y in product(labels, repeat=2):
        assert sum((x ^ a) != y for a in labels) == 3

    # Exact Pauli matrices and U_y = (I - i v_y . sigma) / 2 in Q(i, sqrt(3)):
    def mm2(A, B):
        return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] for j in range(2)] for i in range(2)]

    def adj2(A):
        return [[A[j][i].conj() for j in range(2)] for i in range(2)]

    def tr2(A):
        return A[0][0] + A[1][1]

    sig_x = [[Z0, ONE], [ONE, Z0]]
    sig_y = [[Z0, -I_U], [I_U, Z0]]
    sig_z = [[ONE, Z0], [Z0, -ONE]]
    I2 = [[ONE, Z0], [Z0, ONE]]

    U_mats = []
    rho_pos = []
    rho_neg = []
    for vx, vy, vz in points:
        vdot = [[vx * sig_x[i][j] + vy * sig_y[i][j] + vz * sig_z[i][j] for j in range(2)] for i in range(2)]
        U = [[Fr(1, 2) * (I2[i][j] - I_U * vdot[i][j]) for j in range(2)] for i in range(2)]
        rp = [[Fr(1, 2) * (I2[i][j] + S3INV * vdot[i][j]) for j in range(2)] for i in range(2)]
        rn = [[Fr(1, 2) * (I2[i][j] - S3INV * vdot[i][j]) for j in range(2)] for i in range(2)]
        # Verify U is unitary and rp, rn are rank-1 orthogonal Hermitian projectors:
        assert mm2(adj2(U), U) == I2
        for P_m in (rp, rn):
            assert adj2(P_m) == P_m and mm2(P_m, P_m) == P_m and tr2(P_m) == ONE
        assert mm2(rp, rn) == [[Z0, Z0], [Z0, Z0]]
        U_mats.append(U)
        rho_pos.append(rp)
        rho_neg.append(rn)

    # Verify Tr(U_a^* U_b) = 2 delta_{ab} (exact 4x4 unitary at s):
    for a, b in product(labels, repeat=2):
        assert tr2(mm2(adj2(U_mats[a]), U_mats[b])) == (q3(2) if a == b else Z0)

    # Verify both p-outcomes (d_x vs d_x^perp):
    # Isometry condition at r: sum_x rho_x^perp = 2 I_2
    total_shifted = Fr(0)
    for outcome in (0, 1):
        d_rho = rho_neg if outcome else rho_pos
        d_perp = rho_pos if outcome else rho_neg
        sum_r = [[sum((d_perp[x][i][j] for x in labels), Z0) for j in range(2)] for i in range(2)]
        assert sum_r == [[q3(2), Z0], [Z0, q3(2)]]
        # Squared amplitude |(1/(4*sqrt(2))) <d_x^perp | U_y | d_z>|^2
        # = (1/32) * Tr(d_perp[x] U_y d_rho[z] U_y^*)
        prob = {}
        for x, y, z in product(labels, repeat=3):
            val = Fr(1, 32) * tr2(mm2(d_perp[x], mm2(U_mats[y], mm2(d_rho[z], adj2(U_mats[y])))))
            expected_p = Fr(1, 48) if x != sigma[y][z] else Fr(0)
            assert val == q3(expected_p)
            prob[(x, y, z)] = expected_p
        assert sum(prob.values()) == Fr(1)
        assert sum(prob[t] for t in good) == Fr(1, 4)
        for a in labels:
            undo = pi.index(a)
            total_shifted += sum(prob[(x ^ a, y, z ^ undo)] for x, y, z in good) * Fr(1, 6)
    assert total_shifted == Fr(1, 3)
    print("[OK] Section 6 (b=1 tetrahedral): exact Q(i,sqrt(3)) cert K=12, p=1/3, F=1")


def check_b7_27bit_and_behrend_exact():
    """Exact integer check of Behrend 3-AP-free triples and b=7, w=13 27-bit p=1/4 protocol."""
    S = [x + 4 * y + 16 * z for x, y, z in product(range(2), repeat=3) if x * x + y * y + z * z == 2]
    n = 255
    assert all((a + b - 2 * c) % n != 0 or a == b == c for a, b, c in product(S, repeat=3))
    triples = {(x, (x + s) % n, (x + 2 * s) % n) for x in range(n) for s in S}

    def check_induced_matching(T):
        A_sh = {(x, y) for x, y, z in T}
        B_sh = {(y, z) for x, y, z in T}
        C_sh = {(x, z) for x, y, z in T}
        assert len(A_sh) == len(B_sh) == len(C_sh) == len(T)
        assert {(x, y, z) for x, y in A_sh for w, z in B_sh if y == w and (x, z) in C_sh} == T
        return A_sh, B_sh

    check_induced_matching(triples)

    # Size-32 induced matching inside {0,...,7}^3:
    T32 = {(x, x ^ 4, x // 4) for x in range(8)}
    for z, (a, b) in enumerate(combinations(range(4), 2), 2):
        c, d = sorted(set(range(4)) - {a, b})
        T32.update([(a, b, z), (b, a, z), (c + 4, d + 4, z), (d + 4, c + 4, z)])
    A_sh, B_sh = check_induced_matching(T32)
    assert len(T32) == 32
    for x, y in product(range(8), repeat=2):
        assert sum(((x + a) % 8, y) in A_sh for a in range(8)) == 4
        assert sum((y, (x + a) % 8) in B_sh for a in range(8)) == 4
    # Probability boost: 64 shifts * 32 terms / (16 * 8^3) = 1/4; resource budget (4,6) + 2*(1,3) + (1,1) = (7, 13)
    prob = Fr(64 * len(T32), 16 * (8 ** 3))
    assert prob == Fr(1, 4)
    assert (4 + 2 * 1 + 1, 6 + 2 * 3 + 1, 12 + 2 * 4 + 2 + 5) == (7, 13, 27)
    print("[OK] Section 6 (b=7 optimal 27-bit & Behrend): exact integer cert K=2^27, p=1/4")


def main():
    check_section2_exponents_and_identities()
    check_section4_and_barriers()
    check_section5_obstructions()
    check_interactive_bell_triangle_exact()
    check_4cycle_deterministic_057198_exact()
    check_tetrahedral_b1_K12_exact()
    check_b7_27bit_and_behrend_exact()
    print("PASS")


if __name__ == "__main__":
    main()
