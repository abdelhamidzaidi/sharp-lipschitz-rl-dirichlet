"""Independent checks of the certificate files written by numerics_fractional_bvp.py.

Uses exact rational arithmetic (fractions) and mpmath only. It does not re-prove the
cell inequalities, which are established by the ball-arithmetic routine of the main
script; it checks that the reported enclosures follow from the certified
constants, that all printed end points are rounded outward, that every numerical
reference zero lies in its enclosure, that pi^2 lies in the enclosure at alpha = 2,
that the constant of Example 7.2 satisfies c_+ < 1/10.650, and, after a full run,
that the exported gain bounds at alpha = 1.001 exceed 11.08 and 7.88.
Run:  python check_certificates.py
"""
import csv
from fractions import Fraction as Fr
from pathlib import Path
import mpmath as mp

mp.mp.dps = 50
mp.iv.dps = 50


def _exact(raw):
    """Exact rational value of a raw mpmath binary float (an interval end point)."""
    pnum, qden = mp.libmp.to_rational(raw)
    return Fr(int(pnum), int(qden))


D = Path(__file__).resolve().parent / 'numerical_results'


def rows(name):
    with open(D / (name + '.csv')) as f:
        return list(csv.DictReader(f))


EXPECTED = {'certified_enclosures': (12, 20), 'certified_near_one': (6, 20), 'near_one_n12': (1, 12)}


def check_file(name):
    out = []
    rs = rows(name)
    count, n_expected = EXPECTED[name]
    assert len(rs) == count, f'{name}: expected {count} rows, found {len(rs)}'
    assert len({Fr(r['alpha_exact']) for r in rs}) == count, f'{name}: repeated orders'
    assert all(int(r['n']) == n_expected for r in rs), f'{name}: unexpected iteration number'
    for r in rs:
        assert Fr(r['alpha_exact']) == Fr(r['alpha']), r
        cl, cu = Fr(r['c_lower']), Fr(r['c_upper'])
        assert r['verification_status'] == 'proved', r
        assert Fr(r['min_cell_lower_bound_upper_side_rounded_down']) > 0, r
        assert Fr(r['min_cell_lower_bound_lower_side_rounded_down']) > 0, r
        assert 0 < cl <= cu, r
        zl, zu = 1 / cu, 1 / cl
        assert Fr(r['z_lower_15_digits_down']) <= zl and zu <= Fr(r['z_upper_15_digits_up']), r
        assert Fr(r['z_lower_rounded_down']) <= zl and zu <= Fr(r['z_upper_rounded_up']), r
        out.append((r['alpha'], zl, zu, r))
    return out


def main():
    main_tab = check_file('certified_enclosures')
    near = check_file('certified_near_one')
    ex = check_file('near_one_n12')
    assert Fr(ex[0][3]['alpha_exact']) == Fr(1001, 1000)
    # relative width of the unrounded enclosures, (U - L)/L
    w = max((zu - zl) / zl for _, zl, zu, _ in main_tab)
    print(f'largest relative width (U-L)/L at the twelve orders: {float(w):.3e}')
    assert w < Fr(5, 10 ** 7)
    # numerical reference zeros (files written only by the full run)
    if not (D / 'thresholds.csv').exists() or not (D / 'near_one.csv').exists():
        print('thresholds.csv or near_one.csv missing: run the full script to check the reference zeros')
        zs = None
    else:
        zs = {r['alpha']: Fr(r['z_alpha']) for r in rows('thresholds')}
    if zs is not None:
        for a, zl, zu, _ in main_tab:
            key = next(k for k in zs if Fr(k) == Fr(a))
            assert zl <= zs[key] <= zu, (a, zs[key])
        for r in rows('near_one'):
            a = r['alpha']
            zl, zu = next((x[1], x[2]) for x in near if Fr(x[0]) == Fr(a))
            assert zl <= Fr(r['z_alpha']) <= zu, a
        print('all 18 numerical reference zeros lie in their certified enclosures')
        # proved gain bounds near order one: exported decimals, checked against the claims of the paper
        g = {Fr(r['alpha']): r for r in rows('near_one')}
        r1001 = g[Fr(1001, 1000)]
        assert Fr(r1001['R_B_proved_lower_bound']) > Fr(1108, 100)
        assert Fr(r1001['R_HS_proved_lower_bound']) > Fr(788, 100)
    # exact value at alpha = 2
    # pi^2 enclosed by interval arithmetic: [pi2_lo, pi2_hi] contains pi^2
    p2 = mp.iv.pi ** 2
    pi2_lo, pi2_hi = _exact(p2._mpi_[0]), _exact(p2._mpi_[1])
    zl, zu = next((x[1], x[2]) for x in main_tab if Fr(x[0]) == 2)
    assert zl < pi2_lo and pi2_hi < zu
    # Example 7.2
    cu = Fr(ex[0][3]['c_upper'])
    assert cu * Fr(10650, 1000) < 1
    print('Example 7.2: c_+ =', ex[0][3]['c_upper'], ' 1/c_+ =', float(1 / cu), '> 10.650')
    if zs is None:
        print('certificate arithmetic checks passed; numerical root containment was not checked '
              '(run the full script first)')
    else:
        print('all certificate and numerical root checks passed')


if __name__ == '__main__':
    main()
