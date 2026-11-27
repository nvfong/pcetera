# -*- coding: utf-8 -*-
"""
Tests for thermo.py

Doesn't use real energies, loop tests check identities that hold for any numbers,
so they catch sign/bookkeeping errors

@author: Nathan Fong
"""

import pytest
from pcetera import thermo

RTLN10 = thermo.R * 298.15 * thermo.LN10


### Derived constants against CODATA
def test_constants():
    assert thermo.R * 4184 == pytest.approx(8.314462618, rel=1e-9)     # J/(mol K)
    assert thermo.F * 4184 == pytest.approx(96485.33212, rel=1e-9)     # C/mol
    assert thermo.HARTREE == pytest.approx(627.5094740631, rel=1e-10)
    assert RTLN10 == pytest.approx(1.36425, abs=1e-5)                   # The "1.37" in most papers


def test_to_kcal():
    assert thermo.to_kcal(1.0, "hartree") == pytest.approx(627.5095, abs=1e-4)
    assert thermo.to_kcal(4.184, "kJ/mol") == pytest.approx(1.0)
    assert thermo.to_kcal(1.0, "eV") == pytest.approx(23.0605, abs=1e-4)
    with pytest.raises(ValueError):
        thermo.to_kcal(1.0, "kelvin")


### One RT ln10 of deprotonation free energy = one pKa unit, only differences matter
def test_pka():
    assert thermo.pka(0.0, 10 * RTLN10, 0.0) == pytest.approx(10.0)
    assert thermo.pka(-50.0, -50.0, 3 * RTLN10) == pytest.approx(3.0)
    assert thermo.pka(0.0, RTLN10, 0.0, temp=350.0) == pytest.approx(298.15 / 350.0)


### Sign, n, reference electrode, electron free energy
def test_potential():
    F = thermo.F
    assert thermo.potential(0.0, F, 0.0, e_abs_ref=0.0) == pytest.approx(1.0)           # Red -> Ox costs F: +1 V
    assert thermo.potential(0.0, F, 0.0, e_abs_ref=4.0) == pytest.approx(-3.0)          # Same couple vs a reference at 4 V
    assert thermo.potential(0.0, 2 * F, 0.0, e_abs_ref=0.0, n=2) == pytest.approx(1.0)
    assert thermo.potential(0.0, F, -F, e_abs_ref=0.0) == pytest.approx(0.0)            # G(e-) counts like any other particle


### Square scheme: XH -> X- -> X. has to match XH -> X. directly
def test_square_scheme_closes():
    g = {"XH": 0.0, "X-": 290.0, "X.": 395.0}     # Node free energies
    g_h, g_e, g_hatom = -270.0, -1.0, -310.0        # H+, e-, H.
    e_ref = 4.0

    pka = thermo.pka(g["XH"], g["X-"], g_h)
    e = thermo.potential(g["X-"], g["X."], g_e, e_ref)   # E(X./X-)
    c_g = g_hatom - g_h - g_e + thermo.F * e_ref         # H+ + e- -> H. on this reference scale

    path = RTLN10 * pka + thermo.F * e + c_g
    assert path == pytest.approx(thermo.bdfe(g["XH"], g["X."], g_hatom))


### Usual hydricity cycle: lose H+, then 2 e-, then H+ + 2 e- -> H-
def test_hydricity_cycle_closes():
    g = {"XH": 0.0, "X-": 285.0, "X+": 420.0}     # Node free energies
    g_h, g_e, g_hydride = -270.0, -1.0, -140.0      # H+, e-, H-
    e_ref = 4.0

    pka = thermo.pka(g["XH"], g["X-"], g_h)
    e2 = thermo.potential(g["X-"], g["X+"], g_e, e_ref, n=2)     # E(X+/X-), 2 electrons
    h_minus = g_hydride - g_h - 2 * g_e + 2 * thermo.F * e_ref   # H+ + 2 e- -> H- on this reference scale

    path = RTLN10 * pka + 2 * thermo.F * e2 + h_minus
    assert path == pytest.approx(thermo.hydricity(g["XH"], g["X+"], g_hydride))
