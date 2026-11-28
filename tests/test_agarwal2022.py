# -*- coding: utf-8 -*-
"""
Tests against Agarwal et al., Chem. Rev. 2022, 122, 1-49 (phase 1 gate, BDFE half)

Values kept as printed (strings), pass marks can follow the printed digits.
The source rounded its coefficients (0.0592 V per pKa unit, 23.06). I do not, which
makes D = 0.0592 - RT ln10/F = 0.0000407 V per pKa unit on top of the rounding.

@author: Nathan Fong
"""

import pytest
from pcetera import thermo

D = 0.0592 - thermo.R * 298.15 * thermo.LN10 / thermo.F     # Source's rounded 0.0592 vs exact, ~0.0000407 V


def _unit(printed):
    """One unit in the last printed digit, e.g. '10.1' -> 0.1, '-0.674' -> 0.001, '66' -> 1"""
    return 10.0 ** -len(printed.split(".")[1]) if "." in printed else 1.0


### C_G built from the stored pair against the C_G column of Table 1
### Half a unit for the printed C_G, plus 0.06 for the rounding of dGf(H.) and E(H+/H2)
@pytest.mark.parametrize("solvent, c_g", [("water", "52.8"), ("mecn", "52.6"), ("dmso", "68"),
                                          ("dmf", "67.6"), ("meoh", "63.4"), ("thf", "59.9")])
def test_c_g_table1(solvent, c_g):
    assert thermo.c_g(solvent) == pytest.approx(float(c_g), abs=0.5 * _unit(c_g) + 0.06)


### Rows from Table 6 (and Table 5 for H2NOH): name, solvent, electrode, E(X./X-), pKa(XH), E vs H2, BDFE
ROWS = [("phenol",             "water", "SHE",     "0.79",   "10.0",  "1.38",  "84.7"),
        ("4-methoxyphenol",    "water", "SHE",     "0.54",   "10.1",  "1.14",  "79.0"),
        ("4-nitrophenol",      "water", "SHE",     "1.22",   "7.1",   "1.64",  "90.6"),
        ("2,4,6-tBu3-phenol",  "dmso",  "Fc+/Fc",  "-0.674", "17.8",  "1.050", "76.8"),   # Table 6, footnote i
        ("4-aminophenol",      "dmso",  "Fc+/Fc",  "-1.060", "20.75", "0.839", "71.9"),   # Printed E vs H2 is a unit high either way
        ("H2NOH",              "water", "SHE",     "0.09",   "13.7",  "0.90",  "73.6")]

@pytest.mark.parametrize("name, solvent, ref, e, pka, e_h2, bdfe", ROWS)
def test_square_scheme_rows(name, solvent, ref, e, pka, e_h2, bdfe):
    slack = D * float(pka)
    e_h2_calc = thermo.e_vs_h2(float(pka), float(e), solvent, ref)
    assert e_h2_calc == pytest.approx(float(e_h2), abs=_unit(e_h2) + slack)
    assert thermo.bdfe_from_e_h2(e_h2_calc, solvent) == pytest.approx(float(bdfe), abs=0.5 * _unit(bdfe) + thermo.F * slack)


### TEMPOH in MeCN (Table 5): E vs H2 was measured, so only eq 18
def test_tempoh_eq18():
    assert thermo.bdfe_from_e_h2(0.60, "mecn") == pytest.approx(66.0, abs=0.5)


### 2,4,6-tBu3-phenol in MeCN (Table 6) doesn't close: the pKa (28) is extrapolated from DMSO
### and E (-0.67) was back-calculated. Through E and pKa vs the measured E vs H2 of 0.99 the loop
### is off by ~0.6 kcal/mol, and that has to show up, not get absorbed
def test_open_loop_tbu3_mecn():
    via_pka = thermo.bdfe_from_e_h2(thermo.e_vs_h2(28, -0.67, "mecn", "Fc+/Fc"), "mecn")
    measured = thermo.bdfe_from_e_h2(0.99, "mecn")
    assert via_pka - measured == pytest.approx(0.56, abs=0.01)


### A potential on the wrong electrode, or a solvent with no reference values, has to be refused
def test_refuses():
    with pytest.raises(ValueError):
        thermo.e_vs_h2(17.8, -0.674, "dmso", "SHE")
    with pytest.raises(ValueError):
        thermo.e_vs_h2(10.0, 0.79, "benzene", "SHE")
    with pytest.raises(ValueError):
        thermo.bdfe_from_e_h2(1.0, "benzene")
