# -*- coding: utf-8 -*-
"""
Tests against Agarwal et al., Chem. Rev. 2022, 122, 1-49

Values kept as printed (strings), pass marks can follow the printed digits.
The source rounded its coefficients (0.0592 V per pKa unit, 23.06). Not done here which
makes D = 0.0592 - RT ln10/F = 0.0000407 V per pKa unit on top of the rounding.

@author: Nathan Fong
"""

import pytest
from pcetera import thermo

D = 0.0592 - thermo.R * 298.15 * thermo.LN10 / thermo.F     # Source's rounded 0.0592 vs exact, ~0.0000407 V
MECN = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")


def _unit(printed):
    """One unit in the last printed digit, e.g. '10.1' -> 0.1, '-0.674' -> 0.001, '66' -> 1"""
    return 10.0 ** -len(printed.split(".")[1]) if "." in printed else 1.0


### Check C_G from the stored pair against the C_G column of Table 1
### Half a unit for the printed C_G, plus 0.06 for rounding of dGf(H.) & E(H+/H2)
@pytest.mark.parametrize("solvent, ref, c_g", [("water", "SHE", "52.8"), ("mecn", "Fc+/Fc", "52.6"),
                                               ("dmso", "Fc+/Fc", "68"), ("dmf", "Fc+/Fc", "67.6"),
                                               ("meoh", "Fc+/Fc", "63.4"), ("thf", "Fc+/Fc", "59.9")])
def test_c_g_table1(solvent, ref, c_g):
    h = thermo.get_h_ref("Agarwal 2022", solvent, ref)
    assert thermo.c_g(h) == pytest.approx(float(c_g), abs=0.5 * _unit(c_g) + 0.06)


### Rows from Table 6 (and Table 5 for H2NOH): name, solvent, electrode, E(X./X-), pKa(XH), E vs H2, BDFE
ROWS = [("phenol",             "water", "SHE",     "0.79",   "10.0",  "1.38",  "84.7"),
        ("4-methoxyphenol",    "water", "SHE",     "0.54",   "10.1",  "1.14",  "79.0"),
        ("4-nitrophenol",      "water", "SHE",     "1.22",   "7.1",   "1.64",  "90.6"),
        ("2,4,6-tBu3-phenol",  "dmso",  "Fc+/Fc",  "-0.674", "17.8",  "1.050", "76.8"),   # Table 6, footnote i
        ("4-aminophenol",      "dmso",  "Fc+/Fc",  "-1.060", "20.75", "0.839", "71.9"),   # Printed E vs H2 is a unit high either way
        ("H2NOH",              "water", "SHE",     "0.09",   "13.7",  "0.90",  "73.6")]

@pytest.mark.parametrize("name, solvent, ref, e, pka, e_vs_h2, bdfe", ROWS)
def test_square_scheme_rows(name, solvent, ref, e, pka, e_vs_h2, bdfe):
    h = thermo.get_h_ref("Agarwal 2022", solvent, ref)
    slack = D * float(pka)
    e_vs_h2_calc = thermo.e_vs_h2_from_pka(float(pka), float(e), h)
    assert e_vs_h2_calc == pytest.approx(float(e_vs_h2), abs=_unit(e_vs_h2) + slack)
    assert thermo.bdfe_from_e_vs_h2(e_vs_h2_calc, h) == pytest.approx(float(bdfe), abs=0.5 * _unit(bdfe) + thermo.F * slack)


### Check TEMPOH in MeCN (Table 5), E vs H2 measured so eq 18 only
def test_tempoh_eq18():
    assert thermo.bdfe_from_e_vs_h2(0.60, MECN) == pytest.approx(66.0, abs=0.5)


### Check 2,4,6-tBu3-phenol in MeCN (Table 6) stays ~0.6 kcal/mol open
### pKa (28) extrapolated from DMSO & E (-0.67) back-calculated, vs measured E vs H2 of 0.99
def test_open_loop_tbu3_mecn():
    via_pka = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(28, -0.67, MECN), MECN)
    measured = thermo.bdfe_from_e_vs_h2(0.99, MECN)
    assert via_pka - measured == pytest.approx(0.56, abs=0.01)


### Check refusals: wrong electrode, unknown solvent or set, hydride constant from a set w/o one
def test_refuses():
    with pytest.raises(ValueError):
        thermo.get_h_ref("Agarwal 2022", "dmso", "SHE")
    with pytest.raises(ValueError):
        thermo.get_h_ref("Agarwal 2022", "benzene", "SHE")
    with pytest.raises(ValueError):
        thermo.get_h_ref("Warren 2010", "mecn", "Fc+/Fc")     # 2010 constants, superseded by Agarwal 2022
    with pytest.raises(ValueError):
        thermo.c_hyd(MECN)
