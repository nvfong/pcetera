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
    """Return one unit in the last printed digit, e.g. '10.1' -> 0.1, '-0.674' -> 0.001, '66' -> 1"""
    return 10.0 ** -len(printed.split(".")[1]) if "." in printed else 1.0


### Table 1: solvent, electrode, dGf(H.), E(H+/H2), C_G
TABLE1 = [("water", "SHE",     "52.8", "0.00",   "52.8"),
          ("mecn",  "Fc+/Fc",  "52.0", "-0.028", "52.6"),
          ("dmso",  "Fc+/Fc",  "52.6", "-0.67",  "68"),
          ("dmf",   "Fc+/Fc",  "52.3", "-0.662", "67.6"),
          ("meoh",  "Fc+/Fc",  "51.9", "-0.501", "63.4"),     # No worked row for MeOH in any table
          ("thf",   "Fc+/Fc",  "52.0", "-0.343", "59.9")]

### Check the stored pair against Table 1 as printed (typo guard), then C_G from it against the C_G column
### Half a unit for the printed C_G, plus 0.06 for rounding of dGf(H.) & E(H+/H2)
@pytest.mark.parametrize("solvent, ref, dgf_h, e_h2, c_g", TABLE1)
def test_table1(solvent, ref, dgf_h, e_h2, c_g):
    h = thermo.get_h_ref("Agarwal 2022", solvent, ref)
    assert (h["dgf_h"], h["e_h2"]) == (float(dgf_h), float(e_h2))
    assert thermo.c_g(h) == pytest.approx(float(c_g), abs=0.5 * _unit(c_g) + 0.06)


### Rows from Table 6 (Table 5 for H2NOH, Table 23 for LGCuOH): name, solvent, electrode, E(X./X-), pKa(XH), E vs H2, BDFE
ROWS = [("phenol",             "water", "SHE",     "0.79",   "10.0",  "1.38",  "84.7"),
        ("4-methoxyphenol",    "water", "SHE",     "0.54",   "10.1",  "1.14",  "79.0"),
        ("4-nitrophenol",      "water", "SHE",     "1.22",   "7.1",   "1.64",  "90.6"),
        ("2,4,6-tBu3-phenol",  "dmso",  "Fc+/Fc",  "-0.674", "17.8",  "1.050", "76.8"),   # Table 6, footnote i
        ("4-aminophenol",      "dmso",  "Fc+/Fc",  "-1.060", "20.75", "0.839", "71.9"),   # Printed E vs H2 is a unit high either way
        ("H2NOH",              "water", "SHE",     "0.09",   "13.7",  "0.90",  "73.6"),
        ("LGCuOH",             "thf",   "Fc+/Fc",  "-0.074", "18.8",  "1.382", "83.9")]

@pytest.mark.parametrize("name, solvent, ref, e, pka, e_vs_h2, bdfe", ROWS)
def test_square_scheme_rows(name, solvent, ref, e, pka, e_vs_h2, bdfe):
    h = thermo.get_h_ref("Agarwal 2022", solvent, ref)
    slack = D * float(pka)
    e_vs_h2_calc = thermo.e_vs_h2_from_pka(float(pka), float(e), h)
    assert e_vs_h2_calc == pytest.approx(float(e_vs_h2), abs=_unit(e_vs_h2) + slack)
    assert thermo.bdfe_from_e_vs_h2(e_vs_h2_calc, h) == pytest.approx(float(bdfe), abs=0.5 * _unit(bdfe) + thermo.F * slack)


### Rows w/ E vs H2 measured, so eq 18 only: name, solvent, electrode, E vs H2, BDFE
EQ18_ROWS = [("TEMPOH",                     "mecn", "Fc+/Fc", "0.60",   "66"),      # Table 5
             ("CO2/CO",                     "dmf",  "Fc+/Fc", "-0.068", "50.7"),    # Table 21, -dG/n per H
             ("4-methoxy-2,6-tBu2-phenol",  "thf",  "Fc+/Fc", "0.838",  "71.3")]    # Table 6

@pytest.mark.parametrize("name, solvent, ref, e_vs_h2, bdfe", EQ18_ROWS)
def test_eq18_rows(name, solvent, ref, e_vs_h2, bdfe):
    h = thermo.get_h_ref("Agarwal 2022", solvent, ref)
    assert thermo.bdfe_from_e_vs_h2(float(e_vs_h2), h) == pytest.approx(float(bdfe), abs=0.5 * _unit(bdfe))


### Check 2,4,6-tBu3-phenol in MeCN (Table 6) stays ~0.6 kcal/mol open
### pKa (28) extrapolated from DMSO & E (-0.67) back-calculated, vs measured E vs H2 of 0.99
def test_open_loop_tbu3_mecn():
    via_pka = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(28, -0.67, MECN), MECN)
    measured = thermo.bdfe_from_e_vs_h2(0.99, MECN)
    assert via_pka - measured == pytest.approx(0.56, abs=0.01)


### Check refusals: wrong electrode, unknown solvent or set, hydride constant from a set w/o one, E vs H2 from another solvent
def test_refuses():
    with pytest.raises(ValueError):
        thermo.get_h_ref("Agarwal 2022", "dmso", "SHE")
    with pytest.raises(ValueError):
        thermo.get_h_ref("Agarwal 2022", "benzene", "SHE")
    with pytest.raises(ValueError):
        thermo.get_h_ref("Warren 2010", "mecn", "Fc+/Fc")     # 2010 constants, superseded by Agarwal 2022
    with pytest.raises(ValueError):
        thermo.c_hyd(MECN)
    dmso_e_vs_h2 = thermo.e_vs_h2_from_pka(17.8, -0.674, thermo.get_h_ref("Agarwal 2022", "dmso", "Fc+/Fc"))   # 2,4,6-tBu3-phenol
    with pytest.raises(ValueError):
        thermo.bdfe_from_e_vs_h2(dmso_e_vs_h2, MECN)
