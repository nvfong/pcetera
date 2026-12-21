# -*- coding: utf-8 -*-
"""
Tests against Tsay et al., J. Am. Chem. Soc. 2015, 137, 14114

DMSO, on the Wayner 1993 set (potentials vs NHE in water)
Tolerance 0.066 kcal/mol: half a printed unit, plus 0.016 (the SI's 1.37 & 60.7 vs RT ln10 & this set's 60.69)

@author: Nathan Fong
"""

import pytest
from pcetera import thermo

WP = thermo.get_h_ref("Wayner 1993", "dmso", "NHE")


### Check H2 -> H+ + H- from the set (C_hyd + 2F E(H+/H2)) is Table 4's 60.7, to half a printed unit
def test_table4():
    assert thermo.c_hyd(WP) + 2 * thermo.F * WP.h["e_h2"] == pytest.approx(60.7, abs=0.05)


### SI p. S24, anilinium pKa 3.6: Keq of M+ + B + H2 -> MH + BH+ (Keq2 of H2 generation given as 1/Keq2) & hydricity printed
RUNS = [(1 / 1.00, 55.8),       # Generation of H2 from 3 and anilinium in DMSO
        (1 / 1.46, 55.5),
        (1 / 1.79, 55.4),
        (0.479,    55.3),       # Heterolytic cleavage of H2 by 1 and aniline in DMSO
        (0.687,    55.5),
        (0.456,    55.3)]

### Check each run's hydricity from its Keq, labeled on the set & made from keq
@pytest.mark.parametrize("keq, hyd", RUNS)
def test_si_s24(keq, hyd):
    x = thermo.hydricity_from_keq(3.6, keq, WP)
    assert x == pytest.approx(hyd, abs=0.066)
    assert (x.quantity, x.h_ref, x.made_from) == ("hydricity", ("Wayner 1993", "dmso"), "keq")
