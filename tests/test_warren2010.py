# -*- coding: utf-8 -*-
"""
Tests against Warren et al., Chem. Rev. 2010, 110, 6961 (superseded by Agarwal 2022)

C_G only, potentials vs NHE in water & Fc+/Fc otherwise
Printed BDFEs below follow eq 7, BDFE = 1.37 pKa + 23.06 E + C_G. The source rounded RT ln10 to 1.37,
not done here, which leaves 1.37 - RT ln10 = 0.0058 per pKa unit on top of the rounding

@author: Nathan Fong
"""

import pytest
from pcetera import thermo

RTLN10 = thermo.R * 298.15 * thermo.LN10


### Table 1: solvent, electrode, C_G
TABLE1 = [("water", "NHE",     57.6),
          ("mecn",  "Fc+/Fc",  54.9),
          ("dmso",  "Fc+/Fc",  71.1),
          ("dmf",   "Fc+/Fc",  69.7),     # No DMF or MeOH row below
          ("meoh",  "Fc+/Fc",  65.3)]

### Check the stored C_G against Table 1 as printed (typo guard)
@pytest.mark.parametrize("solvent, ref, c_g", TABLE1)
def test_table1(solvent, ref, c_g):
    assert thermo.c_g(thermo.get_h_ref("Warren 2010", solvent, ref)) == c_g


### Rows whose printed BDFE follows from their E & pKa: name, solvent, electrode, E, pKa, BDFE
ROWS = [("phenol",          "water", "NHE",     0.79,   10.0,  89.5),
        ("FeII(H2bim)3",    "mecn",  "Fc+/Fc",  -0.31,  17.5,  71.7),
        ("fluorene",        "dmso",  "Fc+/Fc",  -1.069, 22.6,  77.4)]

### Check the printed BDFE, given this set w/ on_set, gives back the printed pKa
### Half a printed unit of BDFE plus 0.0058 per pKa unit, over RT ln10
@pytest.mark.parametrize("name, solvent, ref, e, pka, bdfe", ROWS)
def test_rows(name, solvent, ref, e, pka, bdfe):
    h = thermo.get_h_ref("Warren 2010", solvent, ref)
    mark = (0.05 + (1.37 - RTLN10) * pka) / RTLN10
    assert thermo.pka_from_bdfe(thermo.on_set(bdfe, h), e, h) == pytest.approx(pka, abs=mark)


### Check refusals: a 2010 BDFE w/ Agarwal 2022 values, E vs H2 or a BDFE from one on this set (no dGf(H.) or E(H+/H2)), water vs SHE
def test_refuses():
    w = thermo.get_h_ref("Warren 2010", "water", "NHE")
    with pytest.raises(ValueError, match="value from"):
        thermo.pka_from_bdfe(thermo.on_set(89.5, w), 0.79, thermo.get_h_ref("Agarwal 2022", "water", "SHE"))     # Phenol
    with pytest.raises(KeyError):
        thermo.e_vs_h2_from_pka(10.0, 0.79, w)
    with pytest.raises(KeyError):
        thermo.bdfe_from_e_vs_h2(1.38, w)
    with pytest.raises(ValueError):
        thermo.get_h_ref("Warren 2010", "water", "SHE")     # Stored as printed, no conversion
