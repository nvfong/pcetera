# -*- coding: utf-8 -*-
"""
Tests against Wayner & Parker, Acc. Chem. Res. 1993, 26, 287

DMSO, potentials vs NHE in water as printed

@author: Nathan Fong
"""

import pytest
from pcetera import thermo


### Check the set holds DMSO only, w/ its constants converted from dGf(H.) 52.6 (p. 289) & E(H+/H.) -2.48 & E(H./H-) -0.55 (Table I),
### & C_G is -F E(H+/H.)
def test_table1():
    h = thermo.get_h_ref("Wayner 1993", "dmso", "NHE")
    assert set(thermo.H_REF["Wayner 1993"]) == {"dmso"}
    assert (h.h["dgf_h"], h.h["e_h2"], h.h["dg_hminus"]) == (52.6, 52.6 / thermo.F - 2.48, -thermo.F * -0.55)
    assert thermo.c_g(h) == pytest.approx(-thermo.F * -2.48, abs=1e-9)


### Check any electrode but NHE is refused
def test_refuses():
    for ref in ("Fc+/Fc", "SHE"):
        with pytest.raises(ValueError, match="are vs NHE"):
            thermo.get_h_ref("Wayner 1993", "dmso", ref)
        with pytest.raises(ValueError, match="are vs NHE"):
            thermo.RefSet("Wayner 1993", "dmso", ref)
