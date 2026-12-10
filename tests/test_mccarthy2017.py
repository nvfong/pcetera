# -*- coding: utf-8 -*-
"""
Tests against McCarthy & Dempsey, Inorg. Chem. 2017, 56, 1225

MoCp2(S2C2(H)-4-pyridinyl) (1) in MeCN, potentials vs Fc+/Fc

@author: Nathan Fong
"""

### Python modules to import
import pytest
from pcetera import thermo


### p. 1227 & Scheme 3: E([1]+/1) = -0.20 (no acid), E([1(H)]2+/[1(H)]+) = 0.01 (upper line of Figure 2), pKa([1(H)]+) = 15.2 (ref 28)
### pKa([1(H)]2+) printed as 11.7, tolerance half a unit of 11.7 & of each potential (0.005 V = 0.085 pKa units)
def test_p1227_pka():
    assert thermo.pka_oxidized(15.2, -0.20, 0.01) == pytest.approx(11.7, abs=0.22)


### p. 1227 & Figure 2: potential of 1 against the pKa of the added acid, the acid & its base in equal amounts (eq 12 w/o its last term)
### 0.01 at the strongest acid (6.1, p. 1227), -0.20 where the axis ends (22), near (RT ln10/F) log 2 from -0.20 at 15.2 & from 0.01 at pKa([1(H)]2+)
def test_p1227_potential():
    pka_ox = thermo.pka_oxidized(15.2, -0.20, 0.01)
    for pka_acid, e in [(6.1, 0.0099999), (22, -0.2), (15.2, -0.1821985), (pka_ox, -0.0078015)]:
        assert thermo.e_at_ph(0.01, 15.2, pka_ox, pka_acid) == pytest.approx(e, abs=1e-6)
