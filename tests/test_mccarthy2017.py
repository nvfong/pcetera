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
