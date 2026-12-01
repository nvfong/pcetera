# -*- coding: utf-8 -*-
"""
Tests against Wiedner et al., Chem. Rev. 2016, 116, 8655

MeCN, potentials vs Fc+/Fc, all on the Wiedner 2016 set (incl. its C_G of 53.6 for BDFEs)
Tolerance 0.1 kcal/mol & 0.1 pKa units (half a printed unit, plus half for rows built on a rounded result)

@author: Nathan Fong
"""

import pytest
from pcetera import thermo

W = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")


### Check the Table 1 values that aren't stored (stored: 3.6, 103.6, 26.0)
def test_table1():
    assert thermo.c_g(W) == pytest.approx(53.6, abs=1e-9)                                   # H+ + e- -> H.
    assert thermo.c_hyd(W) == pytest.approx(79.6, abs=1e-9)                                 # H+ + 2e- -> H-
    assert thermo.c_hyd(W) + 2 * thermo.F * W["e_h2"] == pytest.approx(76.0, abs=1e-9)      # H2 -> H+ + H-


### Check [HPt(EtXantphos)2]+ & the PtIII hydride (Schemes 10 & 11)
def test_pt_hydride():
    e_pt2_pt1, e_pt1_pt0, pka = -0.81, -0.97, 28.3
    hyd = thermo.hydricity_from_pka(pka, e_pt1_pt0, e_pt2_pt1, W)
    assert hyd == pytest.approx(77.2, abs=0.1)
    assert thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(pka, e_pt1_pt0, W), W) == pytest.approx(69.8, abs=0.1)

    ### PtIII hydride, E(HPtIII/HPtII) = +0.23
    bdfe_pt3 = thermo.bdfe_oxidized(hyd, 0.23, W)
    assert bdfe_pt3 == pytest.approx(45.9, abs=0.1)
    assert thermo.pka_from_bdfe(bdfe_pt3, e_pt2_pt1, W) == pytest.approx(8.0, abs=0.1)


### Check HCo(dppe)2 & [HCo(dppe)2]+ (Scheme 15)
def test_co_hydride():
    e_co1_co0, e_co0_com1, e_co2_co1, pka = -1.56, -2.03, -0.70, 38.9
    hyd = thermo.hydricity_from_pka(pka, e_co0_com1, e_co1_co0, W)
    assert hyd == pytest.approx(49.9, abs=0.1)
    assert thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(pka, e_co0_com1, W), W) == pytest.approx(59.9, abs=0.1)

    ### [HCo]+, E(HCoII/HCoI) = -1.16, loses H- to CoII
    bdfe_co2 = thermo.bdfe_oxidized(hyd, -1.16, W)
    pka_co2 = thermo.pka_from_bdfe(bdfe_co2, e_co1_co0, W)
    assert bdfe_co2 == pytest.approx(50.7, abs=0.1)
    assert pka_co2 == pytest.approx(24.2, abs=0.1)
    assert thermo.hydricity_from_pka(pka_co2, e_co1_co0, e_co2_co1, W) == pytest.approx(60.5, abs=0.1)


### Check results on this set are refused w/ Agarwal 2022 values (HCo(dppe)2 numbers)
def test_refused_by_agarwal():
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    e_co1_co0, e_co0_com1, pka = -1.56, -2.03, 38.9
    e_vs_h2 = thermo.e_vs_h2_from_pka(pka, e_co0_com1, W)
    hyd = thermo.hydricity_from_pka(pka, e_co0_com1, e_co1_co0, W)
    with pytest.raises(ValueError, match="value from"):
        thermo.bdfe_from_e_vs_h2(e_vs_h2, a)
    with pytest.raises(ValueError, match="value from"):
        thermo.pka_from_bdfe(thermo.bdfe_from_e_vs_h2(e_vs_h2, W), e_co0_com1, a)
    with pytest.raises(ValueError, match="value from"):
        thermo.pka_from_bdfe(thermo.bdfe_oxidized(hyd, -1.16, W), e_co1_co0, a)
    with pytest.raises(ValueError, match="value from"):
        thermo.bdfe_oxidized(hyd, -1.16, a)


### Check the printed BDFE of HCo(dppe)2 (59.9, Scheme 15) given this set w/ on_set
def test_on_set():
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    bdfe = thermo.on_set(59.9, W)
    assert thermo.pka_from_bdfe(bdfe, -2.03, W) == pytest.approx(38.9, abs=0.1)
    with pytest.raises(ValueError, match="value from"):
        thermo.pka_from_bdfe(bdfe, -2.03, a)
    with pytest.raises(ValueError, match="value from"):
        thermo.on_set(bdfe, a)


### Check BDFEs converted to Agarwal 2022 & back, from pKa & E (HCo(dppe)2, [HPt(EtXantphos)2]+) or from E vs H2
def test_convert():
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    for pka, e_red in [(38.9, -2.03), (28.3, -0.97)]:
        bdfe_w = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(pka, e_red, W), W)
        bdfe_a = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(pka, e_red, a), a)
        assert thermo.convert_bdfe(bdfe_w, "pka", W, a) == pytest.approx(bdfe_a, abs=1e-9)
        assert thermo.convert_bdfe(bdfe_a, "pka", a, W) == pytest.approx(bdfe_w, abs=1e-9)

    bdfe_w = thermo.bdfe_from_e_vs_h2(0.30, W)
    bdfe_a = thermo.bdfe_from_e_vs_h2(0.30, a)
    assert (bdfe_w, bdfe_a) == pytest.approx((58.718, 58.918), abs=1e-3)
    x = thermo.convert_bdfe(bdfe_w, "e_vs_h2", W, a)
    assert x == pytest.approx(bdfe_a, abs=1e-9) and x.h_ref == ("Agarwal 2022", "mecn")
    assert thermo.convert_bdfe(bdfe_a, "e_vs_h2", a, W) == pytest.approx(bdfe_w, abs=1e-9)


### Check refusals: no word for how the BDFE was made, a word it doesn't know, a BDFE on Agarwal 2022 given as this set
def test_convert_refuses():
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    with pytest.raises(TypeError):
        thermo.convert_bdfe(thermo.on_set(59.9, W), W, a)
    with pytest.raises(KeyError):
        thermo.convert_bdfe(thermo.on_set(59.9, W), "h2", W, a)
    with pytest.raises(ValueError, match="value from"):
        thermo.convert_bdfe(thermo.on_set(58.9, a), "pka", W, a)


### Check a BDFE made here from pKa & E (eq 18 or the oxidized hydride) refuses "e_vs_h2", also after on_set
### & a typed BDFE, or one from a typed E vs H2, takes either word, then keeps the one it was converted with
def test_convert_made_from():
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    bdfe = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(12.53, 0.0, W), W)     # Cp2Fe+ & pyridine
    bdfe_ox = thermo.bdfe_oxidized(thermo.hydricity_from_pka(38.9, -2.03, -1.56, W), -1.16, W)     # [HCo(dppe)2]+
    for x in (bdfe, bdfe_ox, thermo.on_set(bdfe, W)):
        with pytest.raises(ValueError, match="made from pka"):
            thermo.convert_bdfe(x, "e_vs_h2", W, a)
    assert bdfe == pytest.approx(70.69, abs=0.005)
    assert thermo.convert_bdfe(bdfe, "pka", W, a) == pytest.approx(69.74, abs=0.005)
    assert thermo.convert_bdfe(bdfe_ox, "pka", W, a) == pytest.approx(bdfe_ox + thermo.c_g(a) - thermo.c_g(W), abs=1e-9)

    for x in (59.9, thermo.on_set(59.9, W), thermo.bdfe_from_e_vs_h2(0.30, W)):
        assert thermo.convert_bdfe(x, "pka", W, a) == pytest.approx(x + thermo.c_g(a) - thermo.c_g(W), abs=1e-9)
        y = thermo.convert_bdfe(x, "e_vs_h2", W, a)
        assert y == pytest.approx(x + 0.2, abs=1e-9)
        with pytest.raises(ValueError, match="made from e_vs_h2"):
            thermo.convert_bdfe(y, "pka", a, W)
