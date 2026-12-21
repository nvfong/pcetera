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
    assert thermo.c_hyd(W) + 2 * thermo.F * W.h["e_h2"] == pytest.approx(76.0, abs=1e-9)    # H2 -> H+ + H-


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


### SI sheet "MH MeCN": Keq of M+ + B + H2 -> MH + BH+ (atm-1) & pKa(BH+), hydricity printed in Table 2 (p. 8663) or 3 (p. 8664)
KEQ_ROWS = [("[Ni(depp)2H]+",    7.7,      8,      66.3),      # Table 2
            ("[Ni(dmpp)2H]+",    0.016,    9.4,    60.7),
            ("[Ni(depe)2H]+",    0.00052,  11.9,   55.3),
            ("[Ni(dhmpe)2H]+",   4.34,     14.13,  57.6),
            ("[Ni(dmpe)2H]+",    0.49,     18.8,   49.9),
            ("[Pt(PNP)2H]+",     790,      18.8,   54.3),      # Table 3
            ("[Pt(dmpe)2H]+",    0.0089,   23.3,   41.4),
            ("Rh(PPh2NBn2)2H",   0.05,     33.63,  28.4)]

### Check each hydricity from its Keq & pKa, labeled on this set & made from keq, unrounded
### Half a printed unit, plus 0.0086 (eq 11's 1.364 vs RT ln10 here, times pKa - log Keq at most)
@pytest.mark.parametrize("name, keq, pka, hyd", KEQ_ROWS)
def test_keq_rows(name, keq, pka, hyd):
    x = thermo.hydricity_from_keq(pka, keq, W)
    assert x == pytest.approx(hyd, abs=0.059)
    assert (x.quantity, x.h_ref, x.made_from) == ("hydricity", ("Wiedner 2016", "mecn"), "keq")


### Check the BDFE bdfe_oxidized makes from a hydricity from Keq ([Ni(dhmpe)2H]+) is made from keq too, & convert_bdfe refuses it w/ either word
def test_keq_made_from():
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    bdfe = thermo.bdfe_oxidized(thermo.hydricity_from_keq(14.13, 4.34, W), 0.0, W)
    assert bdfe.made_from == "keq"
    for word in ("pka", "e_vs_h2"):
        with pytest.raises(ValueError, match=f"value made from keq, not {word}"):
            thermo.convert_bdfe(bdfe, word, W, a)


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
    bdfe = thermo.on_set(59.9, "bdfe", W)
    assert thermo.pka_from_bdfe(bdfe, -2.03, W) == pytest.approx(38.9, abs=0.1)
    with pytest.raises(ValueError, match="value from"):
        thermo.pka_from_bdfe(bdfe, -2.03, a)
    with pytest.raises(ValueError, match="value from"):
        thermo.on_set(bdfe, "bdfe", a)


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
        thermo.convert_bdfe(thermo.on_set(59.9, "bdfe", W), W, a)
    with pytest.raises(KeyError):
        thermo.convert_bdfe(thermo.on_set(59.9, "bdfe", W), "h2", W, a)
    with pytest.raises(ValueError, match="value from"):
        thermo.convert_bdfe(thermo.on_set(58.9, "bdfe", a), "pka", W, a)


### Check a BDFE made here from pKa & E (eq 18 or the oxidized hydride) refuses "e_vs_h2", also after on_set
### & a typed BDFE, or one from a typed E vs H2, takes either word, then keeps the one it was converted with
def test_convert_made_from():
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    bdfe = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(12.53, 0.0, W), W)     # Cp2Fe+ & pyridine
    bdfe_ox = thermo.bdfe_oxidized(thermo.hydricity_from_pka(38.9, -2.03, -1.56, W), -1.16, W)     # [HCo(dppe)2]+
    for x in (bdfe, bdfe_ox, thermo.on_set(bdfe, "bdfe", W)):
        with pytest.raises(ValueError, match="made from pka"):
            thermo.convert_bdfe(x, "e_vs_h2", W, a)
    assert bdfe == pytest.approx(70.69, abs=0.005)
    assert thermo.convert_bdfe(bdfe, "pka", W, a) == pytest.approx(69.74, abs=0.005)
    assert thermo.convert_bdfe(bdfe_ox, "pka", W, a) == pytest.approx(bdfe_ox + thermo.c_g(a) - thermo.c_g(W), abs=1e-9)

    for x in (59.9, thermo.on_set(59.9, "bdfe", W), thermo.bdfe_from_e_vs_h2(0.30, W)):
        assert thermo.convert_bdfe(x, "pka", W, a) == pytest.approx(x + thermo.c_g(a) - thermo.c_g(W), abs=1e-9)
        y = thermo.convert_bdfe(x, "e_vs_h2", W, a)
        assert y == pytest.approx(x + 0.2, abs=1e-9)
        with pytest.raises(ValueError, match="made from e_vs_h2"):
            thermo.convert_bdfe(y, "pka", a, W)


### Check HCo(dppe)2 & [HCo(dppe)2]+ (Scheme 15) through a RefSet: same numbers & labels as w/ W
def test_refset():
    w = thermo.RefSet("Wiedner 2016", "mecn", "Fc+/Fc")
    hyd, hyd_w = w.hydricity_from_pka(38.9, -2.03, -1.56), thermo.hydricity_from_pka(38.9, -2.03, -1.56, W)
    bdfe_co2, bdfe_co2_w = w.bdfe_oxidized(hyd, -1.16), thermo.bdfe_oxidized(hyd_w, -1.16, W)
    pka_co2 = w.pka_from_bdfe(bdfe_co2, -1.56)
    assert (hyd, bdfe_co2, pka_co2) == (hyd_w, bdfe_co2_w, thermo.pka_from_bdfe(bdfe_co2_w, -1.56, W))
    assert (hyd.h_ref, hyd.made_from, bdfe_co2.h_ref, bdfe_co2.made_from) == (hyd_w.h_ref, hyd_w.made_from, bdfe_co2_w.h_ref, bdfe_co2_w.made_from)
    assert (hyd, bdfe_co2, pka_co2) == pytest.approx((49.9, 50.7, 24.2), abs=0.1)
    assert (w.c_g(), w.c_hyd()) == (thermo.c_g(W), thermo.c_hyd(W))


### Check HCo(dppe)2 & [HCo(dppe)2]+ (Scheme 15) on the caller's own set w/ this set's constants: the stored set's numbers, labeled w/ its own name
def test_refset_own():
    w = thermo.RefSet("Wiedner 2016", "mecn", "Fc+/Fc")
    m = thermo.RefSet("my mecn", "mecn", "Fc+/Fc", **{k: v for k, v in thermo.H_REF["Wiedner 2016"]["mecn"].items() if k != "ref"})
    hyd, hyd_m = w.hydricity_from_pka(38.9, -2.03, -1.56), m.hydricity_from_pka(38.9, -2.03, -1.56)
    bdfe_co2, bdfe_co2_m = w.bdfe_oxidized(hyd, -1.16), m.bdfe_oxidized(hyd_m, -1.16)
    pka_co2, pka_co2_m = w.pka_from_bdfe(bdfe_co2, -1.56), m.pka_from_bdfe(bdfe_co2_m, -1.56)
    assert (hyd_m, bdfe_co2_m, pka_co2_m) == (hyd, bdfe_co2, pka_co2)
    assert (hyd, bdfe_co2, pka_co2) == pytest.approx((49.881842, 50.632078, 24.193956), abs=5e-7)
    assert m.bdfe_from_e_vs_h2(m.e_vs_h2_from_pka(38.9, -2.03)) == w.bdfe_from_e_vs_h2(w.e_vs_h2_from_pka(38.9, -2.03))
    assert m.convert_bdfe(bdfe_co2_m, "pka", m) == w.convert_bdfe(bdfe_co2, "pka", w)
    assert (m.c_g(), m.c_hyd()) == (w.c_g(), w.c_hyd())
    assert (hyd_m.h_ref, bdfe_co2_m.h_ref, pka_co2_m.h_ref) == (("my mecn", "mecn"),) * 3


### Check the caller's own set w/ C_G 53.6 & H. + e- -> H- 26.0 (Table 1) gives C_hyd 79.6 & the numbers of HCo(dppe)2 above as this set does
### & refuses E vs H2 (no dGf(H.) or E(H+/H2)), as Warren 2010 does
def test_refset_own_c_g():
    w = thermo.RefSet("Wiedner 2016", "mecn", "Fc+/Fc")
    m = thermo.RefSet("my mecn", "mecn", "Fc+/Fc", c_g=53.6, dg_hminus=26.0)
    assert m.c_hyd() == pytest.approx(79.6, abs=1e-9)
    hyd, hyd_w = m.hydricity_from_pka(38.9, -2.03, -1.56), w.hydricity_from_pka(38.9, -2.03, -1.56)
    bdfe_co2, bdfe_co2_w = m.bdfe_oxidized(hyd, -1.16), w.bdfe_oxidized(hyd_w, -1.16)
    pka_co2, pka_co2_w = m.pka_from_bdfe(bdfe_co2, -1.56), w.pka_from_bdfe(bdfe_co2_w, -1.56)
    assert (hyd, bdfe_co2, pka_co2) == pytest.approx((hyd_w, bdfe_co2_w, pka_co2_w), abs=1e-9)
    with pytest.raises(KeyError):
        m.e_vs_h2_from_pka(38.9, -2.03)
    with pytest.raises(KeyError):
        m.bdfe_from_e_vs_h2(0.30)
    with pytest.raises(KeyError):
        m.convert_bdfe(m.on_set(59.9, "bdfe"), "e_vs_h2", m)


### Check a RefSet on this set & one on Agarwal 2022 used in turn (HCo(dppe)2, [HPt(EtXantphos)2]+): each gives its own set's numbers
### & a result from one is refused by the other, then convert_bdfe from this set to Agarwal 2022 & its refusals
def test_refset_side_by_side():
    w = thermo.RefSet("Wiedner 2016", "mecn", "Fc+/Fc")
    a = thermo.RefSet("Agarwal 2022", "mecn", "Fc+/Fc")
    a_h = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    for pka, e_red in [(38.9, -2.03), (28.3, -0.97)]:
        bdfe_w = w.bdfe_from_e_vs_h2(w.e_vs_h2_from_pka(pka, e_red))
        bdfe_a = a.bdfe_from_e_vs_h2(a.e_vs_h2_from_pka(pka, e_red))
        assert bdfe_w == thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(pka, e_red, W), W)
        assert bdfe_a == thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(pka, e_red, a_h), a_h)
        x, x_h = w.convert_bdfe(bdfe_w, "pka", a), thermo.convert_bdfe(bdfe_w, "pka", W, a_h)
        assert x == x_h == pytest.approx(bdfe_a, abs=1e-9) and (x.h_ref, x.made_from) == (x_h.h_ref, x_h.made_from)
        with pytest.raises(ValueError, match="value from"):
            a.pka_from_bdfe(bdfe_w, e_red)
        with pytest.raises(ValueError, match="value from"):
            w.bdfe_from_e_vs_h2(a.e_vs_h2_from_pka(pka, e_red))

    with pytest.raises(ValueError, match="made from pka"):
        w.convert_bdfe(bdfe_w, "e_vs_h2", a)
    with pytest.raises(TypeError):
        w.convert_bdfe(w.on_set(59.9, "bdfe"), a)
    with pytest.raises(KeyError):
        w.convert_bdfe(w.on_set(59.9, "bdfe"), "h2", a)
    with pytest.raises(ValueError, match="value from"):
        w.convert_bdfe(a.on_set(58.9, "bdfe"), "pka", a)
    with pytest.raises(ValueError, match="value from"):
        a.on_set(w.on_set(59.9, "bdfe"), "bdfe")
    with pytest.raises(ValueError, match="value from"):
        a.bdfe_oxidized(w.hydricity_from_pka(38.9, -2.03, -1.56), -1.16)


### Check HCo(dppe)2's hydricity (Scheme 15) is refused as a BDFE by convert_bdfe & pka_from_bdfe, & its BDFE as a hydricity
def test_quantity_refused():
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    hyd = thermo.hydricity_from_pka(38.9, -2.03, -1.56, W)
    bdfe = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(38.9, -2.03, W), W)
    with pytest.raises(ValueError, match="value is hydricity"):
        thermo.convert_bdfe(hyd, "pka", W, a)
    with pytest.raises(ValueError, match="value is hydricity"):
        thermo.pka_from_bdfe(hyd, -2.03, W)
    with pytest.raises(ValueError, match="value is bdfe"):
        thermo.bdfe_oxidized(bdfe, -1.16, W)


### Check a pKa & E typed on Agarwal 2022 give this set's number, a pKa from 59.9 & -2.03 stays on the set it was made on,
### & on_set keeps a label & refuses a BDFE as a hydricity (HCo(dppe)2 numbers)
def test_typed_pka_and_potential():
    w = thermo.RefSet("Wiedner 2016", "mecn", "Fc+/Fc")
    a = thermo.RefSet("Agarwal 2022", "mecn", "Fc+/Fc")
    assert w.e_vs_h2_from_pka(a.on_set(38.9, "pka"), a.on_set(-2.03, "potential")) == w.e_vs_h2_from_pka(38.9, -2.03)
    pka_a, pka_w = a.pka_from_bdfe(59.9, -2.03), w.pka_from_bdfe(59.9, -2.03)
    assert (pka_a, pka_w) == pytest.approx((39.63, 38.93), abs=0.005)
    with pytest.raises(ValueError, match="value from"):
        w.e_vs_h2_from_pka(pka_a, -2.03)
    with pytest.raises(ValueError, match="value from"):
        a.e_vs_h2_from_pka(pka_w, -2.03)
    with pytest.raises(ValueError, match="value from"):
        w.on_set(pka_a, "pka")
    assert a.on_set(pka_a, "pka").h_ref == ("Agarwal 2022", "mecn")
    with pytest.raises(ValueError, match="value is bdfe"):
        w.on_set(w.on_set(59.9, "bdfe"), "hydricity")
