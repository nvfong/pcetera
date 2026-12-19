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
    tol = (0.05 + (1.37 - RTLN10) * pka) / RTLN10
    assert thermo.pka_from_bdfe(thermo.on_set(bdfe, "bdfe", h), e, h) == pytest.approx(pka, abs=tol)


### Check refusals: a 2010 BDFE w/ Agarwal 2022 values, E vs H2 or a BDFE from one on this set (no dGf(H.) or E(H+/H2)), water vs SHE
def test_refuses():
    w = thermo.get_h_ref("Warren 2010", "water", "NHE")
    with pytest.raises(ValueError, match="value from"):
        thermo.pka_from_bdfe(thermo.on_set(89.5, "bdfe", w), 0.79, thermo.get_h_ref("Agarwal 2022", "water", "SHE"))     # Phenol
    with pytest.raises(KeyError):
        thermo.e_vs_h2_from_pka(10.0, 0.79, w)
    with pytest.raises(KeyError):
        thermo.bdfe_from_e_vs_h2(1.38, w)
    with pytest.raises(ValueError):
        thermo.get_h_ref("Warren 2010", "water", "SHE")     # Stored as printed, no conversion


### Rows w/ the same E & pKa in Agarwal 2022: name, solvent, pKa, BDFE 2010, BDFE 2022, Agarwal 2022 eq used
### Eq 18 goes through E vs H2, eq 10 is 1.37 pKa + 23.06 E + C_G w/ C_G = 68 in DMSO
CONVERTED = [("phenol",                 "water", 10.0,  89.5,  84.7,  18),
             ("4-methoxyphenol",        "water", 10.1,  83.9,  79.0,  18),
             ("4-nitrophenol",          "water",  7.1,  95.5,  90.6,  18),
             ("hydroxylamine",          "water", 13.7,  78.4,  73.6,  18),
             ("4-cyanophenol",          "water",  7.9,  94.3,  89.4,  18),
             ("hexamethylbenzene",      "mecn",   2.0,  83.2,  81.0,  18),     # E & pKa of the radical cation
             ("AcrH2",                  "mecn",   0.8,  67.0,  64.7,  18),     # E & pKa of the radical cation
             ("FeII(H2bim)3",           "mecn",  17.5,  71.7,  69.4,  18),
             ("(Py5)MnII(OH2)",         "mecn",  13.0,  77.0,  74.7,  18),
             ("(dipic)RuII(tpyCO2H)",   "mecn",  18.5,  81.3,  79.0,  18),
             ("indene",                 "dmso",  20.1,  76.7,  73.6,  10),
             ("fluorene",               "dmso",  22.6,  77.4,  74.3,  10),
             ("9,10-dihydroanthracene", "dmso",  30.1,  76.0,  72.9,  10),
             ("xanthene",               "dmso",  30.0,  73.3,  70.2,  10),
             ("PhNHNPh2",               "dmso",  24.5,  78.9,  75.8,  10),
             ("[(LD)FeIIOH]2-",         "dmso",  25.0,  64.1,  60.9,  18)]

### Check the 2010 BDFE converted to Agarwal 2022 gives the 2022 BDFE, marked w/ Agarwal 2022
### Half a printed unit for each BDFE, plus 1.37 - 23.06 x 0.0592 per pKa unit (eq 18) or 0.05 (eq 10's C_G 68 vs 68.05 from Table 1)
@pytest.mark.parametrize("name, solvent, pka, bdfe_2010, bdfe_2022, eq", CONVERTED)
def test_convert(name, solvent, pka, bdfe_2010, bdfe_2022, eq):
    w = thermo.get_h_ref("Warren 2010", solvent, "NHE" if solvent == "water" else "Fc+/Fc")
    a = thermo.get_h_ref("Agarwal 2022", solvent, "SHE" if solvent == "water" else "Fc+/Fc")
    tol = 0.10 + (0.05 if eq == 10 else (1.37 - 23.06 * 0.0592) * pka)
    x = thermo.convert_bdfe(thermo.on_set(bdfe_2010, "bdfe", w), "pka", w, a)
    assert x == pytest.approx(bdfe_2022, abs=tol)
    assert x.h_ref == ("Agarwal 2022", solvent)


### Check refusals: from E vs H2 (no dGf(H.) on this set), to another solvent, a 2022 BDFE given as 2010
def test_convert_refuses():
    w = thermo.get_h_ref("Warren 2010", "mecn", "Fc+/Fc")
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    with pytest.raises(KeyError):
        thermo.convert_bdfe(71.7, "e_vs_h2", w, a)     # FeII(H2bim)3
    with pytest.raises(ValueError, match="h_from is in"):
        thermo.convert_bdfe(77.4, "pka", thermo.get_h_ref("Warren 2010", "dmso", "Fc+/Fc"), a)     # Fluorene in DMSO
    with pytest.raises(ValueError, match="value from"):
        thermo.convert_bdfe(thermo.on_set(69.4, "bdfe", a), "pka", w, a)


### Check phenol's printed BDFE (89.5) through a RefSet, back to its pKa & converted to Agarwal 2022: same numbers & labels as w/ h
### Then refusals: E vs H2 or a BDFE from one (no dGf(H.)), a 2022 BDFE given as 2010, another solvent, water vs SHE
def test_refset():
    h = thermo.get_h_ref("Warren 2010", "water", "NHE")
    a_h = thermo.get_h_ref("Agarwal 2022", "water", "SHE")
    r = thermo.RefSet("Warren 2010", "water", "NHE")
    a = thermo.RefSet("Agarwal 2022", "water", "SHE")
    bdfe, bdfe_h = r.on_set(89.5, "bdfe"), thermo.on_set(89.5, "bdfe", h)
    assert bdfe == bdfe_h and (bdfe.h_ref, bdfe.made_from) == (bdfe_h.h_ref, bdfe_h.made_from)
    pka = r.pka_from_bdfe(bdfe, 0.79)
    assert pka == thermo.pka_from_bdfe(bdfe_h, 0.79, h) == pytest.approx(10.0, abs=(0.05 + (1.37 - RTLN10) * 10.0) / RTLN10)
    x, x_h = r.convert_bdfe(bdfe, "pka", a), thermo.convert_bdfe(bdfe_h, "pka", h, a_h)
    assert x == x_h and (x.h_ref, x.made_from) == (x_h.h_ref, x_h.made_from)
    assert x == pytest.approx(84.7, abs=0.10 + (1.37 - 23.06 * 0.0592) * 10.0)
    assert r.c_g() == thermo.c_g(h)

    with pytest.raises(KeyError):
        r.e_vs_h2_from_pka(10.0, 0.79)
    with pytest.raises(KeyError):
        r.bdfe_from_e_vs_h2(1.38)
    with pytest.raises(KeyError):
        r.convert_bdfe(89.5, "e_vs_h2", a)
    with pytest.raises(ValueError, match="value from"):
        r.pka_from_bdfe(a.on_set(84.7, "bdfe"), 0.79)
    with pytest.raises(ValueError, match="h_from is in"):
        thermo.RefSet("Warren 2010", "dmso", "Fc+/Fc").convert_bdfe(77.4, "pka", thermo.RefSet("Agarwal 2022", "mecn", "Fc+/Fc"))   # Fluorene in DMSO
    with pytest.raises(ValueError):
        thermo.RefSet("Warren 2010", "water", "SHE")


### Check phenol's printed BDFE (89.5) on the caller's own set w/ this set's C_G: the stored set's numbers, labeled w/ its own name
def test_refset_own():
    r = thermo.RefSet("Warren 2010", "water", "NHE")
    m = thermo.RefSet("my water", "water", "NHE", **{k: v for k, v in thermo.H_REF["Warren 2010"]["water"].items() if k != "ref"})
    bdfe, bdfe_m = r.on_set(89.5, "bdfe"), m.on_set(89.5, "bdfe")
    pka, pka_m = r.pka_from_bdfe(bdfe, 0.79), m.pka_from_bdfe(bdfe_m, 0.79)
    assert pka_m == pka == pytest.approx(10.029098, abs=5e-7)
    assert m.convert_bdfe(bdfe_m, "pka", m) == r.convert_bdfe(bdfe, "pka", r)
    assert m.c_g() == r.c_g()
    assert (bdfe_m.h_ref, pka_m.h_ref) == (("my water", "water"),) * 2
    with pytest.raises(ValueError, match="value from my water"):
        r.pka_from_bdfe(bdfe_m, 0.79)


### Check phenol's printed BDFE (89.5) gives a pKa labeled w/ this set, & its E (0.79 vs NHE) typed here is refused by Agarwal 2022 (SHE)
def test_pka_labeled():
    h = thermo.get_h_ref("Warren 2010", "water", "NHE")
    pka = thermo.pka_from_bdfe(thermo.on_set(89.5, "bdfe", h), 0.79, h)
    assert pka == pytest.approx(10.029098, abs=5e-7)
    assert (pka.quantity, pka.h_ref) == ("pka", ("Warren 2010", "water"))
    with pytest.raises(ValueError, match="value vs NHE"):
        thermo.e_vs_h2_from_pka(10.0, thermo.on_set(0.79, "potential", h), thermo.get_h_ref("Agarwal 2022", "water", "SHE"))


### Check phenol's printed BDFE (89.5) converted to Agarwal 2022 & back comes back, NHE & SHE one scale both ways
def test_convert_back():
    w = thermo.get_h_ref("Warren 2010", "water", "NHE")
    a = thermo.get_h_ref("Agarwal 2022", "water", "SHE")
    x = thermo.convert_bdfe(thermo.convert_bdfe(thermo.on_set(89.5, "bdfe", w), "pka", w, a), "pka", a, w)
    assert x == pytest.approx(89.5, abs=1e-9) and x.h_ref == ("Warren 2010", "water")
