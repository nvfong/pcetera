# -*- coding: utf-8 -*-
"""
Tests against Agarwal et al., Chem. Rev. 2022, 122, 1-49

Values kept as printed (strings), tolerances can follow the printed digits.
The source rounded its coefficients (0.0592 V per pKa unit, 23.06). Not done here which
makes D = 0.0592 - RT ln10/F = 0.0000407 V per pKa unit on top of the rounding.

@author: Nathan Fong
"""

import math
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
    assert (h.h["dgf_h"], h.h["e_h2"]) == (float(dgf_h), float(e_h2))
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


### Table 1 solvents w/ dGf(H.) only (no E(H+/H2) or C_G), all vs Fc+/Fc: solvent, dGf(H.)
DGF_H_ONLY = [("benzene", "52.1"), ("ccl4", "51.9"), ("hexane", "51.7")]

### Rows in those solvents (Tables 5 & 6), BDFE cited & E vs H2 from it by eq 18: name, solvent, E vs H2, BDFE
### Two rows in each solvent, so one solvent's dGf(H.) under another's name is 0.2 or 0.4 off
DGF_H_ROWS = [("2,4,6-tBu3-phenol",  "benzene", "1.014", "75.5"),    # Table 6
              ("2,4,6-tBu3-phenol",  "ccl4",    "1.014", "75.3"),
              ("TEMPOH",             "benzene", "0.508", "63.8"),    # Table 5
              ("TEMPOH",             "hexane",  "0.508", "63.4"),
              ("4-oxo-TEMPOH",       "hexane",  "0.542", "64.2"),    # Table 5 footnote h, recommended over 0.412 & 61.2
              ("4-oxo-TEMPOH",       "ccl4",    "0.594", "65.6")]

### Check each BDFE from its E vs H2, labeled on its solvent
### Half a printed unit of the BDFE, plus F x half a printed unit of E vs H2
@pytest.mark.parametrize("name, solvent, e_vs_h2, bdfe", DGF_H_ROWS)
def test_dgf_h_rows(name, solvent, e_vs_h2, bdfe):
    x = thermo.bdfe_from_e_vs_h2(float(e_vs_h2), thermo.get_h_ref("Agarwal 2022", solvent, "Fc+/Fc"))
    assert x == pytest.approx(float(bdfe), abs=0.5 * _unit(bdfe) + thermo.F * 0.5 * _unit(e_vs_h2))
    assert (x.quantity, x.h_ref) == ("bdfe", ("Agarwal 2022", solvent))


### Check Agarwal 2022 stores these & TABLE1's solvents only, each of these w/ dGf(H.) only as printed, on Fc+/Fc (SHE refused)
### & a BDFE made on one is refused by the other two & by MeCN, & convert_bdfe from it to another of the three is refused
def test_dgf_h_only():
    assert set(thermo.H_REF["Agarwal 2022"]) == {x[0] for x in TABLE1 + DGF_H_ONLY}
    sets = {x[0]: thermo.get_h_ref("Agarwal 2022", x[0], "Fc+/Fc") for x in DGF_H_ONLY}
    for solvent, dgf_h in DGF_H_ONLY:
        h = sets[solvent]
        assert dict(h.h) == {"set": "Agarwal 2022", "solvent": solvent, "ref": "Fc+/Fc", "dgf_h": float(dgf_h)}
        with pytest.raises(ValueError, match="are vs Fc"):
            thermo.get_h_ref("Agarwal 2022", solvent, "SHE")
        bdfe = h.bdfe_from_e_vs_h2(0.508)
        for other in [sets[x] for x in sets if x != solvent] + [MECN]:
            with pytest.raises(ValueError, match=f"in {solvent}, h is"):
                other.on_set(bdfe, "bdfe")
            with pytest.raises(ValueError, match=f"in {solvent}, h is"):
                other.pka_from_bdfe(bdfe, 0.0)
        for other in [sets[x] for x in sets if x != solvent]:
            with pytest.raises(ValueError, match=f"h_from is in {solvent}"):
                h.convert_bdfe(bdfe, "e_vs_h2", other)


### Check each raises KeyError (no E(H+/H2)) for every call needing E(H+/H2) or C_G, also convert_bdfe w/ pka from or to the caller's own set
### Then convert_bdfe w/ e_vs_h2 from that own set moves the BDFE by the two dGf(H.), labeled here
def test_dgf_h_only_raises():
    for solvent, dgf_h in DGF_H_ONLY:
        h = thermo.get_h_ref("Agarwal 2022", solvent, "Fc+/Fc")
        own = thermo.RefSet("made up", solvent, "Fc+/Fc", dgf_h=52.4, e_h2=-0.1)
        for call in [lambda: h.c_g(), lambda: h.c_hyd(), lambda: h.e_vs_h2_from_pka(10.0, 0.0), lambda: h.pka_from_bdfe(70.0, 0.0),
                     lambda: h.hydricity_from_pka(10.0, 0.0, 0.0), lambda: h.bdfe_oxidized(50.0, 0.0),
                     lambda: h.convert_bdfe(70.0, "pka", own), lambda: own.convert_bdfe(70.0, "pka", h)]:
            with pytest.raises(KeyError, match="e_h2"):
                call()
        x = own.convert_bdfe(70.0, "e_vs_h2", h)
        assert x == pytest.approx(70.0 - 52.4 + float(dgf_h), abs=1e-9) and x.h_ref == ("Agarwal 2022", solvent)


### Check the caller's own set w/ dGf(H.) only gives each BDFE above, & TEMPOH's in MeCN, as the stored set w/ that dGf(H.) does,
### labeled w/ its own name, & raises KeyError (no E(H+/H2)) in MeCN too; dGf(H.) w/ the hydride value & nothing else is refused
def test_refset_own_dgf_h():
    for name, solvent, e_vs_h2, bdfe in DGF_H_ROWS + [("TEMPOH", "mecn", "0.60", "66")]:
        h = thermo.get_h_ref("Agarwal 2022", solvent, "Fc+/Fc")
        own = thermo.RefSet("my " + solvent, solvent, "Fc+/Fc", dgf_h=h.h["dgf_h"])
        x = own.bdfe_from_e_vs_h2(float(e_vs_h2))
        assert x == h.bdfe_from_e_vs_h2(float(e_vs_h2)) and (x.quantity, x.h_ref) == ("bdfe", ("my " + solvent, solvent))
        for call in [lambda: own.c_g(), lambda: own.c_hyd(), lambda: own.e_vs_h2_from_pka(10.0, 0.0), lambda: own.pka_from_bdfe(70.0, 0.0),
                     lambda: own.hydricity_from_pka(10.0, 0.0, 0.0), lambda: own.bdfe_oxidized(50.0, 0.0),
                     lambda: own.convert_bdfe(70.0, "pka", h), lambda: h.convert_bdfe(70.0, "pka", own)]:
            with pytest.raises(KeyError, match="e_h2"):
                call()
    with pytest.raises(ValueError, match="dg_hminus, dgf_h given, need .*, or dgf_h alone$"):
        thermo.RefSet("my benzene", "benzene", "Fc+/Fc", dgf_h=52.1, dg_hminus=26.0)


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
    with pytest.raises(KeyError):
        thermo.get_h_ref("Agarwal 2022", "made up", "SHE")
    with pytest.raises(KeyError):
        thermo.get_h_ref("made up", "mecn", "Fc+/Fc")
    with pytest.raises(KeyError):
        thermo.c_hyd(MECN)
    dmso_e_vs_h2 = thermo.e_vs_h2_from_pka(17.8, -0.674, thermo.get_h_ref("Agarwal 2022", "dmso", "Fc+/Fc"))   # 2,4,6-tBu3-phenol
    with pytest.raises(ValueError):
        thermo.bdfe_from_e_vs_h2(dmso_e_vs_h2, MECN)


### Table 22, MeCN (V vs Fc+/Fc): oxidant or reductant, E, base or acid, pKa of baseH+ or acid, E vs H2, BDFE_eff
TABLE22 = [("N(4-MeO-C6H4)3.+",             "0.16",  "pyridine",            "12.53", "0.93",  "73.4"),
           ("N(4-MeO-C6H4)3.+",             "0.16",  "2,6-Me2-pyridine",    "14.13", "1.02",  "75.6"),
           ("N(4-MeO-C6H4)3.+",             "0.16",  "4-NH2-pyridine",      "17.62", "1.23",  "80.4"),
           ("N(4-MeO-C6H4)3.+",             "0.16",  "acetate",             "23.51", "1.58",  "88.4"),
           ("N(4-Me-C6H4)3.+",              "0.38",  "pyridine",            "12.53", "1.15",  "78.5"),
           ("N(4-Me-C6H4)3.+",              "0.38",  "2,6-Me2-pyridine",    "14.13", "1.24",  "80.7"),
           ("N(4-Br-C6H4)3.+",              "0.67",  "pyridine",            "12.53", "1.44",  "85.2"),
           ("N(4-Br-C6H4)3.+",              "0.67",  "2,6-Me2-pyridine",    "14.13", "1.53",  "87.4"),
           ("N(2,4-Br2-C6H4)3.+",           "1.14",  "pyridine",            "12.53", "1.91",  "96.0"),
           ("Cp2Fe+",                       "0",     "pyridine",            "12.53", "0.770", "69.8"),
           ("Cp2Fe+",                       "0",     "2,6-Me2-pyridine",    "14.13", "0.864", "71.9"),
           ("[Fe(bpy)3]3+",                 "0.70",  "pyridine",            "12.53", "1.47",  "85.9"),
           ("[Fe(bpy)3]3+",                 "0.70",  "2,6-Me2-pyridine",    "14.13", "1.56",  "88.1"),
           ("*IrIII(dF(CF3)ppy)2(dtbbpy)",  "0.95",  "4-N(Me)2-pyridine",   "17.95", "2.04",  "99.1"),     # * = excited state (footnote e)
           ("*IrIII(dF(CF3)ppy)2(dtbbpy)",  "0.95",  "benzoate",            "21.51", "2.25",  "103.9"),
           ("*IrIII(dF(CF3)ppy)2(bpy)",     "1.04",  "4-N(Me)2-pyridine",   "17.95", "2.13",  "101.1"),
           ("*IrIII(dF(CF3)ppy)2(bpy)",     "1.04",  "benzoate",            "21.51", "2.34",  "106.0"),
           # Reductant / acid
           ("*IrIII(ppy)3",                 "-2.13", "pTSA",                "8.6",   "-1.59", "15.3"),
           ("*IrIII((dF)ppy)3",             "-1.92", "pTSA",                "8.6",   "-1.38", "20.1"),
           ("*IrIII(d(OMe)ppy)3",           "-2.28", "NMe3H+",              "17.61", "-1.21", "24.1"),
           ("*IrIII(d(OMe)ppy)3",           "-2.28", "NEt3H+",              "18.5",  "-1.16", "25.3"),
           ("[Ru(bpy)3]+",                  "-1.71", "pTSA",                "8.6",   "-1.17", "25.0"),     # From SCE (footnote g)
           ("[Ru(bpy)3]+",                  "-1.71", "NMe3H+",              "17.61", "-0.64", "37.3"),
           ("[Ru(bpy)3]+",                  "-1.71", "NEt3H+",              "18.5",  "-0.59", "38.5"),
           ("[Ru(bpy)3]+",                  "-1.71", "benzoic acid",        "21.51", "-0.41", "42.6"),
           ("[Ru(bpy)3]+",                  "-1.71", "acetic acid",         "23.51", "-0.29", "45.3"),
           ("Ir(ppy)2(dtbbpy)",             "-1.89", "2,6-Me2-pyridinium",  "14.13", "-1.03", "28.4"),
           ("Ir(ppy)2(dtbbpy)",             "-1.89", "NMe3H+",              "17.61", "-0.82", "33.1"),
           ("(C5Me5)2Fe",                   "-0.51", "pyridinium",          "12.53", "0.26",  "58.0"),
           ("Cp2Fe",                        "0",     "pyridinium",          "12.53", "0.770", "69.8"),
           ("Cp2Fe",                        "0",     "acetic acid",         "23.51", "1.420", "84.7")]

### Check E vs H2 & BDFE_eff of each pair from E & pKa
### Half a printed unit, plus D per pKa unit (F x D for BDFE_eff)
@pytest.mark.parametrize("ox_red, e, base_acid, pka, e_vs_h2, bdfe", TABLE22)
def test_table22(ox_red, e, base_acid, pka, e_vs_h2, bdfe):
    slack = D * float(pka)
    e_vs_h2_calc = thermo.e_vs_h2_from_pka(float(pka), float(e), MECN)
    assert e_vs_h2_calc == pytest.approx(float(e_vs_h2), abs=0.5 * _unit(e_vs_h2) + slack)
    assert thermo.bdfe_from_e_vs_h2(e_vs_h2_calc, MECN) == pytest.approx(float(bdfe), abs=0.5 * _unit(bdfe) + thermo.F * slack)


### Check Table 24, [(bpy)2pyRuIIOH2]2+ in water (V vs SHE): E vs H2 1.07 & BDFE 77.5 both ways around the square
### Then [(bpy)2pyRuIIIOH]2+ from its printed E vs H2, 1.15 -> 79.3
def test_table24_ru():
    h = thermo.get_h_ref("Agarwal 2022", "water", "SHE")
    for e, pka in [(1.02, 0.85),        # E(RuIII-OH2/RuII-OH2), pKa(RuIII-OH2)
                   (0.46, 10.3)]:       # E(RuIII-OH/RuII-OH), pKa(RuII-OH2)
        slack = D * pka
        e_vs_h2 = thermo.e_vs_h2_from_pka(pka, e, h)
        assert e_vs_h2 == pytest.approx(1.07, abs=0.005 + slack)
        assert thermo.bdfe_from_e_vs_h2(e_vs_h2, h) == pytest.approx(77.5, abs=0.05 + thermo.F * slack)
    assert thermo.bdfe_from_e_vs_h2(1.15, h) == pytest.approx(79.3, abs=0.05)


### Check the RuIII/RuII couple of the same complex at a pH from 1.02, pKa(RuII-OH2) 10.3 & pKa(RuIII-OH2) 0.85
### pH 0.85 -> half the RuIII as RuIII-OH, RT ln10/F x log 2 below 1.02
### pH 7 plus RT ln10/F x 7 -> E vs H2 (1.07), pH 14 -> the hydroxo couple (0.46)
def test_table24_ru_ph():
    rtln10 = thermo.R * 298.15 * thermo.LN10 / thermo.F     # V per pH unit
    assert thermo.e_at_ph(1.02, 10.3, 0.85, 0.85) == pytest.approx(1.02 - rtln10 * math.log10(2), abs=1e-6)
    assert thermo.e_at_ph(1.02, 10.3, 0.85, 7) + rtln10 * 7 == pytest.approx(1.07, abs=0.005 + D * 0.85)
    assert thermo.e_at_ph(1.02, 10.3, 0.85, 14) == pytest.approx(0.46, abs=0.005 + D * 10.3)


### Check the RuIV/RuIII couple at a pH from 1.15 (E vs H2 of RuIV=O + H+ + e- -> RuIII-OH) & pKa(RuIII-OH2) 0.85
### pH 7 -> 1.15 - RT ln10/F x 7, pH 0.85 -> half the RuIII as RuIII-OH2, RT ln10/F x log 2 above 1.15 - RT ln10/F x 0.85
def test_table24_ru_ph_upper():
    rtln10 = thermo.R * 298.15 * thermo.LN10 / thermo.F     # V per pH unit
    assert thermo.e_at_ph_from_e_vs_h2(1.15, 0.85, 7) == pytest.approx(1.15 - rtln10 * 7, abs=1e-6)
    assert thermo.e_at_ph_from_e_vs_h2(1.15, 0.85, 0.85) == pytest.approx(1.15 - rtln10 * 0.85 + rtln10 * math.log10(2), abs=1e-6)


### Points for the same complex in water: pH, potential (V vs SHE), form present
RU_POINTS = [(0,   0.90,  "RuII-OH2"),
             (0,   1.10,  "RuIII-OH2"),
             (0,   1.30,  "RuIV=O"),
             (7,   0.50,  "RuII-OH2"),
             (7,   0.70,  "RuIII-OH"),
             (7,   0.90,  "RuIV=O"),
             (9,   0.30,  "RuII-OH2"),
             (9,   0.58,  "RuIII-OH"),
             (11,  0.60,  "RuIV=O"),
             (11,  0.30,  "RuII-OH")]

### Check the form present at each point, forms from RuII-OH2 w/ 1.02, pKa(RuII-OH2) 10.3, pKa(RuIII-OH2) 0.85 & 1.15
@pytest.mark.parametrize("ph, e, form", RU_POINTS)
def test_table24_ru_forms(ph, e, form):
    rtln10 = thermo.R * 298.15 * thermo.LN10     # kcal/mol per pH unit
    dg_iii = thermo.F * 1.02 + rtln10 * 0.85     # RuII-OH2 -> RuIII-OH + H+ + e-
    forms = {"RuII-OH2":   (0.0, 0, 0),                     # dg from RuII-OH2 (kcal/mol), H+ & e- given off
             "RuII-OH":    (rtln10 * 10.3, 1, 0),
             "RuIII-OH2":  (thermo.F * 1.02, 0, 1),
             "RuIII-OH":   (dg_iii, 1, 1),
             "RuIV=O":     (dg_iii + thermo.F * 1.15, 2, 2)}
    assert thermo.form_present(forms, e, ph) == form


### Check the drawn E vs pH lines of the same complex (pH 0 to 14 every 0.01, V vs SHE)
### Each line at every drawn pH -> e_at_ph(1.02, 10.3, 0.85) or e_at_ph_from_e_vs_h2(1.15, 0.85) by its label
def test_table24_ru_diagram():
    plt = pytest.importorskip("matplotlib.pyplot")
    from pcetera import plot
    ph = [i / 100 for i in range(1401)]
    fig = plot.plot_e_ph({"RuIV/RuIII":  lambda x: thermo.e_at_ph_from_e_vs_h2(1.15, 0.85, x),
                          "RuIII/RuII":  lambda x: thermo.e_at_ph(1.02, 10.3, 0.85, x)}, ph, "SHE")
    ax = fig.axes[0]
    drawn = {line.get_label(): (line.get_xdata(), line.get_ydata()) for line in ax.get_lines()}
    assert sorted(drawn) == ["RuIII/RuII", "RuIV/RuIII"]
    x, e = drawn["RuIII/RuII"]
    assert list(x) == ph
    assert list(e) == pytest.approx([thermo.e_at_ph(1.02, 10.3, 0.85, x_i) for x_i in x], abs=1e-6)
    x, e = drawn["RuIV/RuIII"]
    assert list(x) == ph
    assert list(e) == pytest.approx([thermo.e_at_ph_from_e_vs_h2(1.15, 0.85, x_i) for x_i in x], abs=1e-6)
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == ["RuIII/RuII", "RuIV/RuIII"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("pH", "E (V vs SHE)")
    plt.close(fig)


### Check the areas of the same forms (as test_table24_ru_forms builds them) for pH 0 to 14 & 0.2 to 1.4 V, any order
### Eight edges, two between forms that are not one H+ or e- apart; 1e-6 to each side of each edge's middle, form_present gives its two forms
### From pH 0.85 the window's side runs on RuIII-OH2's right edge: no area for RuIII-OH2 & none of its edges
def test_table24_ru_areas():
    rtln10 = thermo.R * 298.15 * thermo.LN10     # kcal/mol per pH unit
    dg_iii = thermo.F * 1.02 + rtln10 * 0.85     # RuII-OH2 -> RuIII-OH + H+ + e-
    forms = {"RuII-OH2":   (0.0, 0, 0),                     # dg from RuII-OH2 (kcal/mol), H+ & e- given off
             "RuII-OH":    (rtln10 * 10.3, 1, 0),
             "RuIII-OH2":  (thermo.F * 1.02, 0, 1),
             "RuIII-OH":   (dg_iii, 1, 1),
             "RuIV=O":     (dg_iii + thermo.F * 1.15, 2, 2)}
    s = rtln10 / thermo.F                     # V per pH unit
    e_low = 1.02 - s * (10.3 - 0.85)          # RuII-OH2 | RuIII-OH at pH 10.3, 0.460944
    ph_up = (1.15 - e_low) / s                # RuIII-OH | RuIV=O at e_low, 11.647455
    e_up = 1.15 - s * 0.85                    # RuIII-OH | RuIV=O at pH 0.85, 1.099715
    edges = {("RuII-OH2", "RuIII-OH2"):  [(0, 1.02), (0.85, 1.02)],
             ("RuII-OH2", "RuIII-OH"):   [(0.85, 1.02), (10.3, e_low)],
             ("RuII-OH2", "RuII-OH"):    [(10.3, 0.2), (10.3, e_low)],
             ("RuII-OH", "RuIII-OH"):    [(10.3, e_low), (ph_up, e_low)],
             ("RuII-OH", "RuIV=O"):      [(ph_up, e_low), (14, e_low - s / 2 * (14 - ph_up))],      # 1 H+ & 2 e-, 0.391357 at 14
             ("RuIII-OH2", "RuIII-OH"):  [(0.85, 1.02), (0.85, e_up)],
             ("RuIII-OH2", "RuIV=O"):    [(0, e_up + 2 * s * 0.85), (0.85, e_up)],                  # 2 H+ & 1 e-, 1.200285 at 0
             ("RuIII-OH", "RuIV=O"):     [(0.85, e_up), (ph_up, e_low)]}
    from_085 = {pair: ends for pair, ends in edges.items() if "RuIII-OH2" not in pair}
    for f in (forms, dict(reversed(forms.items()))):
        for ph, pairs in [((0, 14), edges), ((0.85, 14), from_085)]:
            areas, drawn = thermo.form_areas(f, (0.2, 1.4), ph)
            assert sorted(areas) == sorted({x for pair in pairs for x in pair})
            size = [abs(sum(p0 * v1 - p1 * v0 for (p0, v0), (p1, v1) in zip(a, a[1:] + a[:1]))) / 2 for a in areas.values()]
            assert sum(size) == pytest.approx((ph[1] - ph[0]) * 1.2)      # corners in order, so the areas add up to the window
            drawn = {frozenset(pair): [p for end in ends for p in end] for pair, ends in drawn.items()}
            assert sorted(drawn, key=sorted) == sorted(map(frozenset, pairs), key=sorted)
            for pair, ends in pairs.items():
                a, b = ends
                assert drawn[frozenset(pair)] in (pytest.approx([*a, *b], abs=1e-6), pytest.approx([*b, *a], abs=1e-6))
                (p0, v0), (p1, v1) = ends
                p, v, n = (p0 + p1) / 2, (v0 + v1) / 2, math.hypot(v1 - v0, p1 - p0)
                sides = {thermo.form_present(forms, v + k * 1e-6 * (p1 - p0) / n, p - k * 1e-6 * (v1 - v0) / n) for k in (1, -1)}
                assert sides == set(pair)


### Check the drawn areas of the same forms (as test_table24_ru_areas): lines on the edges, dashed where only H+ moves, five labels
### Each label where its form lies lowest by 0.1 kcal/mol or more
def test_table24_ru_areas_drawn():
    plt = pytest.importorskip("matplotlib.pyplot")
    from pcetera import plot
    rtln10 = thermo.R * 298.15 * thermo.LN10     # kcal/mol per pH unit
    dg_iii = thermo.F * 1.02 + rtln10 * 0.85     # RuII-OH2 -> RuIII-OH + H+ + e-
    forms = {"RuII-OH2":   (0.0, 0, 0),                     # dg from RuII-OH2 (kcal/mol), H+ & e- given off
             "RuII-OH":    (rtln10 * 10.3, 1, 0),
             "RuIII-OH2":  (thermo.F * 1.02, 0, 1),
             "RuIII-OH":   (dg_iii, 1, 1),
             "RuIV=O":     (dg_iii + thermo.F * 1.15, 2, 2)}
    dashed = [{"RuII-OH2", "RuII-OH"}, {"RuIII-OH2", "RuIII-OH"}]       # only H+ moves across these two
    fig = plot.plot_form_areas(forms, (0.2, 1.4), (0, 14), "SHE")
    ax = fig.axes[0]
    areas, edges = thermo.form_areas(forms, (0.2, 1.4), (0, 14))
    lines = sorted((sorted(zip(line.get_xdata(), line.get_ydata())), line.get_linestyle()) for line in ax.get_lines())
    assert lines == sorted((sorted(ends), "--" if {a, b} in dashed else "-") for (a, b), ends in edges.items())
    assert sorted(t.get_text() for t in ax.texts) == sorted(forms)
    for t in ax.texts:
        p, v = t.get_position()
        g = sorted(dg - n_h * rtln10 * p - n_e * thermo.F * v for dg, n_h, n_e in forms.values())
        assert thermo.form_present(forms, v, p) == t.get_text() and g[1] - g[0] >= 0.1
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("pH", "E (V vs SHE)")
    plt.close(fig)


### Check phenol in water (Table 6) through a RefSet: same numbers & labels as w/ h, & the two ways mixed
### Then refusals: E vs H2 from another solvent, wrong electrode, unknown solvent or set, hydride constant
def test_refset():
    h = thermo.get_h_ref("Agarwal 2022", "water", "SHE")
    a = thermo.RefSet("Agarwal 2022", "water", "SHE")
    e, e_h = a.e_vs_h2_from_pka(10.0, 0.79), thermo.e_vs_h2_from_pka(10.0, 0.79, h)
    bdfe, bdfe_h = a.bdfe_from_e_vs_h2(e), thermo.bdfe_from_e_vs_h2(e_h, h)
    assert (e, bdfe) == (e_h, bdfe_h)
    assert (e.h_ref, e.made_from, bdfe.h_ref, bdfe.made_from) == (e_h.h_ref, e_h.made_from, bdfe_h.h_ref, bdfe_h.made_from)
    assert e == pytest.approx(1.38, abs=0.005 + D * 10.0)
    assert bdfe == pytest.approx(84.7, abs=0.05 + thermo.F * D * 10.0)
    assert a.pka_from_bdfe(bdfe, 0.79) == thermo.pka_from_bdfe(bdfe_h, 0.79, h)
    assert a.c_g() == thermo.c_g(h)
    assert thermo.bdfe_from_e_vs_h2(e, a) == a.bdfe_from_e_vs_h2(e_h) == bdfe_h

    with pytest.raises(ValueError):
        a.bdfe_from_e_vs_h2(thermo.RefSet("Agarwal 2022", "dmso", "Fc+/Fc").e_vs_h2_from_pka(17.8, -0.674))   # 2,4,6-tBu3-phenol
    with pytest.raises(ValueError):
        thermo.RefSet("Agarwal 2022", "dmso", "SHE")
    with pytest.raises(KeyError):
        thermo.RefSet("Agarwal 2022", "made up", "SHE")
    with pytest.raises(KeyError):
        thermo.RefSet("made up", "mecn", "Fc+/Fc")
    with pytest.raises(KeyError):
        a.c_hyd()


### Check phenol in water (Table 6) on the caller's own set w/ this set's constants: the stored set's numbers, labeled w/ its own name
### & a value made on one is refused by the other (the label reads names, not constants)
def test_refset_own():
    a = thermo.RefSet("Agarwal 2022", "water", "SHE")
    m = thermo.RefSet("my water", "water", "SHE", **{k: v for k, v in thermo.H_REF["Agarwal 2022"]["water"].items() if k != "ref"})
    e, e_m = a.e_vs_h2_from_pka(10.0, 0.79), m.e_vs_h2_from_pka(10.0, 0.79)
    bdfe, bdfe_m = a.bdfe_from_e_vs_h2(e), m.bdfe_from_e_vs_h2(e_m)
    assert (e_m, bdfe_m) == (e, bdfe)
    assert (e, bdfe) == pytest.approx((1.381593, 84.660303), abs=5e-7)
    assert m.pka_from_bdfe(bdfe_m, 0.79) == a.pka_from_bdfe(bdfe, 0.79)
    assert m.convert_bdfe(bdfe_m, "pka", m) == a.convert_bdfe(bdfe, "pka", a)
    typed, typed_m = a.bdfe_from_e_vs_h2(a.on_set(1.38, "e_vs_h2")), m.bdfe_from_e_vs_h2(m.on_set(1.38, "e_vs_h2"))
    assert m.convert_bdfe(typed_m, "e_vs_h2", m) == a.convert_bdfe(typed, "e_vs_h2", a)
    assert m.c_g() == a.c_g()
    assert (e_m.h_ref, bdfe_m.h_ref, bdfe_m.made_from, typed_m.h_ref) == (("my water", "water"), ("my water", "water"), "pka", ("my water", "water"))
    for r in (a, m):
        with pytest.raises(KeyError):
            r.c_hyd()
    with pytest.raises(ValueError, match="value from my water"):
        a.pka_from_bdfe(bdfe_m, 0.79)
    with pytest.raises(ValueError, match="value from Agarwal 2022"):
        m.pka_from_bdfe(bdfe, 0.79)


### Check 2,4,6-tBu3-phenol's pKa & E (Table 6) typed in DMSO are refused in water, & the E as an E vs H2
### Then the printed BDFE from both on DMSO's set
def test_typed_in_dmso():
    h = thermo.get_h_ref("Agarwal 2022", "water", "SHE")
    a = thermo.RefSet("Agarwal 2022", "water", "SHE")
    d = thermo.RefSet("Agarwal 2022", "dmso", "Fc+/Fc")
    pka, e = d.on_set(17.8, "pka"), d.on_set(-0.674, "potential")
    for x in [(pka, -0.674), (17.8, e)]:
        with pytest.raises(ValueError, match="value from dmso"):
            thermo.e_vs_h2_from_pka(*x, h)
        with pytest.raises(ValueError, match="value from dmso"):
            a.e_vs_h2_from_pka(*x)
    with pytest.raises(ValueError, match="value is potential"):
        d.bdfe_from_e_vs_h2(e)
    assert d.bdfe_from_e_vs_h2(d.e_vs_h2_from_pka(pka, e)) == pytest.approx(76.8, abs=0.05 + thermo.F * D * 17.8)


### Check the same pKa & E as numpy float32 on DMSO's set give an E vs H2 refused in water, also w/ one float32 input
def test_float32_in_dmso():
    np = pytest.importorskip("numpy")
    a = thermo.RefSet("Agarwal 2022", "water", "SHE")
    d = thermo.RefSet("Agarwal 2022", "dmso", "Fc+/Fc")
    for x in [(np.float32(17.8), np.float32(-0.674)), (np.float32(17.8), -0.674)]:
        with pytest.raises(ValueError, match="value from Agarwal 2022 in dmso"):
            a.bdfe_from_e_vs_h2(d.e_vs_h2_from_pka(*x))


### Check phenol in water (Table 6) gives the same BDFE on a made-up set 0.20 V above SHE, E 0.79 -> 0.59 & E(H+/H2) 0.0 -> -0.20
### & convert_bdfe w/ pka between the two is refused both ways, labeled or plain
def test_convert_other_electrode():
    h = thermo.get_h_ref("Agarwal 2022", "water", "SHE")
    m = thermo.RefSet("made up", "water", "SHE + 0.20 V", dgf_h=h.h["dgf_h"], e_h2=-0.20)
    bdfe = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(10.0, 0.79, h), h)
    bdfe_m = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(10.0, 0.59, m), m)
    assert bdfe == pytest.approx(84.660303, abs=5e-7)
    assert bdfe_m == pytest.approx(bdfe, abs=1e-9)
    for x, h_from, h_to in [(bdfe, h, m), (84.66, h, m), (bdfe_m, m, h), (84.66, m, h)]:
        with pytest.raises(ValueError, match="h_from is vs"):
            thermo.convert_bdfe(x, "pka", h_from, h_to)


### Check a BDFE from phenol's E vs H2 (1.38) typed on each set converts w/ e_vs_h2 between the two both ways, same as each set gives directly
def test_convert_other_electrode_e_vs_h2():
    h = thermo.get_h_ref("Agarwal 2022", "water", "SHE")
    m = thermo.RefSet("made up", "water", "SHE + 0.20 V", dgf_h=h.h["dgf_h"], e_h2=-0.20)
    bdfe = thermo.bdfe_from_e_vs_h2(thermo.on_set(1.38, "e_vs_h2", h), h)
    bdfe_m = thermo.bdfe_from_e_vs_h2(thermo.on_set(1.38, "e_vs_h2", m), m)
    assert bdfe == pytest.approx(84.623556, abs=5e-7)
    assert thermo.convert_bdfe(bdfe, "e_vs_h2", h, m) == pytest.approx(bdfe_m, abs=1e-9)
    assert thermo.convert_bdfe(bdfe_m, "e_vs_h2", m, h) == pytest.approx(bdfe, abs=1e-9)


### Check phenol in water (Table 6) gives the same BDFE on the caller's own set 0.20 V above SHE, E 0.79 -> 0.59 & E(H+/H2) 0.0 -> -0.20
### & convert_bdfe w/ pka between it & this set is refused both ways, labeled or plain, & a potential typed on it is refused here
def test_refset_own_electrode():
    a = thermo.RefSet("Agarwal 2022", "water", "SHE")
    m = thermo.RefSet("made up", "water", "SHE + 0.20 V", dgf_h=52.8, e_h2=-0.20)
    bdfe = a.bdfe_from_e_vs_h2(a.e_vs_h2_from_pka(10.0, 0.79))
    bdfe_m = m.bdfe_from_e_vs_h2(m.e_vs_h2_from_pka(10.0, 0.59))
    assert bdfe == pytest.approx(84.660303, abs=5e-7)
    assert bdfe_m == pytest.approx(bdfe, abs=1e-9)
    for x, r_from, r_to in [(bdfe, a, m), (84.66, a, m), (bdfe_m, m, a), (84.66, m, a)]:
        with pytest.raises(ValueError, match="h_from is vs"):
            r_from.convert_bdfe(x, "pka", r_to)
    with pytest.raises(ValueError, match="value vs SHE"):
        a.e_vs_h2_from_pka(10.0, m.on_set(0.59, "potential"))


### Check 2,4,6-tBu3-phenol's E vs H2 made in DMSO (Table 6) & a pKa typed in DMSO are refused by e_at_ph_from_e_vs_h2 (water only)
### Then Table 24's 1.15 & 0.85 typed on each set in water give what the plain numbers give
def test_ph_upper_in_dmso():
    d = thermo.RefSet("Agarwal 2022", "dmso", "Fc+/Fc")
    for x in [(d.e_vs_h2_from_pka(17.8, -0.674), 0.85), (1.15, d.on_set(0.85, "pka"))]:
        with pytest.raises(ValueError, match="not water"):
            thermo.e_at_ph_from_e_vs_h2(*x, 7)
    for r in [thermo.RefSet("Agarwal 2022", "water", "SHE"), thermo.RefSet("Warren 2010", "water", "NHE")]:
        assert thermo.e_at_ph_from_e_vs_h2(r.on_set(1.15, "e_vs_h2"), r.on_set(0.85, "pka"), 7) == thermo.e_at_ph_from_e_vs_h2(1.15, 0.85, 7)
