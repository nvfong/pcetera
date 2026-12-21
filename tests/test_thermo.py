# -*- coding: utf-8 -*-
"""
Tests for thermo.py

Doesn't use real energies, loop tests check identities that hold for any numbers,
so they catch sign/bookkeeping errors

@author: Nathan Fong
"""

### Python modules to import
import collections.abc
import copy
import itertools
import pickle
import random
from types import MappingProxyType, SimpleNamespace
import pytest
from pcetera import thermo

RTLN10 = thermo.R * 298.15 * thermo.LN10
N_DRAWS = 200       # Random energy sets per loop test

def _draw(rng):
    """Return random G for 5 states of one molecule & the 4 particles, plus an electrode potential (V)"""
    offset = rng.uniform(-1e6, 0)       # Up to ~1600 hartree (size of real total energies)
    g = {s: offset + rng.uniform(-400, 400) for s in ("XH", "X-", "X.", "X+", "XH.+")}
    p = {s: rng.uniform(-400, 400) for s in ("H+", "e-", "H.", "H-")}
    return g, p, rng.uniform(-5, 5)

def _rand_h_ref(p, e_ref, rng):
    """Return a made-up set (the caller's own RefSet) matching the particles & electrode of a draw"""
    c_g = p["H."] - p["H+"] - p["e-"] + thermo.F * e_ref
    e_h2 = rng.uniform(-1, 1)       # Any split of C_G into dGf(H.) & E(H+/H2)
    return thermo.RefSet("made up", "none", "none",
                         dgf_h=c_g + thermo.F * e_h2, e_h2=e_h2,
                         dg_hminus=p["H-"] - p["H."] - p["e-"] + thermo.F * e_ref)

def _quantities(g, p, e_ref):
    """Return pKa, E(X./X-), BDFE & hydricity of XH"""
    return (thermo.pka(g["XH"], g["X-"], p["H+"]),
            thermo.potential(g["X-"], g["X."], p["e-"], e_ref, n=1),
            thermo.bdfe(g["XH"], g["X."], p["H."]),
            thermo.hydricity(g["XH"], g["X+"], p["H-"]))


### Derived constants against CODATA
def test_constants():
    assert thermo.R * 4184 == pytest.approx(8.314462618, rel=1e-9)     # J/(mol K)
    assert thermo.F * 4184 == pytest.approx(96485.33212, rel=1e-9)     # C/mol
    assert thermo.HARTREE == pytest.approx(627.5094740629, rel=1e-10)
    assert RTLN10 == pytest.approx(1.36425, abs=1e-5)                   # The "1.37" in most papers


def test_to_kcal():
    assert thermo.to_kcal(1.0, "hartree") == pytest.approx(627.5095, abs=1e-4)
    assert thermo.to_kcal(4.184, "kJ/mol") == pytest.approx(1.0)
    assert thermo.to_kcal(1.0, "eV") == pytest.approx(23.0605, abs=1e-4)
    with pytest.raises(KeyError):
        thermo.to_kcal(1.0, "kelvin")


### One RT ln10 of deprotonation free energy = one pKa unit, only differences matter
def test_pka():
    assert thermo.pka(0.0, 10 * RTLN10, 0.0) == pytest.approx(10.0)
    assert thermo.pka(-50.0, -50.0, 3 * RTLN10) == pytest.approx(3.0)
    assert thermo.pka(0.0, RTLN10, 0.0, temp=350.0) == pytest.approx(298.15 / 350.0)


### Sign, n, reference electrode, electron free energy
def test_potential():
    F = thermo.F
    assert thermo.potential(0.0, F, 0.0, e_abs_ref=0.0, n=1) == pytest.approx(1.0)      # Red -> Ox costs F: +1 V
    assert thermo.potential(0.0, F, 0.0, e_abs_ref=4.0, n=1) == pytest.approx(-3.0)     # Same couple vs a reference at 4 V
    assert thermo.potential(0.0, 2 * F, 0.0, e_abs_ref=0.0, n=2) == pytest.approx(1.0)
    assert thermo.potential(0.0, F, -F, e_abs_ref=0.0, n=1) == pytest.approx(0.0)       # G(e-) counts like any other particle
    with pytest.raises(TypeError):
        thermo.potential(0.0, 2 * F, 0.0, 0.0)      # n has no default


### Check square scheme XH -> X- -> X. matches XH -> X. directly, for each random set
def test_square_scheme_closes():
    rng = random.Random(1)
    for _ in range(N_DRAWS):
        g, p, e_ref = _draw(rng)
        pka = thermo.pka(g["XH"], g["X-"], p["H+"])
        e = thermo.potential(g["X-"], g["X."], p["e-"], e_ref, n=1)    # E(X./X-)
        c_g = p["H."] - p["H+"] - p["e-"] + thermo.F * e_ref        # H+ + e- -> H. on this reference scale

        path = RTLN10 * pka + thermo.F * e + c_g
        assert path == pytest.approx(thermo.bdfe(g["XH"], g["X."], p["H."]), abs=1e-9)


### Check hydricity cycle (lose H+, then 2 e-, then H+ + 2 e- -> H-) matches XH -> X+ + H- directly
def test_hydricity_cycle_closes():
    rng = random.Random(2)
    for _ in range(N_DRAWS):
        g, p, e_ref = _draw(rng)
        pka = thermo.pka(g["XH"], g["X-"], p["H+"])
        e2 = thermo.potential(g["X-"], g["X+"], p["e-"], e_ref, n=2)       # E(X+/X-), 2 electrons
        h_minus = p["H-"] - p["H+"] - 2 * p["e-"] + 2 * thermo.F * e_ref    # H+ + 2 e- -> H- on this reference scale

        path = RTLN10 * pka + 2 * thermo.F * e2 + h_minus
        assert path == pytest.approx(thermo.hydricity(g["XH"], g["X+"], p["H-"]), abs=1e-9)


### Shift all states of one molecule by the same amount & check no result changes
def test_shift_all_states():
    rng = random.Random(3)
    for _ in range(N_DRAWS):
        g, p, e_ref = _draw(rng)
        shift = rng.uniform(-1000, 1000)
        g_shift = {s: v + shift for s, v in g.items()}
        assert _quantities(g_shift, p, e_ref) == pytest.approx(_quantities(g, p, e_ref), abs=1e-9)


### Shift G(e-) by delta & electrode by delta/F -> same E for n = 1 & 2
### Shift only G(e-) -> E off by delta/F
def test_electron_convention():
    rng = random.Random(4)
    for _ in range(N_DRAWS):
        g, p, e_ref = _draw(rng)
        delta = rng.uniform(-5, 5)
        for n, ox in [(1, "X."), (2, "X+")]:
            e = thermo.potential(g["X-"], g[ox], p["e-"], e_ref, n=n)
            both = thermo.potential(g["X-"], g[ox], p["e-"] + delta, e_ref + delta / thermo.F, n=n)
            e_only = thermo.potential(g["X-"], g[ox], p["e-"] + delta, e_ref, n=n)
            assert both == pytest.approx(e, abs=1e-9)
            assert e_only == pytest.approx(e + delta / thermo.F, abs=1e-9)


### Check functions taking h (eq 18, square scheme backwards, Scheme 8, oxidized hydride, H2 heterolysis) vs straight from G
def test_h_ref_functions():
    rng = random.Random(5)
    for _ in range(N_DRAWS):
        g, p, e_ref = _draw(rng)
        h = _rand_h_ref(p, e_ref, rng)
        pka = thermo.pka(g["XH"], g["X-"], p["H+"])
        e_red = thermo.potential(g["X-"], g["X."], p["e-"], e_ref, n=1)     # E(X./X-)
        e_xplus = thermo.potential(g["X."], g["X+"], p["e-"], e_ref, n=1)   # E(X+/X.)
        e_xh = thermo.potential(g["XH"], g["XH.+"], p["e-"], e_ref, n=1)    # E(XH.+/XH)
        bdfe = thermo.bdfe(g["XH"], g["X."], p["H."])
        hyd = thermo.hydricity(g["XH"], g["X+"], p["H-"])
        g_h2 = 2 * (p["H."] - h.h["dgf_h"])                                     # G(H2) from the set's dGf(H.)
        g_b = rng.uniform(-400, 400)                                            # Base B & BH+, w/ dG of X+ + B + H2 -> XH + BH+ within 20 (so Keq fits a float)
        g_bh = g_b + g["X+"] + g_h2 - g["XH"] + rng.uniform(-20, 20)
        keq = 10 ** ((g["X+"] + g_b + g_h2 - g["XH"] - g_bh) / RTLN10)

        assert thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(pka, e_red, h), h) == pytest.approx(bdfe, abs=1e-9)
        assert thermo.pka_from_bdfe(bdfe, e_red, h) == pytest.approx(pka, abs=1e-9)
        assert thermo.hydricity_from_pka(pka, e_red, e_xplus, h) == pytest.approx(hyd, abs=1e-9)
        assert thermo.bdfe_oxidized(hyd, e_xh, h) == pytest.approx(thermo.bdfe(g["XH.+"], g["X+"], p["H."]), abs=1e-9)
        assert thermo.hydricity_from_keq(thermo.pka(g_bh, g_b, p["H+"]), keq, h) == pytest.approx(hyd, abs=1e-9)


### Move the electrode by d: every potential & E(H+/H2) d lower, hydride value F d higher, dGf(H.) kept
### Check each function taking h gives the same on both, & convert_bdfe between the two refuses pka & crosses w/ e_vs_h2, both ways
def test_electrode_moved():
    rng = random.Random(7)
    for _ in range(N_DRAWS):
        g, p, e_ref = _draw(rng)
        h = _rand_h_ref(p, e_ref, rng)
        d = rng.uniform(-1, 1)
        m = thermo.RefSet("made up", "none", "moved", dgf_h=h.h["dgf_h"], e_h2=h.h["e_h2"] - d, dg_hminus=h.h["dg_hminus"] + thermo.F * d)
        pka = thermo.pka(g["XH"], g["X-"], p["H+"])
        e_red = thermo.potential(g["X-"], g["X."], p["e-"], e_ref, n=1)     # E(X./X-)
        e_xplus = thermo.potential(g["X."], g["X+"], p["e-"], e_ref, n=1)   # E(X+/X.)
        e_xh = thermo.potential(g["XH"], g["XH.+"], p["e-"], e_ref, n=1)    # E(XH.+/XH)
        bdfe = thermo.bdfe(g["XH"], g["X."], p["H."])
        hyd = thermo.hydricity(g["XH"], g["X+"], p["H-"])
        e_vs_h2 = rng.uniform(-3, 3)

        assert thermo.e_vs_h2_from_pka(pka, e_red - d, m) == pytest.approx(thermo.e_vs_h2_from_pka(pka, e_red, h), abs=1e-9)
        assert thermo.bdfe_from_e_vs_h2(e_vs_h2, m) == pytest.approx(thermo.bdfe_from_e_vs_h2(e_vs_h2, h), abs=1e-9)
        assert thermo.pka_from_bdfe(bdfe, e_red - d, m) == pytest.approx(thermo.pka_from_bdfe(bdfe, e_red, h), abs=1e-9)
        assert thermo.hydricity_from_pka(pka, e_red - d, e_xplus - d, m) == pytest.approx(thermo.hydricity_from_pka(pka, e_red, e_xplus, h), abs=1e-9)
        assert thermo.bdfe_oxidized(hyd, e_xh - d, m) == pytest.approx(thermo.bdfe_oxidized(hyd, e_xh, h), abs=1e-9)
        assert thermo.hydricity_from_keq(pka, 4.34, m) == pytest.approx(thermo.hydricity_from_keq(pka, 4.34, h), abs=1e-9)

        for x, y, e in [(h, m, e_red), (m, h, e_red - d)]:
            with pytest.raises(ValueError, match="h_from is vs"):
                thermo.convert_bdfe(thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(pka, e, x), x), "pka", x, y)
            typed = thermo.bdfe_from_e_vs_h2(thermo.on_set(e_vs_h2, "e_vs_h2", x), x)
            assert thermo.convert_bdfe(typed, "e_vs_h2", x, y) == pytest.approx(thermo.bdfe_from_e_vs_h2(e_vs_h2, y), abs=1e-9)


### Check pKa(XH.+) from pKa(XH), E(X./X-) & E(XH.+/XH) vs straight from G
def test_pka_oxidized():
    rng = random.Random(6)
    for _ in range(N_DRAWS):
        g, p, e_ref = _draw(rng)
        pka = thermo.pka(g["XH"], g["X-"], p["H+"])
        e_red = thermo.potential(g["X-"], g["X."], p["e-"], e_ref, n=1)     # E(X./X-)
        e_xh = thermo.potential(g["XH"], g["XH.+"], p["e-"], e_ref, n=1)    # E(XH.+/XH)
        assert thermo.pka_oxidized(pka, e_red, e_xh) == pytest.approx(thermo.pka(g["XH.+"], g["X."], p["H+"]), abs=1e-9)


### Check form_present refuses a NaN G at e & pH: in the first form, in the second (the lowest w/o it), as e & as pH
def test_form_present_nan():
    forms = {"A": (0.0, 0, 0), "B": (5.0, 1, 1)}      # dg (kcal/mol), H+ & e- given off
    assert thermo.form_present(forms, 0.5, 7) == "B"
    nan = float("nan")
    for x, e, ph, names in [({**forms, "A": (nan, 0, 0)}, 0.5, 7, "A"),
                            ({**forms, "B": (nan, 1, 1)}, 0.5, 7, "B"),
                            (forms, nan, 7, "A, B"),
                            (forms, 0.5, nan, "A, B")]:
        with pytest.raises(ValueError, match=f"G of {names} is NaN"):
            thermo.form_present(x, e, ph)


### Check form_areas refuses a NaN G as form_present does, & gives no area to a form level everywhere w/ one before it
### & no edge to a form level w/ two others along one line only (two pKas of 7), in any order
def test_form_areas_nan_and_ties():
    forms = {"A": (0.0, 0, 0), "B": (5.0, 1, 1)}      # dg (kcal/mol), H+ & e- given off
    nan = float("nan")
    for x, names in [({**forms, "A": (nan, 0, 0)}, "A"), ({**forms, "B": (nan, 1, 1)}, "B")]:
        with pytest.raises(ValueError, match=f"G of {names} is NaN"):
            thermo.form_areas(x, (0, 1), (0, 14))
    areas, edges = thermo.form_areas({**forms, "C": (5.0, 1, 1)}, (0, 1), (0, 14))
    assert sorted(areas) == ["A", "B"] and list(edges) == [("A", "B")]
    rtln10 = thermo.R * 298.15 * thermo.LN10     # kcal/mol per pH unit
    acid = {"H2A": (0.0, 0, 0), "HA": (rtln10 * 7, 1, 0), "A": (rtln10 * 14, 2, 0)}
    for order in ["H2A HA A", "H2A A HA", "HA H2A A", "HA A H2A", "A H2A HA", "A HA H2A"]:
        areas, edges = thermo.form_areas({x: acid[x] for x in order.split()}, (0, 1), (0, 14))
        assert sorted(areas) == ["A", "H2A"] and [set(pair) for pair in edges] == [{"A", "H2A"}]
        (ends,) = edges.values()
        assert [p for end in sorted(ends, key=lambda q: q[1]) for p in end] == pytest.approx([7, 0, 7, 1])


### Check a typed potential & a result made from a pKa keep their whole label through copy & pickle
def test_copy_pickle_label():
    w = thermo.RefSet("Wiedner 2016", "mecn", "Fc+/Fc")
    e = w.on_set(-2.03, "potential")
    v = w.e_vs_h2_from_pka(38.9, e)
    for x, label in [(e, ("potential", (None, "mecn"), "Fc+/Fc", None)), (v, ("e_vs_h2", ("Wiedner 2016", "mecn"), None, "pka"))]:
        for x2 in [copy.copy(x), copy.deepcopy(x), copy.deepcopy({"x": x})["x"], pickle.loads(pickle.dumps(x))]:
            assert x2 == x and (x2.quantity, x2.h_ref, x2.ref, x2.made_from) == label


### Check an h w/o its set, solvent or electrode (a dict, not a RefSet) is refused
def test_h_without_set():
    w = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")
    for name in ("set", "solvent", "ref"):
        own = {k: v for k, v in w.h.items() if k != name}
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.e_vs_h2_from_pka(38.9, -2.03, own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.bdfe_from_e_vs_h2(1.38, own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.bdfe_oxidized(49.9, -1.16, own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.convert_bdfe(59.9, "pka", w, own)


### Same w/ numpy arrays
def test_h_without_set_array():
    np = pytest.importorskip("numpy")
    w = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")
    for name in ("set", "solvent", "ref"):
        own = {k: v for k, v in w.h.items() if k != name}
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.e_vs_h2_from_pka(np.array([38.9]), np.array([-2.03]), own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.bdfe_from_e_vs_h2(np.array([1.38]), own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.bdfe_oxidized(np.array([49.9]), np.array([-1.16]), own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.convert_bdfe(np.array([59.9]), "pka", w, own)


### Check an h naming its set, solvent or electrode None is refused, so nothing made or typed on it is taken by a named one, also as convert_bdfe's h_to (HCo(dppe)2 numbers)
def test_h_set_none():
    w = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")
    a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
    own = dict(w.h, set=None)
    with pytest.raises(ValueError, match="not a RefSet"):
        thermo.pka_from_bdfe(thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(38.9, -2.03, own), own), -2.03, a)
    with pytest.raises(ValueError, match="not a RefSet"):
        thermo.bdfe_oxidized(thermo.hydricity_from_pka(38.9, -2.03, -1.56, own), -1.16, w)
    with pytest.raises(ValueError, match="not a RefSet"):
        thermo.pka_from_bdfe(thermo.convert_bdfe(59.9, "pka", w, dict(a.h, set=None)), -2.03, a)
    with pytest.raises(ValueError, match="not a RefSet"):
        thermo.e_vs_h2_from_pka(38.9, thermo.on_set(-2.03, "potential", dict(a.h, ref=None)), w)
    for name in ("set", "solvent", "ref"):
        own = {**w.h, name: None}
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.bdfe_from_e_vs_h2(1.38, own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.convert_bdfe(59.9, "pka", w, own)


### Same refusal for numpy arrays
def test_h_set_none_array():
    np = pytest.importorskip("numpy")
    w = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")
    for name in ("set", "solvent", "ref"):
        own = {**w.h, name: None}
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.e_vs_h2_from_pka(np.array([38.9]), np.array([-2.03]), own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.bdfe_from_e_vs_h2(np.array([1.38]), own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.bdfe_oxidized(np.array([49.9]), np.array([-1.16]), own)
        with pytest.raises(ValueError, match="not a RefSet"):
            thermo.convert_bdfe(np.array([59.9]), "pka", w, own)


### Check on_set takes an int, refuses a list (same for an array) & an h w/o set
def test_on_set_refuses():
    w = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")
    v = thermo.on_set(60, "bdfe", w)
    assert v == 60.0 and v.h_ref == ("Wiedner 2016", "mecn")
    with pytest.raises(TypeError):
        thermo.on_set([59.9, 69.8], "bdfe", w)
    with pytest.raises(ValueError, match="not a RefSet"):
        thermo.on_set(59.9, "bdfe", {k: w.h[k] for k in ("dgf_h", "e_h2", "dg_hminus")})


QUANTITIES = ("pka", "potential", "e_vs_h2", "bdfe", "hydricity")

### Functions taking a set & the quantity of each argument before it
TAKES_SET = {"e_vs_h2_from_pka":    ("pka", "potential"),
             "bdfe_from_e_vs_h2":   ("e_vs_h2",),
             "pka_from_bdfe":       ("bdfe", "potential"),
             "hydricity_from_pka":  ("pka", "potential", "potential"),
             "hydricity_from_keq":  ("pka",),
             "bdfe_oxidized":       ("hydricity", "potential"),
             "convert_bdfe":        ("bdfe",)}

### Functions taking no set & the quantity of each argument before the pH
NO_SET = {"pka_oxidized":           ("pka", "potential", "potential"),
          "e_at_ph":                ("potential", "pka", "pka"),
          "e_at_ph_from_e_vs_h2":   ("e_vs_h2", "pka")}

def _calls(name, r):
    """Return name called w/ RefSet r & as its method (convert_bdfe from r to r, hydricity_from_keq w/ a Keq of 1)"""
    if name == "convert_bdfe":
        return [lambda x: thermo.convert_bdfe(x, "pka", r, r), lambda x: r.convert_bdfe(x, "pka", r)]
    keq = [1.0] if name == "hydricity_from_keq" else []
    return [lambda *x: getattr(thermo, name)(*x, *keq, r), lambda *x: getattr(r, name)(*x, *keq)]


### Check each function refuses a labeled value of every other quantity on the same set in each argument, then its own from DMSO & from Agarwal 2022
### Functions taking no set: e_at_ph_from_e_vs_h2 on water's set, pka_oxidized & e_at_ph take their own from DMSO & Agarwal 2022, a pKa typed in DMSO taken as the pH
@pytest.mark.parametrize("name, quantities", [*TAKES_SET.items(), *NO_SET.items()])
def test_labels_refused(name, quantities):
    w = thermo.RefSet("Wiedner 2016", "mecn", "Fc+/Fc")
    a = thermo.RefSet("Agarwal 2022", "mecn", "Fc+/Fc")
    d = thermo.RefSet("Agarwal 2022", "dmso", "Fc+/Fc")
    if name == "e_at_ph_from_e_vs_h2":
        w = thermo.RefSet("Agarwal 2022", "water", "SHE")
    ph = [] if name == "pka_oxidized" else [d.on_set(7.0, "pka")]
    for call in _calls(name, w) if name in TAKES_SET else [lambda *x: getattr(thermo, name)(*x, *ph)]:
        call(*[1.0] * len(quantities))      # Plain numbers taken
        for i, q in enumerate(quantities):
            labeled = [(w.on_set(1.0, x), "value is") for x in QUANTITIES if x != q] + [(d.on_set(1.0, q), "value from")]
            if q != "potential":
                labeled.append((a.pka_from_bdfe(1.0, 1.0) if q == "pka" else a.on_set(1.0, q), "value from"))     # Typed pKa has no set
            for x, msg in labeled:
                args = [1.0] * len(quantities)
                args[i] = x
                if name in ("pka_oxidized", "e_at_ph") and msg == "value from":
                    assert call(*args) == call(*[float(y) for y in args])     # No set to compare w/
                    continue
                with pytest.raises(ValueError, match=msg):
                    call(*args)


### Check each function labels its result for a python number & every numpy real scalar, same number as on one-element arrays of that type (arrays stay arrays)
### convert_bdfe from Wiedner 2016 to Agarwal 2022 so the two C_G don't cancel
@pytest.mark.parametrize("name, quantities", TAKES_SET.items())
def test_scalar_types_labeled(name, quantities):
    np = pytest.importorskip("numpy", minversion="2")
    w = thermo.RefSet("Wiedner 2016", "mecn", "Fc+/Fc")
    a = thermo.RefSet("Agarwal 2022", "mecn", "Fc+/Fc")
    types = [int, float, np.float16, np.float32, np.float64, np.longdouble,
             np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
    calls = [lambda x: thermo.convert_bdfe(x, "pka", w, a), lambda x: w.convert_bdfe(x, "pka", a)] if name == "convert_bdfe" else _calls(name, w)
    for call in calls:
        for t in types:
            x = call(*[t(1)] * len(quantities))
            y = call(*[np.array([1], dtype=t)] * len(quantities))
            assert type(x) is thermo.RefValue and x == float(y[0])
            assert type(y) is np.ndarray and y.shape == (1,)


### Check convert_bdfe labels a python int, from a made-up set w/ whole-number constants
def test_whole_number_set():
    h = thermo.RefSet("made up", "none", "none", c_g=54)
    assert type(thermo.convert_bdfe(85, "pka", h, h)) is thermo.RefValue


### Same on the caller's own RefSet
def test_whole_number_refset():
    m = thermo.RefSet("made up", "none", "none", c_g=54)
    assert type(m.convert_bdfe(85, "pka", m)) is thermo.RefValue


### Check RefSet refuses None as a name, constants w/ a stored set's name (also in a solvent it doesn't store) & a new name w/o constants (KeyError)
### Then every other mix of constants: C_G w/ the pair disagreeing (water, 57.6 vs 52.8 & 0.0) & agreeing (MeCN), & a misspelt name
def test_refset_refused():
    for args in [(None, "water", "SHE"), ("Agarwal 2022", None, "SHE"), ("Agarwal 2022", "water", None)]:
        with pytest.raises((KeyError, ValueError)):
            thermo.RefSet(*args)
        with pytest.raises(ValueError, match="None isn't a name"):
            thermo.RefSet(*["made up" if x == "Agarwal 2022" else x for x in args], c_g=57.6)
    for solvent in ("water", "made up"):
        with pytest.raises(ValueError, match="stored set"):
            thermo.RefSet("Agarwal 2022", solvent, "SHE", dgf_h=52.8, e_h2=0.0)
    with pytest.raises(KeyError):
        thermo.RefSet("made up", "water", "SHE")

    a = thermo.RefSet("Agarwal 2022", "mecn", "Fc+/Fc")
    allowed = [{"dgf_h", "e_h2"}, {"dgf_h", "e_h2", "dg_hminus"}, {"c_g"}, {"c_g", "dg_hminus"}, {"dgf_h"}]
    for values in [{"dgf_h": 52.8, "e_h2": 0.0, "c_g": 57.6, "dg_hminus": 26.0}, {"dgf_h": a.h["dgf_h"], "e_h2": a.h["e_h2"], "c_g": a.c_g(), "dg_hminus": 26.0}]:
        refused = 0
        for names in [x for n in range(1, 5) for x in itertools.combinations(values, n)]:
            if set(names) in allowed:
                thermo.RefSet("made up", "water", "SHE", **{x: values[x] for x in names})
                continue
            with pytest.raises(ValueError, match="given, need"):
                thermo.RefSet("made up", "water", "SHE", **{x: values[x] for x in names})
            refused += 1
        assert refused == 10
    for constants in [{"dgf_h": 52.8, "e_H2": 0.0}, {"dgf_h": 52.8, "e_h2": 0.0, "dgf": 52.8}]:
        with pytest.raises(ValueError, match="given, need"):
            thermo.RefSet("made up", "water", "SHE", **constants)


### Check the caller's own set leaves H_REF as it was & isn't stored (get_h_ref & RefSet w/o constants refuse its name)
### & a second one w/ that name & other constants can be made
def test_refset_own_not_stored():
    before = copy.deepcopy(thermo.H_REF)
    m = thermo.RefSet("my lab", "water", "SHE", dgf_h=52.8, e_h2=0.0)
    assert thermo.H_REF == before
    with pytest.raises(KeyError):
        thermo.get_h_ref("my lab", "water", "SHE")
    with pytest.raises(KeyError):
        thermo.RefSet("my lab", "water", "SHE")
    m2 = thermo.RefSet("my lab", "water", "SHE", dgf_h=52.8, e_h2=-0.20)
    assert (m.h["e_h2"], m2.h["e_h2"]) == (0.0, -0.20)


def _fixed(r):
    """Check no attribute of RefSet r can be set, & no key of a mapping it has can be set or deleted"""
    names = [x for x in dir(r) if not x.startswith("__")]
    assert "h" in names
    for x in names:
        with pytest.raises(AttributeError):
            setattr(r, x, 0)
        value = getattr(r, x)
        if isinstance(value, collections.abc.Mapping):
            for k in [*value, "new"]:
                with pytest.raises(TypeError):
                    value[k] = 0
            for k in value:
                with pytest.raises(TypeError):
                    del value[k]


### Check nothing in a stored set or the caller's own changes once made: set directly, through the mapping its constants came in, or through H_REF
### Then phenol's BDFE (84.660303) on a fresh Agarwal 2022 set in water converts w/ pka onto each & comes back the same
def test_refset_fixed():
    own = {"dgf_h": 52.8, "e_h2": 0.0}
    sets = [thermo.RefSet("Agarwal 2022", "water", "SHE"), thermo.RefSet("my water", "water", "SHE", **own)]
    h = thermo.get_h_ref("Agarwal 2022", "water", "SHE")
    bdfe = thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(10.0, 0.79, h), h)
    assert bdfe == pytest.approx(84.660303, abs=5e-7)
    own["e_h2"] = -0.20
    thermo.H_REF["Agarwal 2022"]["water"]["e_h2"] = -0.20
    try:
        for r in sets:
            _fixed(r)
            assert thermo.convert_bdfe(bdfe, "pka", h, r) == bdfe
    finally:
        thermo.H_REF["Agarwal 2022"]["water"]["e_h2"] = h.h["e_h2"]


### Check a stored set & the caller's own come back from copy, deepcopy & pickle w/ the same numbers & labels (phenol in water), as fixed as the set
def test_refset_copy_pickle():
    for r in [thermo.RefSet("Agarwal 2022", "water", "SHE"), thermo.RefSet("my water", "water", "SHE", dgf_h=52.8, e_h2=0.0)]:
        bdfe = r.bdfe_from_e_vs_h2(r.e_vs_h2_from_pka(10.0, 0.79))
        for r2 in [copy.copy(r), copy.deepcopy(r), copy.deepcopy({"r": r})["r"], pickle.loads(pickle.dumps(r))]:
            bdfe2 = r2.bdfe_from_e_vs_h2(r2.e_vs_h2_from_pka(10.0, 0.79))
            assert type(r2) is thermo.RefSet and bdfe2 == bdfe and (bdfe2.h_ref, bdfe2.made_from) == (bdfe.h_ref, bdfe.made_from)
            assert r2.pka_from_bdfe(bdfe, 0.79) == r.pka_from_bdfe(bdfe2, 0.79)
            _fixed(r2)


def _labeled(x):
    """Return labeled value x as its number & whole label, so == compares both"""
    return float(x), x.quantity, x.h_ref, x.ref, x.made_from


### Check each function taking a set refuses anything but a RefSet wherever a set goes (h, h_from, h_to & the method's to), w/ a number & an array: a stored set's dict,
### moved (89.27 for 84.66) & as an object's .h, the caller's own as a dict, a read-only mapping, RefSet.h, a dict w/o names or naming None, C_G w/ the pair (6.48 for 10.0)
@pytest.mark.parametrize("array", [False, True])
def test_set_refused(array):
    x = pytest.importorskip("numpy").array([1.0]) if array else 1.0
    a = thermo.RefSet("Agarwal 2022", "water", "SHE")
    calls = [lambda h: thermo.c_g(h), lambda h: thermo.c_hyd(h), lambda h: thermo.on_set(x, "bdfe", h),
             lambda h: thermo.e_vs_h2_from_pka(x, x, h), lambda h: thermo.bdfe_from_e_vs_h2(x, h), lambda h: thermo.pka_from_bdfe(x, x, h),
             lambda h: thermo.hydricity_from_pka(x, x, x, h), lambda h: thermo.hydricity_from_keq(x, 1.0, h), lambda h: thermo.bdfe_oxidized(x, x, h),
             lambda h: thermo.convert_bdfe(x, "pka", h, a), lambda h: thermo.convert_bdfe(x, "pka", a, h), lambda h: a.convert_bdfe(x, "pka", h)]
    for h in [dict(a.h), dict(a.h, e_h2=-0.20), SimpleNamespace(h=dict(a.h, e_h2=-0.20)),
              {"set": "my water", "solvent": "water", "ref": "SHE", "dgf_h": 52.8, "e_h2": -0.20}, MappingProxyType(dict(a.h)), a.h,
              {"dgf_h": 52.8, "e_h2": 0.0}, dict(a.h, set=None),
              {"set": "Agarwal 2022", "solvent": "water", "ref": "SHE", "dgf_h": 52.8, "e_h2": 0.0, "c_g": 57.6}]:
        for call in calls:
            with pytest.raises(ValueError, match="not a RefSet"):
                call(h)


### Check get_h_ref gives each stored set as the RefSet of the same names, fixed: same numbers & labels on phenol (0.79 V & pKa 10.0, or 89.5 typed w/ C_G only),
### on HCo(dppe)2 where the set has a hydride value, & same c_g & c_hyd (KeyError w/o a hydride value); 1.014 V typed as an E vs H2 w/ dGf(H.) only (KeyError from c_g)
def test_get_h_ref_set():
    for ref_set in thermo.H_REF:
        for solvent, stored in thermo.H_REF[ref_set].items():
            results = []
            for s in (thermo.get_h_ref(ref_set, solvent, stored["ref"]), thermo.RefSet(ref_set, solvent, stored["ref"])):
                assert type(s) is thermo.RefSet
                _fixed(s)
                if "c_g" in stored:
                    chain = [s.on_set(89.5, "bdfe")]
                elif "e_h2" in stored:
                    chain = [s.e_vs_h2_from_pka(10.0, 0.79)]
                    chain.append(s.bdfe_from_e_vs_h2(chain[-1]))
                else:
                    chain = [s.on_set(1.014, "e_vs_h2")]
                    chain.append(s.bdfe_from_e_vs_h2(chain[-1]))
                    with pytest.raises(KeyError):
                        s.c_g()
                    results.append([_labeled(x) for x in chain])
                    continue
                chain.append(s.pka_from_bdfe(chain[-1], 0.79))
                constants = [s.c_g()]
                if "dg_hminus" in stored:
                    chain.append(s.hydricity_from_pka(38.9, -2.03, -1.56))
                    chain.append(s.bdfe_oxidized(chain[-1], -1.16))
                    chain.append(s.pka_from_bdfe(chain[-1], -1.56))
                    constants.append(s.c_hyd())
                else:
                    with pytest.raises(KeyError):
                        s.c_hyd()
                results.append(([_labeled(x) for x in chain], constants))
            assert results[0] == results[1]


### Check H2 -> H+ + H- (C_hyd + 2F E(H+/H2)) is out of reach w/o E(H+/H2) or the hydride value: hydricity_from_keq raises KeyError naming one the set lacks,
### on each stored set w/o the hydride value & on the caller's own (C_G alone or w/ the hydride value, dGf(H.) alone or w/ E(H+/H2))
def test_keq_needs_h2():
    sets = [thermo.RefSet(r, s, v["ref"]) for r in thermo.H_REF for s, v in thermo.H_REF[r].items() if "dg_hminus" not in v]
    sets += [thermo.RefSet("made up", "water", "SHE", **c) for c in [{"c_g": 57.6}, {"c_g": 57.6, "dg_hminus": 26.0}, {"dgf_h": 52.8}, {"dgf_h": 52.8, "e_h2": 0.0}]]
    for s in sets:
        for call in (lambda: thermo.hydricity_from_keq(10.0, 1.0, s), lambda: s.hydricity_from_keq(10.0, 1.0)):
            with pytest.raises(KeyError) as e:
                call()
            assert e.value.args[0] in ("e_h2", "dg_hminus") and e.value.args[0] not in s.h


### Check each plain function given a RefSet returns what its method returns, number & label (HCo(dppe)2 & [Ni(dhmpe)2H]+), convert_bdfe from it to Agarwal 2022 in MeCN
def test_plain_takes_set():
    w = thermo.RefSet("Wiedner 2016", "mecn", "Fc+/Fc")
    a = thermo.RefSet("Agarwal 2022", "mecn", "Fc+/Fc")
    e, hyd = w.e_vs_h2_from_pka(38.9, -2.03), w.hydricity_from_pka(38.9, -2.03, -1.56)
    bdfe = w.bdfe_oxidized(hyd, -1.16)
    assert (thermo.c_g(w), thermo.c_hyd(w)) == (w.c_g(), w.c_hyd())
    for x, y in [(thermo.on_set(-2.03, "potential", w), w.on_set(-2.03, "potential")),
                 (thermo.e_vs_h2_from_pka(38.9, -2.03, w), e),
                 (thermo.bdfe_from_e_vs_h2(e, w), w.bdfe_from_e_vs_h2(e)),
                 (thermo.pka_from_bdfe(bdfe, -1.56, w), w.pka_from_bdfe(bdfe, -1.56)),
                 (thermo.hydricity_from_pka(38.9, -2.03, -1.56, w), hyd),
                 (thermo.hydricity_from_keq(14.13, 4.34, w), w.hydricity_from_keq(14.13, 4.34)),
                 (thermo.bdfe_oxidized(hyd, -1.16, w), bdfe),
                 (thermo.convert_bdfe(bdfe, "pka", w, a), w.convert_bdfe(bdfe, "pka", a))]:
        assert _labeled(x) == _labeled(y)
