# -*- coding: utf-8 -*-
"""
Tests for thermo.py

Doesn't use real energies, loop tests check identities that hold for any numbers,
so they catch sign/bookkeeping errors

@author: Nathan Fong
"""

### Python modules to import
import copy
import pickle
import random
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
    """Return a made-up H_REF entry matching the particles & electrode of a draw"""
    c_g = p["H."] - p["H+"] - p["e-"] + thermo.F * e_ref
    e_h2 = rng.uniform(-1, 1)       # Any split of C_G into dGf(H.) & E(H+/H2)
    return {"set": "made up", "solvent": "none", "ref": "none",
            "dgf_h": c_g + thermo.F * e_h2, "e_h2": e_h2,
            "dg_hminus": p["H-"] - p["H."] - p["e-"] + thermo.F * e_ref}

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


### Check functions taking h (eq 18, square scheme backwards, Scheme 8, oxidized hydride) vs straight from G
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

        assert thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(pka, e_red, h), h) == pytest.approx(bdfe, abs=1e-9)
        assert thermo.pka_from_bdfe(bdfe, e_red, h) == pytest.approx(pka, abs=1e-9)
        assert thermo.hydricity_from_pka(pka, e_red, e_xplus, h) == pytest.approx(hyd, abs=1e-9)
        assert thermo.bdfe_oxidized(hyd, e_xh, h) == pytest.approx(thermo.bdfe(g["XH.+"], g["X+"], p["H."]), abs=1e-9)


### Check pKa(XH.+) from pKa(XH), E(X./X-) & E(XH.+/XH) vs straight from G
def test_pka_oxidized():
    rng = random.Random(6)
    for _ in range(N_DRAWS):
        g, p, e_ref = _draw(rng)
        pka = thermo.pka(g["XH"], g["X-"], p["H+"])
        e_red = thermo.potential(g["X-"], g["X."], p["e-"], e_ref, n=1)     # E(X./X-)
        e_xh = thermo.potential(g["XH"], g["XH.+"], p["e-"], e_ref, n=1)    # E(XH.+/XH)
        assert thermo.pka_oxidized(pka, e_red, e_xh) == pytest.approx(thermo.pka(g["XH.+"], g["X."], p["H+"]), abs=1e-9)


### Check a result keeps its value, set & made_from through copy & pickle
def test_copy_pickle():
    w = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")
    e = thermo.e_vs_h2_from_pka(38.9, -2.03, w)
    for e2 in [copy.copy(e), copy.deepcopy(e), copy.deepcopy({"e": e})["e"], pickle.loads(pickle.dumps(e))]:
        assert e2 == e and e2.h_ref == ("Wiedner 2016", "mecn") and e2.made_from == "pka"


### Check an h w/o set & solvent (not from get_h_ref) still works, unmarked & unchecked
def test_h_without_set():
    w = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")
    own = {k: w[k] for k in ("dgf_h", "e_h2", "dg_hminus")}
    e = thermo.e_vs_h2_from_pka(38.9, -2.03, own)
    assert e == thermo.e_vs_h2_from_pka(38.9, -2.03, w) and not isinstance(e, thermo.RefValue)
    assert thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(38.9, -2.03, w), own) == thermo.bdfe_from_e_vs_h2(e, w)
    assert thermo.bdfe_oxidized(thermo.hydricity_from_pka(38.9, -2.03, -1.56, w), -1.16, own) == pytest.approx(50.7, abs=0.1)


### Check on_set takes an int, refuses a list (same for an array) & an h w/o set
def test_on_set_refuses():
    w = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")
    v = thermo.on_set(60, w)
    assert v == 60.0 and v.h_ref == ("Wiedner 2016", "mecn")
    with pytest.raises(TypeError):
        thermo.on_set([59.9, 69.8], w)
    with pytest.raises(KeyError):
        thermo.on_set(59.9, {k: w[k] for k in ("dgf_h", "e_h2", "dg_hminus")})
