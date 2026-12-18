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


### Points placed inside the areas Figure 2 labels by form (p. 1227), not printed values: acid pKa, potential (V vs Fc+/Fc), form present
FIGURE2_POINTS = [(8.0,   0.10,  "[1(H)]2+"),
                  (10.5,  0.06,  "[1(H)]2+"),
                  (8.0,  -0.10,  "[1(H)]+"),
                  (11.0, -0.05,  "[1(H)]+"),
                  (13.4, -0.16,  "[1(H)]+"),
                  (14.5, -0.25,  "[1(H)]+"),
                  (12.5,  0.08,  "[1]+"),
                  (13.4, -0.03,  "[1]+"),
                  (18.0, -0.10,  "[1]+"),
                  (20.0,  0.05,  "[1]+"),
                  (16.0, -0.28,  "1"),
                  (18.0, -0.26,  "1")]

### Check the form present at each point (acid & base in equal amounts), forms from [1(H)]+ w/ 15.2, -0.20 & 0.01 (p. 1227)
@pytest.mark.parametrize("pka_acid, e, form", FIGURE2_POINTS)
def test_p1227_forms(pka_acid, e, form):
    rtln10 = thermo.R * 298.15 * thermo.LN10     # kcal/mol per pKa unit
    forms = {"[1(H)]+":   (0.0, 0, 0),                              # dg from [1(H)]+ (kcal/mol), H+ & e- given off
             "1":         (rtln10 * 15.2, 1, 0),
             "[1(H)]2+":  (thermo.F * 0.01, 0, 1),
             "[1]+":      (rtln10 * 15.2 + thermo.F * -0.20, 1, 1)}
    assert thermo.form_present(forms, e, pka_acid) == form


### Check the areas (corners in order) & edges of the same forms for acid pKa 6 to 22 & -0.30 to 0.15 V, & for 6 to 11, any order
### Figure 2 (p. 1227): corners at (pKa([1(H)]2+), 0.01) & (15.2, -0.20), five edges; below 11 one edge & no area for [1]+ & 1
### Then windows w/ corners on those two: the sloped edge as the diagonal of one, [1(H)]+ alone in the other
def test_p1227_areas():
    rtln10 = thermo.R * 298.15 * thermo.LN10     # kcal/mol per pKa unit
    forms = {"[1(H)]+":   (0.0, 0, 0),                              # dg from [1(H)]+ (kcal/mol), H+ & e- given off
             "1":         (rtln10 * 15.2, 1, 0),
             "[1(H)]2+":  (thermo.F * 0.01, 0, 1),
             "[1]+":      (rtln10 * 15.2 + thermo.F * -0.20, 1, 1)}
    c = thermo.pka_oxidized(15.2, -0.20, 0.01)
    full = {("[1(H)]2+", "[1(H)]+"): [(6, 0.01), (c, 0.01)],
            ("[1]+", "[1(H)]+"):     [(c, 0.01), (15.2, -0.20)],
            ("[1]+", "1"):           [(15.2, -0.20), (22, -0.20)],
            ("[1(H)]2+", "[1]+"):    [(c, 0.01), (c, 0.15)],
            ("[1(H)]+", "1"):        [(15.2, -0.30), (15.2, -0.20)]}
    full_areas = {"[1(H)]2+":  [(6, 0.01), (c, 0.01), (c, 0.15), (6, 0.15)],
                  "[1]+":      [(c, 0.01), (15.2, -0.20), (22, -0.20), (22, 0.15), (c, 0.15)],
                  "[1(H)]+":   [(6, -0.30), (15.2, -0.30), (15.2, -0.20), (c, 0.01), (6, 0.01)],
                  "1":         [(15.2, -0.30), (22, -0.30), (22, -0.20), (15.2, -0.20)]}
    below_11 = {("[1(H)]2+", "[1(H)]+"): [(6, 0.01), (11, 0.01)]}
    below_11_areas = {"[1(H)]2+":  [(6, 0.01), (11, 0.01), (11, 0.15), (6, 0.15)],
                      "[1(H)]+":   [(6, -0.30), (11, -0.30), (11, 0.01), (6, 0.01)]}
    sloped = {("[1]+", "[1(H)]+"): [(c, 0.01), (15.2, -0.20)]}
    sloped_areas = {"[1(H)]+":  [(c, -0.20), (15.2, -0.20), (c, 0.01)],
                    "[1]+":     [(c, 0.01), (15.2, -0.20), (15.2, 0.01)]}
    lower_left_areas = {"[1(H)]+":  [(6, -0.30), (c, -0.30), (c, 0.01), (6, 0.01)]}
    for f in (forms, dict(reversed(forms.items()))):
        for e, ph, edges, corners in [((-0.30, 0.15), (6, 22), full, full_areas), ((-0.30, 0.15), (6, 11), below_11, below_11_areas),
                                      ((-0.20, 0.01), (c, 15.2), sloped, sloped_areas), ((-0.30, 0.01), (6, c), {}, lower_left_areas)]:
            areas, drawn = thermo.form_areas(f, e, ph)
            assert sorted(areas) == sorted(corners)
            for x, cs in corners.items():
                assert len(areas[x]) == len(cs) and all(min(abs(p - q) + abs(v - w) for q, w in areas[x]) < 1e-6 for p, v in cs)
            size = [abs(sum(p0 * v1 - p1 * v0 for (p0, v0), (p1, v1) in zip(a, a[1:] + a[:1]))) / 2 for a in areas.values()]
            assert sum(size) == pytest.approx((ph[1] - ph[0]) * (e[1] - e[0]))      # corners in order, so the areas add up to the window
            drawn = {frozenset(pair): [p for end in ends for p in end] for pair, ends in drawn.items()}
            assert sorted(drawn, key=sorted) == sorted(map(frozenset, edges), key=sorted)
            for pair, ends in edges.items():
                a, b = ends
                assert drawn[frozenset(pair)] in (pytest.approx([*a, *b], abs=1e-6), pytest.approx([*b, *a], abs=1e-6))


### Check the drawn areas of the same forms (as test_p1227_areas): lines on the edges, dashed where only H+ moves, one label in each area
### Each label where its form lies lowest by 0.1 kcal/mol or more; below 11 one line & two labels
def test_p1227_diagram():
    plt = pytest.importorskip("matplotlib.pyplot")
    from pcetera import plot
    rtln10 = thermo.R * 298.15 * thermo.LN10     # kcal/mol per pKa unit
    forms = {"[1(H)]+":   (0.0, 0, 0),                              # dg from [1(H)]+ (kcal/mol), H+ & e- given off
             "1":         (rtln10 * 15.2, 1, 0),
             "[1(H)]2+":  (thermo.F * 0.01, 0, 1),
             "[1]+":      (rtln10 * 15.2 + thermo.F * -0.20, 1, 1)}
    dashed = [{"[1(H)]2+", "[1]+"}, {"[1(H)]+", "1"}]       # only H+ moves across these two
    for ph, n_lines, labels in [((6, 22), 5, ["1", "[1(H)]+", "[1(H)]2+", "[1]+"]), ((6, 11), 1, ["[1(H)]+", "[1(H)]2+"])]:
        fig = plot.plot_form_areas(forms, (-0.30, 0.15), ph, "Fc+/Fc")
        ax = fig.axes[0]
        areas, edges = thermo.form_areas(forms, (-0.30, 0.15), ph)
        lines = sorted((sorted(zip(line.get_xdata(), line.get_ydata())), line.get_linestyle()) for line in ax.get_lines())
        assert len(lines) == n_lines
        assert lines == sorted((sorted(ends), "--" if {a, b} in dashed else "-") for (a, b), ends in edges.items())
        assert sorted(t.get_text() for t in ax.texts) == labels
        for t in ax.texts:
            p, v = t.get_position()
            g = sorted(dg - n_h * rtln10 * p - n_e * thermo.F * v for dg, n_h, n_e in forms.values())
            assert thermo.form_present(forms, v, p) == t.get_text() and g[1] - g[0] >= 0.1
        assert (ax.get_xlim(), ax.get_ylim()) == (ph, (-0.30, 0.15))
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("pH", "E (V vs Fc+/Fc)")
        plt.close(fig)
