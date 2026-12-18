# -*- coding: utf-8 -*-
"""
plot.py

Requires: matplotlib (pip install pcetera[plot])

Figures of values from thermo.py.
E vs pH: one line per couple, E from a function of pH (e.g. thermo.e_at_ph at fixed E & pKas).
Areas of the forms: the edges & one label per area, from thermo.form_areas.

@author: Nathan Fong
"""

### Python modules to import
import matplotlib.pyplot as plt
from pcetera import thermo


def plot_e_ph(couples, ph, ref):
    """Return a figure of E (V vs ref) against pH, one line per couple
       couples = {label: f}, f(pH) -> E of that couple at one pH"""
    fig, ax = plt.subplots()
    for label, f in couples.items():
        ax.plot(ph, [f(x) for x in ph], label=label)
    ax.set_xlabel("pH")
    ax.set_ylabel(f"E (V vs {ref})")
    ax.legend()
    return fig


def plot_form_areas(forms, e, ph, ref):
    """Return a figure of where each form has the lowest free energy (thermo.form_areas), E (V vs ref) against pH, one label in each area
       Lines across which only H+ moves dashed, the rest solid; forms, e & ph as for thermo.form_areas"""
    areas, edges = thermo.form_areas(forms, e, ph)
    fig, ax = plt.subplots()
    for (a, b), ((ph_a, e_a), (ph_b, e_b)) in edges.items():
        ax.plot([ph_a, ph_b], [e_a, e_b], "k--" if forms[a][2] == forms[b][2] else "k-")
    for x, area in areas.items():       # each label where form_areas found its form lowest
        ax.text(sum(p for p, _ in area) / len(area), sum(v for _, v in area) / len(area), x, ha="center", va="center")
    ax.set_xlim(ph)
    ax.set_ylim(e)
    ax.set_xlabel("pH")
    ax.set_ylabel(f"E (V vs {ref})")
    return fig
