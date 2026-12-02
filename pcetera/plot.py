# -*- coding: utf-8 -*-
"""
plot.py

Requires: matplotlib (pip install pcetera[plot])

Figures of values from thermo.py.
E vs pH: one line per couple, E from a function of pH (e.g. thermo.e_at_ph at fixed E & pKas).

@author: Nathan Fong
"""

### Python modules to import
import matplotlib.pyplot as plt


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
