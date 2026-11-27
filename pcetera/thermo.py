# -*- coding: utf-8 -*-
"""
thermo.py

Solution free energies -> pKa, reduction potentials, BDFEs, hydricities.
Each one is the free energy of a single transfer, written as a loss:
    pKa:        XH  -> X-  + H+
    potential:  Red -> Ox  + n e-   (reported as the reduction potential of Ox/Red)
    BDFE:       XH  -> X.  + H.
    hydricity:  XH  -> X+  + H-

Energies in kcal/mol, solution phase, 1 M standard state.
Reference values (G of H+, e-, H., H- and the electrode's absolute potential) are always passed in, never defaulted.

@author: Nathan Fong
"""

### Python modules to import
import math


### Physical constants (2019 SI, exact except the hartree)
N_A =       6.02214076e23           # Avogadro constant (1/mol)
K_B =       1.380649e-23            # Boltzmann constant (J/K)
Q_E =       1.602176634e-19         # Elementary charge (C)
CAL =       4.184                   # Thermochemical calorie (J)
E_H =       4.3597447222071e-18     # Hartree energy (J), CODATA 2018

### Derived constants in kcal/mol
R =         N_A * K_B / (1000 * CAL)    # Gas constant, kcal/(mol K), ~0.0019872
F =         N_A * Q_E / (1000 * CAL)    # Faraday constant, kcal/(mol V), ~23.0605
HARTREE =   N_A * E_H / (1000 * CAL)    # 1 hartree in kcal/mol, ~627.5095
LN10 =      math.log(10)

### Unit conversions to kcal/mol
TO_KCAL = {"kcal/mol":  1.0,
           "kj/mol":    1 / CAL,
           "hartree":   HARTREE,
           "ev":        F}          # eV per molecule, numerically the same as F


def to_kcal(value, unit):
    """Convert an energy (or numpy array of energies) to kcal/mol"""
    unit = unit.lower()
    if unit not in TO_KCAL:
        raise ValueError(f"unknown energy unit '{unit}' (options: {', '.join(TO_KCAL)})")
    return value * TO_KCAL[unit]


def _dg_loss(g_start, g_end, g_particle, n=1):
    """Free energy of start -> end + n particles"""
    return g_end + n * g_particle - g_start


def pka(g_acid, g_base, g_proton, temp=298.15):
    """pKa of XH -> X- + H+"""
    return _dg_loss(g_acid, g_base, g_proton) / (R * temp * LN10)


def potential(g_red, g_ox, g_electron, e_abs_ref, n=1):
    """Reduction potential (V) of Ox/Red vs a reference electrode whose absolute potential is e_abs_ref (V)
       g_electron has to follow the same electron convention that e_abs_ref was derived with"""
    return _dg_loss(g_red, g_ox, g_electron, n) / (n * F) - e_abs_ref


def bdfe(g_xh, g_x, g_hatom):
    """Bond dissociation free energy of XH -> X. + H."""
    return _dg_loss(g_xh, g_x, g_hatom)


def hydricity(g_xh, g_xplus, g_hydride):
    """Hydricity of XH -> X+ + H-"""
    return _dg_loss(g_xh, g_xplus, g_hydride)
