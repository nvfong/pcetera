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
The one exception is H_REF, a cited table of relative values looked up by solvent.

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

### H atom reference values per solvent, as printed in Agarwal et al., Chem. Rev. 2022, 122, 1-49, Table 1
### dgf_h: dGf(H.) in solution (kcal/mol), e_h2: E(H+/H2) in V vs ref, the electrode that solvent's potentials are quoted against
H_REF = {"water":  {"ref": "SHE",     "dgf_h": 52.8,  "e_h2":  0.0},
         "mecn":   {"ref": "Fc+/Fc",  "dgf_h": 52.0,  "e_h2": -0.028},
         "dmso":   {"ref": "Fc+/Fc",  "dgf_h": 52.6,  "e_h2": -0.67},     # From a quasi-reversible wave, lower precision (Table 1 footnote)
         "dmf":    {"ref": "Fc+/Fc",  "dgf_h": 52.3,  "e_h2": -0.662},
         "meoh":   {"ref": "Fc+/Fc",  "dgf_h": 51.9,  "e_h2": -0.501},
         "thf":    {"ref": "Fc+/Fc",  "dgf_h": 52.0,  "e_h2": -0.343}}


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


def _h_ref(solvent):
    """H_REF entry for a solvent, with a readable error if there isn't one"""
    if solvent not in H_REF:
        raise ValueError(f"no H atom reference values for '{solvent}' (options: {', '.join(H_REF)})")
    return H_REF[solvent]


def c_g(solvent):
    """Square scheme constant C_G (kcal/mol) from the H_REF pair: C_G = dGf(H.) - F E(H+/H2)
       BDFE = RT ln10 pKa + F E(X./X-) + C_G, with E on the electrode H_REF uses for that solvent"""
    h = _h_ref(solvent)
    return h["dgf_h"] - F * h["e_h2"]


def e_vs_h2(pka_xh, e_red, solvent, ref):
    """PCET potential of X. + H+ + e- -> XH vs the H+/H2 electrode in the same solvent (V)
       From pKa(XH) and E(X./X-). ref is the electrode e_red is quoted against and has to be the one in H_REF"""
    h = _h_ref(solvent)
    if ref != h["ref"]:
        raise ValueError(f"potentials in {solvent} have to be vs {h['ref']} to use these values, got '{ref}'")
    return e_red + R * 298.15 * LN10 / F * pka_xh - h["e_h2"]   # H_REF values are at 298.15 K


def bdfe_from_e_h2(e_h2, solvent):
    """BDFE of XH from its PCET potential vs H+/H2 in the same solvent (Agarwal 2022, eq 18)"""
    return F * e_h2 + _h_ref(solvent)["dgf_h"]
