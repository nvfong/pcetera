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
Absolute reference values (G of H+, e-, H., H-, electrode potential) come from the caller.
H_REF holds cited relative values (298.15 K), picked by set, solvent & electrode w/ get_h_ref.
RefSet holds one set, stored or the caller's own w/ constants (dgf_h & e_h2, or c_g, each w/ or w/o dg_hminus, or dgf_h alone, other mixes refused), fixed once made.
get_h_ref returns a stored one, & functions taking h take only a RefSet (a dict or RefSet.h refused).
Results from one set should not be combined w/ another (MeCN C_G is 52.65 in Agarwal 2022, 53.6 in Wiedner 2016).
Functions taking h refuse a result or on_set value of another quantity, or from another set, solvent or electrode (plain numbers, arrays & math on results aren't checked).
pka_oxidized, e_at_ph & e_at_ph_from_e_vs_h2 check the quantity only (e_at_ph_from_e_vs_h2 also refuses values from outside water).
form_present & form_areas refuse if the G of any form at e & pH is NaN (no form is skipped).

@author: Nathan Fong
"""

### Python modules to import
import math
import numbers
import types


### Physical constants (2019 SI, exact except the hartree)
N_A =       6.02214076e23           # Avogadro constant (1/mol)
K_B =       1.380649e-23            # Boltzmann constant (J/K)
Q_E =       1.602176634e-19         # Elementary charge (C)
CAL =       4.184                   # Thermochemical calorie (J)
E_H =       4.3597447222060e-18     # Hartree energy (J), CODATA 2022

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

### H+/H./H- reference values per set & solvent
### ref: electrode for that solvent's potentials, dgf_h: dGf(H.) in solution (kcal/mol), e_h2: E(H+/H2) in V vs ref
### dgf_h only where the source gives no E(H+/H2) or C_G (bdfe_from_e_vs_h2 works, anything needing either raises KeyError)
### c_g: C_G in kcal/mol, only in sets that give C_G w/o dGf(H.) & E(H+/H2)
### dg_hminus: dG of H. + e- -> H- in kcal/mol (C_hyd - C_G), only in sets w/ hydride values
T_REF = 298.15      # Temperature of all H_REF values (K)
H_REF = {
    # Agarwal et al., Chem. Rev. 2022, 122, 1-49, Table 1
    "Agarwal 2022": {"water":  {"ref": "SHE",     "dgf_h": 52.8,  "e_h2":  0.0},
                     "mecn":   {"ref": "Fc+/Fc",  "dgf_h": 52.0,  "e_h2": -0.028},
                     "dmso":   {"ref": "Fc+/Fc",  "dgf_h": 52.6,  "e_h2": -0.67},     # From a quasi-reversible wave, lower precision (Table 1 footnote)
                     "dmf":    {"ref": "Fc+/Fc",  "dgf_h": 52.3,  "e_h2": -0.662},
                     "meoh":   {"ref": "Fc+/Fc",  "dgf_h": 51.9,  "e_h2": -0.501},
                     "thf":    {"ref": "Fc+/Fc",  "dgf_h": 52.0,  "e_h2": -0.343},
                     "benzene": {"ref": "Fc+/Fc", "dgf_h": 52.1},
                     "ccl4":   {"ref": "Fc+/Fc",  "dgf_h": 51.9},
                     "hexane": {"ref": "Fc+/Fc",  "dgf_h": 51.7}},
    # Wiedner et al., Chem. Rev. 2016, 116, 8655, Table 1 (2H+ + 2e- -> H2 3.6, H2 -> 2H. 103.6, H. + e- -> H- 26.0)
    "Wiedner 2016": {"mecn":   {"ref": "Fc+/Fc",  "dgf_h": 103.6 / 2,  "e_h2": -3.6 / (2 * F),  "dg_hminus": 26.0}},
    # Warren et al., Chem. Rev. 2010, 110, 6961, Table 1 (C_G only, water vs NHE as printed)
    # Superseded by Agarwal 2022 (correction: Chem. Rev. 2022, 122, 1482), kept for values printed w/ these constants
    "Warren 2010":  {"water":  {"ref": "NHE",     "c_g": 57.6},
                     "mecn":   {"ref": "Fc+/Fc",  "c_g": 54.9},
                     "dmso":   {"ref": "Fc+/Fc",  "c_g": 71.1},
                     "dmf":    {"ref": "Fc+/Fc",  "c_g": 69.7},
                     "meoh":   {"ref": "Fc+/Fc",  "c_g": 65.3}},
    # Wayner & Parker, Acc. Chem. Res. 1993, 26, 287, p. 289 & Table I (dGf(H.) 52.6, E(H+/H.) -2.48, E(H./H-) -0.55; DMSO, potentials vs the NHE in water, as printed)
    # An older set, kept for values printed w/ these constants
    "Wayner 1993":  {"dmso":   {"ref": "NHE",     "dgf_h": 52.6,  "e_h2": 52.6 / F - 2.48,  "dg_hminus": -F * -0.55}}}


def to_kcal(value, unit):
    """Convert an energy (or numpy array of energies) to kcal/mol"""
    return value * TO_KCAL[unit.lower()]


def _dg_loss(g_start, g_end, g_particle, n=1):
    """Return free energy of start -> end + n particles"""
    return g_end + n * g_particle - g_start


def pka(g_acid, g_base, g_proton, temp=298.15):
    """Return pKa of XH -> X- + H+"""
    return _dg_loss(g_acid, g_base, g_proton) / (R * temp * LN10)


def potential(g_red, g_ox, g_electron, e_abs_ref, n):
    """Return reduction potential (V) of Ox/Red vs a reference electrode whose absolute potential is e_abs_ref (V)
       g_electron & e_abs_ref must use the same electron convention"""
    return _dg_loss(g_red, g_ox, g_electron, n) / (n * F) - e_abs_ref


def bdfe(g_xh, g_x, g_hatom):
    """Return bond dissociation free energy of XH -> X. + H."""
    return _dg_loss(g_xh, g_x, g_hatom)


def hydricity(g_xh, g_xplus, g_hydride):
    """Return hydricity of XH -> X+ + H-"""
    return _dg_loss(g_xh, g_xplus, g_hydride)


def get_h_ref(ref_set, solvent, ref):
    """Return one stored set for a solvent as a RefSet, ref must be that set's electrode (no conversions)"""
    return RefSet(ref_set, solvent, ref)


### Class to mark values w/ their quantity, set, solvent & electrode, & how they were made if known
class RefValue(float):
    """Float w/ quantity, h_ref = (set or None, solvent), ref (electrode of a potential, else None) & made_from ("pka", "e_vs_h2", "keq" or None)"""


def _mark(value, quantity, h, made_from=None):
    """Return value as a RefValue of quantity on h's set & solvent w/ made_from (any real scalar, arrays returned as is)"""
    if not isinstance(value, numbers.Real):
        return value
    x = RefValue(value)
    x.quantity = quantity
    x.h_ref = (h.h["set"], h.h["solvent"])
    x.ref = None
    x.made_from = made_from
    return x


def _names(h):
    """Return set h's set, solvent & electrode, refusing anything but a RefSet in h's place (a dict too) & None as a name"""
    if not isinstance(h, RefSet):
        raise ValueError(f"h is {type(h).__name__}, not a RefSet (get_h_ref or RefSet makes one)")
    names = h.h["set"], h.h["solvent"], h.h["ref"]
    if None in names:
        raise ValueError(f"h names set {names[0]}, solvent {names[1]} & electrode {names[2]}, None isn't a name")
    return names


def _check_quantity(value, quantity, solvent=None):
    """Raise ValueError if value is a RefValue of another quantity, or from another solvent than solvent if given"""
    if not isinstance(value, RefValue):
        return
    if value.quantity != quantity:
        raise ValueError(f"value is {value.quantity}, not {quantity}")
    if solvent not in (None, value.h_ref[1]):
        raise ValueError(f"value from {' in '.join(x for x in value.h_ref if x)}, not {solvent}")


def _check(value, quantity, h):
    """Raise ValueError if value is a RefValue of another quantity, or from another set, solvent or electrode than h"""
    ref_set, solvent, ref = _names(h)       # Read first (arrays too)
    _check_quantity(value, quantity)
    if not isinstance(value, RefValue):
        return
    if value.h_ref[0] not in (None, ref_set) or value.h_ref[1] != solvent:
        raise ValueError(f"value from {' in '.join(x for x in value.h_ref if x)}, h is {ref_set} in {solvent}")
    if value.ref not in (None, ref):
        raise ValueError(f"value vs {value.ref}, h is {ref_set} in {solvent} vs {ref}")


def on_set(value, quantity, h):
    """Return a typed value (e.g. a printed BDFE) as a RefValue of quantity ("pka", "potential", "e_vs_h2", "bdfe" or "hydricity")
       e_vs_h2, bdfe & hydricity derived w/ h's set, pka on h's solvent only, potential on h's solvent & electrode (a RefValue is returned as is)"""
    _check(value, quantity, h)
    if isinstance(value, RefValue):
        return value
    x = RefValue(value)
    x.quantity = quantity
    x.h_ref = (None if quantity in ("pka", "potential") else h.h["set"], h.h["solvent"])
    x.ref = h.h["ref"] if quantity == "potential" else None
    x.made_from = None
    return x


def c_g(h):
    """Return C_G = dGf(H.) - F E(H+/H2), the free energy of H+ + e- -> H. (kcal/mol), or the stored C_G of a set w/ C_G only"""
    _names(h)       # A RefSet only
    if "c_g" in h.h:
        return h.h["c_g"]
    return h.h["dgf_h"] - F * h.h["e_h2"]


def c_hyd(h):
    """Return C_hyd = C_G + dG(H. + e- -> H-), the free energy of H+ + 2e- -> H- (kcal/mol)"""
    return c_g(h) + h.h["dg_hminus"]


def e_vs_h2_from_pka(pka_xh, e_red, h):
    """Return PCET potential of X. + H+ + e- -> XH vs H+/H2 in the same solvent (V), from pKa(XH) & E(X./X-)"""
    _check(pka_xh, "pka", h)
    _check(e_red, "potential", h)
    return _mark(e_red + R * T_REF * LN10 / F * pka_xh - h.h["e_h2"], "e_vs_h2", h, "pka")


def bdfe_from_e_vs_h2(e_vs_h2, h):
    """Return BDFE of XH from its PCET potential vs H+/H2 (Agarwal 2022, eq 18)"""
    _check(e_vs_h2, "e_vs_h2", h)
    return _mark(F * e_vs_h2 + h.h["dgf_h"], "bdfe", h, getattr(e_vs_h2, "made_from", None))


def pka_from_bdfe(bdfe_xh, e_red, h):
    """Return pKa of XH from its BDFE & E(X./X-) (square scheme backwards)"""
    _check(bdfe_xh, "bdfe", h)
    _check(e_red, "potential", h)
    return _mark((bdfe_xh - F * e_red - c_g(h)) / (R * T_REF * LN10), "pka", h)


def hydricity_from_pka(pka_xh, e_red, e_xplus, h):
    """Return hydricity of XH from pKa(XH), e_red = E(X./X-) & e_xplus = E(X+/X.) (Wiedner 2016, Scheme 8)"""
    _check(pka_xh, "pka", h)
    _check(e_red, "potential", h)
    _check(e_xplus, "potential", h)
    return _mark(R * T_REF * LN10 * pka_xh + F * (e_red + e_xplus) + c_hyd(h), "hydricity", h, "pka")


def hydricity_from_keq(pka_bh, keq, h):
    """Return hydricity of MH from pKa(BH+) & Keq of M+ + B + H2 -> MH + BH+ (H2 gas at 1 atm, the rest at 1 M)
       Keq of H2 generation (MH + BH+ -> M+ + B + H2) is given as 1/Keq, a Keq w/ H2 in M or at another pressure must be converted first"""
    _check(pka_bh, "pka", h)
    dg_h2 = c_hyd(h) + 2 * F * h.h["e_h2"]      # H2 -> H+ + H-
    return _mark(dg_h2 - R * T_REF * LN10 * (pka_bh - math.log10(keq)), "hydricity", h, "keq")


def bdfe_oxidized(hydricity_xh, e_xh, h):
    """Return BDFE of XH.+ (XH minus one e-) from the hydricity of XH & E(XH.+/XH)"""
    _check(hydricity_xh, "hydricity", h)
    _check(e_xh, "potential", h)
    return _mark(hydricity_xh - F * e_xh - (c_hyd(h) - c_g(h)), "bdfe", h, getattr(hydricity_xh, "made_from", None))


def convert_bdfe(bdfe_xh, made_from, h_from, h_to):
    """Return BDFE of XH on h_to's set from its BDFE on h_from's set (same solvent, same electrode for pka)
       made_from: "pka" (BDFE from pKa & E vs ref, also via e_vs_h2_from_pka) or "e_vs_h2" (BDFE from an E measured vs H+/H2)"""
    solvent_to, ref_to = _names(h_to)[1:]       # Read first, as _check reads h_from's
    _check(bdfe_xh, "bdfe", h_from)
    solvent_from, ref_from = _names(h_from)[1:]
    if solvent_from != solvent_to:
        raise ValueError(f"h_from is in {solvent_from}, h_to is in {solvent_to}")
    if getattr(bdfe_xh, "made_from", None) not in (None, made_from):
        raise ValueError(f"value made from {bdfe_xh.made_from}, not {made_from}")
    # Water: Warren 2010 is vs NHE & Agarwal 2022 vs SHE, both print the same potentials (one scale here)
    if made_from == "pka" and ref_from != ref_to and {ref_from, ref_to} != {"NHE", "SHE"}:
        raise ValueError(f"h_from is vs {ref_from}, h_to is vs {ref_to} (pka needs one electrode)")
    const = {"pka": c_g, "e_vs_h2": lambda h: h.h["dgf_h"]}[made_from]     # C_G or dGf(H.) of a set
    return _mark(bdfe_xh - const(h_from) + const(h_to), "bdfe", h_to, made_from)


### Class to hold one set, stored or the caller's own, fixed once made, so the functions taking h are called w/o it
class RefSet:
    """h of one set, solvent & electrode w/ the functions taking h as methods, same arguments w/o h
       A stored set by its name (as get_h_ref gives it), or the caller's own by a name not in H_REF & its constants, named as in H_REF:
       dgf_h & e_h2, or c_g, each w/ or w/o dg_hminus, or dgf_h alone (any other mix refused); nothing in a set can be changed once made"""
    def __init__(self, ref_set, solvent, ref, **constants):
        if not constants:
            h = H_REF[ref_set][solvent]
            if ref != h["ref"]:
                raise ValueError(f"{ref_set} potentials in {solvent} are vs {h['ref']}, got '{ref}'")
            h = dict(h, set=ref_set, solvent=solvent)
        elif ref_set in H_REF:
            raise ValueError(f"{ref_set} is a stored set, its constants can't be given")
        elif set(constants) not in ({"dgf_h", "e_h2"}, {"dgf_h", "e_h2", "dg_hminus"}, {"c_g"}, {"c_g", "dg_hminus"}, {"dgf_h"}):
            raise ValueError(f"constants {', '.join(sorted(constants))} given, need dgf_h & e_h2, or c_g, each w/ or w/o dg_hminus, or dgf_h alone")
        else:
            h = dict(constants, set=ref_set, solvent=solvent, ref=ref)
        self.__setstate__(h)
        _names(self)        # None refused

    def __getstate__(self):     # copy & pickle carry h as a dict, __setstate__ fixes it again
        return dict(self.h)

    def __setstate__(self, h):
        object.__setattr__(self, "h", types.MappingProxyType(h))      # read only, on a dict only this set holds

    def __setattr__(self, name, value):
        raise AttributeError(f"RefSet can't be changed once made, {name} not set")

    def c_g(self):
        return c_g(self)

    def c_hyd(self):
        return c_hyd(self)

    def on_set(self, value, quantity):
        return on_set(value, quantity, self)

    def e_vs_h2_from_pka(self, pka_xh, e_red):
        return e_vs_h2_from_pka(pka_xh, e_red, self)

    def bdfe_from_e_vs_h2(self, e_vs_h2):
        return bdfe_from_e_vs_h2(e_vs_h2, self)

    def pka_from_bdfe(self, bdfe_xh, e_red):
        return pka_from_bdfe(bdfe_xh, e_red, self)

    def hydricity_from_pka(self, pka_xh, e_red, e_xplus):
        return hydricity_from_pka(pka_xh, e_red, e_xplus, self)

    def hydricity_from_keq(self, pka_bh, keq):
        return hydricity_from_keq(pka_bh, keq, self)

    def bdfe_oxidized(self, hydricity_xh, e_xh):
        return bdfe_oxidized(hydricity_xh, e_xh, self)

    def convert_bdfe(self, bdfe_xh, made_from, to):
        """Return BDFE of XH on to's set (another RefSet) from its BDFE on this set"""
        return convert_bdfe(bdfe_xh, made_from, self, to)


def pka_oxidized(pka_xh, e_red, e_xh):
    """Return pKa of XH.+ (XH minus one e-) from pKa(XH), e_red = E(X./X-) & e_xh = E(XH.+/XH) (square scheme)"""
    _check_quantity(pka_xh, "pka")
    _check_quantity(e_red, "potential")
    _check_quantity(e_xh, "potential")
    return pka_xh - F * (e_xh - e_red) / (R * T_REF * LN10)


def e_at_ph(e_xh, pka_xh, pka_xhplus, ph):
    """Return conditional potential of XH.+/XH at a pH (V vs e_xh's electrode) from e_xh = E(XH.+/XH), pKa(XH) & pKa(XH.+)
       In another solvent ph is the pKa of an acid HA in that solvent w/ HA & A- in equal amounts (homoconjugation & ion pairing left out)"""
    _check_quantity(e_xh, "potential")
    _check_quantity(pka_xh, "pka")
    _check_quantity(pka_xhplus, "pka")
    h_plus = 10.0 ** -ph
    return e_xh + R * T_REF * LN10 / F * math.log10((h_plus + 10.0 ** -pka_xh) / (h_plus + 10.0 ** -pka_xhplus))


def e_at_ph_from_e_vs_h2(e_vs_h2, pka_xh2, ph):
    """Return conditional potential of X. + H+ + e- -> XH at a pH (V vs SHE, water) from its E vs H+/H2 & pKa(XH2+)"""
    _check_quantity(e_vs_h2, "e_vs_h2", "water")
    _check_quantity(pka_xh2, "pka", "water")
    h_plus = 10.0 ** -ph
    return e_vs_h2 - R * T_REF * LN10 / F * (ph - math.log10((h_plus + 10.0 ** -pka_xh2) / 10.0 ** -pka_xh2))


def form_present(forms, e, ph):
    """Return the form w/ the lowest free energy at a potential e (V vs the electrode of the dg values) & pH
       forms = {name: (dg, n_h, n_e)} w/ dg (kcal/mol) of one start form -> each form + n_h H+ + n_e e- at pH 0 & 0 V
       In another solvent ph is the pKa of an acid HA in that solvent w/ HA & A- in equal amounts (homoconjugation & ion pairing left out)"""
    g = {x: dg - n_h * R * T_REF * LN10 * ph - n_e * F * e for x, (dg, n_h, n_e) in forms.items()}     # G of each form at e & pH
    nan = [x for x in g if g[x] != g[x]]       # NaN != NaN (math.isnan fails on arrays)
    if nan:
        raise ValueError(f"G of {', '.join(map(str, nan))} is NaN at this e & pH")
    return min(g, key=g.get)


def form_areas(forms, e, ph):
    """Return where each form has the lowest free energy in the window e = (e1, e2) & ph = (ph1, ph2), forms, e & ph as for form_present
       areas = {name: [(ph, e), ...]} corners in order, forms w/o an area left out
       edges = {(a, b): ((ph, e), (ph, e))} where the areas of a & b meet, the sides of the window left out"""
    areas, edges = {}, {}
    for x, (dg, n_h, n_e) in forms.items():
        # Start from the window & cut off the side of the line where each other form y is lower
        area = [(ph[0], e[0], None), (ph[1], e[0], None), (ph[1], e[1], None), (ph[0], e[1], None)]     # corner & the form across the next side
        for y, (dg_y, n_h_y, n_e_y) in forms.items():
            if y == x or not area:
                continue
            d = [dg - dg_y - (n_h - n_h_y) * R * T_REF * LN10 * p - (n_e - n_e_y) * F * v for p, v, _ in area]     # G of x less G of y
            d = [0.0 if abs(z) < 1e-9 else z for z in d]       # level to 1e-9 kcal/mol, so a window side on a line leaves no sliver
            cut = []
            for i, (p, v, side) in enumerate(area):
                j = (i + 1) % len(area)
                if not d[i] > 0:      # NaN kept, so form_present refuses it below
                    cut.append((p, v, y if d[i] == 0 and d[j] > 0 else side))
                if d[i] < 0 < d[j] or d[j] < 0 < d[i]:
                    t = d[i] / (d[i] - d[j])
                    cut.append((p + t * (area[j][0] - p), v + t * (area[j][1] - v), y if d[i] < 0 else side))
            area = cut if len(cut) > 2 else []      # a line or a point is no area
        # A form level everywhere w/ one before it gets no area (as form_present picks), a NaN G is refused
        if area and form_present(forms, sum(v for _, v, _ in area) / len(area), sum(p for p, _, _ in area) / len(area)) == x:
            areas[x] = [(p, v) for p, v, _ in area]
            for i, (p, v, y) in enumerate(area):
                if y is not None and (y, x) not in edges:
                    edges[(x, y)] = ((p, v), area[(i + 1) % len(area)][:2])
    if len(areas) < len(forms):       # again w/o the forms that got no area, so no edge names one
        return form_areas({x: forms[x] for x in areas}, e, ph)
    return areas, edges
