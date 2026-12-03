# PCETera

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24669739.svg)](https://doi.org/10.5281/zenodo.24669739)

PCET, et cetera! An open source toolkit for solution-phase proton, electron, hydrogen-atom and hydride transfer thermochemistry.

PCETera turns solution free energies into pKa values, reduction potentials (E°), BDFEs and hydricities. Each one comes from the free energy of a single transfer:

    pKa:        XH  -> X-  + H+
    potential:  Red -> Ox  + n e-   (reported as the reduction potential of Ox/Red)
    BDFE:       XH  -> X.  + H.
    hydricity:  XH  -> X+  + H-

These quantities are often worked out by hand using constants that depend on the solvent, reference electrode and literature source. Mixing constants can shift results by several kcal/mol (the 2010 and 2022 Chem. Rev. compilations differ in C_G by about 2-5 kcal/mol depending on the solvent).

PCETera keeps track of the reference set and solvent of labeled values and checks for mismatches when they are used in reference-set calculations.

PCETera is in early stage development. (0.2.0)


## Install

Python 3.11 or newer, no other dependencies (at this time).

    git clone https://github.com/nvfong/pcetera
    cd pcetera
    pip install .

OR (PyPI release)

    pip install pcetera


## Usage

From your own solution free energies (kcal/mol, `thermo.to_kcal` converts from hartree, kJ/mol or eV):

```python
from pcetera import thermo

pka  = thermo.pka(g_acid, g_base, g_proton)
e    = thermo.potential(g_red, g_ox, g_electron, e_abs_ref, n=1)
bdfe = thermo.bdfe(g_xh, g_x, g_hatom)
hyd  = thermo.hydricity(g_xh, g_xplus, g_hydride)
```

You will input the free energies of H+, e-, H. and H- and the absolute potential of the reference electrode. The values for `g_electron` and `e_abs_ref` must use the same electron convention.

Example:

From measured pKa values and potentials, on a named reference set:

```python
from pcetera import thermo

# Phenol in water (Agarwal 2022, Table 6): E(PhO./PhO-) = 0.79 V vs SHE, pKa = 10.0
h = thermo.get_h_ref("Agarwal 2022", "water", "SHE")
e = thermo.e_vs_h2_from_pka(10.0, 0.79, h)      # PCET potential vs H+/H2: 1.38 V
thermo.bdfe_from_e_vs_h2(e, h)                  # BDFE: 84.7 kcal/mol

# Convert the BDFE of phenol from Warren 2010 to Agarwal 2022 in water
r = thermo.get_h_ref("Warren 2010", "water", "NHE")
thermo.convert_bdfe(89.5, "pka", r, h)    # 84.7 kcal/mol

# HCo(dppe)2 in acetonitrile (Wiedner 2016, Scheme 15): pKa 38.9, E(Co0/Co-I) = -2.03 V, E(CoI/Co0) = -1.56 V
w = thermo.get_h_ref("Wiedner 2016", "mecn", "Fc+/Fc")
thermo.hydricity_from_pka(38.9, -2.03, -1.56, w)    # 49.9 kcal/mol

# Passing a labeled result to a different reference set raises a ValueError
a = thermo.get_h_ref("Agarwal 2022", "mecn", "Fc+/Fc")
thermo.bdfe_from_e_vs_h2(thermo.e_vs_h2_from_pka(38.9, -2.03, w), a)
# ValueError: value from Wiedner 2016 in mecn, ...
```
Other functions in `thermo`:

- `on_set`: label a value taken from the literature with a reference set.
- `pka_from_bdfe`: calculate a pKa from a BDFE and potential.
- `convert_bdfe(bdfe, made_from, h_from, h_to)`: convert a BDFE between reference sets in the same solvent. `made_from` is `"pka"` or `"e_vs_h2"`.
  - Use `made_from="pka"` for a BDFE calculated from a pKa and a potential, including one calculated using `e_vs_h2_from_pka` followed by `bdfe_from_e_vs_h2`.
  - Use `made_from="e_vs_h2"` only for a BDFE calculated from a potential measured directly against H+/H2. A BDFE calculated by PCETera from a pKa and a potential raises a `ValueError` if this option is used. For manually entered BDFEs or one calculated from a manually entered potential, the wrong option can shift the result without raising an error (by 1.15 kcal/mol between `Wiedner 2016` and `Agarwal 2022` in acetonitrile).
- `bdfe_oxidized`: calculate the BDFE of the oxidized species (Wiedner 2016).
- `c_g`, `c_hyd`: access the reference constants.


## Notes/Conventions (as of November 30th, 2026)

- Energies in kcal/mol, solution phase, 1 M standard state. Potentials in V.
- Reference sets are treated as being at 298.15 K. `pka` takes a temperature while the reference pathways do not.
- PCETera uses the single pKa you enter. This is a simplification that does not correct for homoconjugation between a dissolved acid and its conjugate base and for ion pairing with electrolyte ions, both of which can affect acid-base equilibria to varying degrees in organic solvents such as acetonitrile.
- Reference sets:

| Set | Solvent (code name) | Electrode | Source |
|---|---|---|---|
| `"Agarwal 2022"` | water (`water`) | SHE | Agarwal et al., Chem. Rev. 2022, 122, 1-49, Table 1 |
| | acetonitrile (`mecn`), DMSO (`dmso`), DMF (`dmf`), methanol (`meoh`), THF (`thf`) | Fc+/Fc | |
| `"Wiedner 2016"` | acetonitrile (`mecn`) | Fc+/Fc | Wiedner et al., Chem. Rev. 2016, 116, 8655, Table 1 |
| `"Warren 2010"` | water (`water`) | NHE | Warren, Tronic & Mayer, Chem. Rev. 2010, 110, 6961, Table 1 |
| | acetonitrile (`mecn`), DMSO (`dmso`), DMF (`dmf`), methanol (`meoh`) | Fc+/Fc | |

- The reference-set functions check the set and solvent of labeled values. Unlabeled numbers, arrays and arithmetic on results are not checked. `convert_bdfe` also checks the calculation pathway when it is known.
- No electrode conversions (`get_h_ref` only accepts the electrode a set uses for that solvent). In water, `convert_bdfe` treats the NHE of `Warren 2010` and the SHE of `Agarwal 2022` as equivalent, since both sources report the same potentials.
- BDFE conversions involving `Warren 2010` require `made_from="pka"` and the same solvent. `Wiedner 2016` and `Agarwal 2022` in acetonitrile can be converted between in either direction using either `made_from` option (subject to the calculation pathway restrictions described above). Hydricities won't be converted between reference sets.
- Hydride reference constants are only available in `Wiedner 2016`. `hydricity_from_pka` and `bdfe_oxidized` require this set.
- `Warren 2010` can be used with `pka_from_bdfe`, `on_set` and `convert_bdfe` (`"pka"` only), but not with the potential vs H2, BDFE-from-potential-vs-H2 or hydride pathways. (Use `Agarwal 2022` for those)

## Citing

There's no paper yet, since I am still very early on in development. If you would like to use PCETera, please cite the archived software release:

Fong, N. (2026). PCETera (version 0.2.0). Zenodo.
https://doi.org/10.5281/zenodo.24669739

along with the source of the reference set you used:

- Agarwal et al., Chem. Rev. 2022, 122, 1-49
- Wiedner et al., Chem. Rev. 2016, 116, 8655
- Warren, Tronic & Mayer, Chem. Rev. 2010, 110, 6961


## Tests

    python -m pip install . pytest
    python -m pytest

## Licence

MIT, see `LICENSE`.
