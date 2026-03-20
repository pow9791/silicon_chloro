# Silicon Chlorophyll Analogs: A Computational Study

## Project Overview
This repository contains a computational chemistry and materials science pipeline designed to discover and evaluate stable **Silicon-based Chlorophyll analogs**. The project investigates whether swapping Carbon for Silicon in porphyrin macrocycles—and replacing the central Magnesium with Transition or Rare-Earth metals—can yield viable implementations for high-efficiency, low-cost organic photovoltaics (solar cells) and tandem architectures.

Key findings indicate that combining a Titanium (Ti) or Rare-Earth center (e.g., Ce, La) with a Silicon-Nitrogen (Si-N) backbone and Fluorine (F) passivation creates ultra-stable macrocycles. We demonstrate a theoretical design for a **>31% efficiency cheap tandem solar cell** pairing a 1.65 eV Ti-Si-N porphyrin with a standard 1.12 eV silicon bottom cell.

---

## Repository Structure & Methodology

The pipeline is split into five sequential Python scripts. They utilize `pymatgen` for structural generation, `ASE` for structural relaxation, and **CHGNet** (a universal machine learning potential) for thermodynamic calculations.

### 1. `01_build_chlorophylls.py` (Structural Generation)
**Purpose**: Generates 3D coordinates for simplified porphyrin cores.
- **Method**: Expands bounding geometry (Si-Si bonds are ~2.34 Å vs C-C 1.40 Å) and iterates through an elemental substitution matrix:
  - Backbone: `C` → `Si`
  - Pyrrole: `N` → `P`, `As`
  - Terminations: `H` → `F`, `Cl`
  - Central Metals: `Mg` → `Ti`, `La`, `Ce`, `Nd`, `Y`
- **Output**: 76 raw `.xyz` files in the `structures/` directory.

### 2. `02_stability_analysis.py` (Thermodynamic Screening)
**Purpose**: Evaluates the stability of the generated analogs.
- **Method**: Computes base Energy/Atom using the `CHGNet` ML potential, assesses bond dissociation energies (BDE) using heuristics, and calculates geometric strain (RMSE against ideal bonding).
- **Finding**: Direct `C` → `Si` substitution is highly unstable. Fluorine termination is virtually mandated for Si-porphyrins, drastically increasing the energy well depth.

### 3. `03_si_polymer_design.py` (Polymer Optimization)
**Purpose**: Minimizes energy states for viable analogs into synthesizable macrocycles/polymers.
- **Method**: Uses ASE's BFGS optimizer to adjust coordinates until forces hit a local minimum (`fmax < 0.05 eV/Å`). 
- **Finding**: Optimized `Ti-Phthalocyanine (TiPc-F₂)` exhibited the highest stability at -6.15 eV/atom.

### 4. `04_gnome_mattergen.py` (Database Cross-Referencing)
**Purpose**: Verifies the underlying chemistry against Google DeepMind's GNoME dataset.
- **Method**: Cross-references the calculated $E_{hull}$ of ternary systems (e.g., Ti-Si-N) via the Materials Project API.
- **Finding**: Confirmed `Ti₂SiN` and Rare-Earth ternaries (`La₂Si₂N₄`) exist as highly stable, known phases.

### 5. `05_solar_efficiency.py` (Photovoltaic Modeling)
**Purpose**: Calculates Shockley-Queisser (SQ) limits and realistic power conversion efficiencies (PCE).
- **Method**: Implements AM1.5G photon flux integration to derive $J_{sc}$, $V_{oc}$, and Fill Factor.
- **Finding**: Discovers a synergistic tandem pair: a 1.65 eV `Ti-Si-N` Porphyrin top cell with a commercial 1.12 eV c-Si bottom cell, estimated to yield realistic PCE >31% without use of toxic lead or expensive precursors.

---

## Installation & Usage
### Requirements
- Python 3.9+
- `pymatgen`
- `ase`
- `chgnet` (For ML Potential Energy and Optimization)
- `scipy`, `numpy`, `matplotlib`

### Running the pipeline
Execute the scripts in sequential order to replicate the structures, results, and tandem design. All optimized coordinates and graphical plots will be saved in their respective directories.

```bash
python 01_build_chlorophylls.py
python 02_stability_analysis.py
python 03_si_polymer_design.py
python 04_gnome_mattergen.py
python 05_solar_efficiency.py
```
