#!/usr/bin/env python3
"""
01_build_chlorophylls.py
========================
Build chlorophyll porphyrin-core structures and generate elemental-substitution
variants: C→Si, N→P/As, O→S/Se, H→F/Cl, Mg→Ti/La/Ce/Nd/Y.

Outputs XYZ files + a JSON summary of all structures and metrics.
"""

import json, os, itertools
import numpy as np
from pymatgen.core import Molecule

OUT_DIR = "structures"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Reference bond lengths (Å) ───────────────────────────────────────────────
BOND_LENGTHS = {
    ("C", "C"):  1.40,  ("C", "N"):  1.37,  ("C", "H"):  1.09,
    ("C", "O"):  1.43,  ("N", "H"):  1.01,
    ("Si", "Si"): 2.34, ("Si", "N"): 1.74,  ("Si", "P"): 2.25,
    ("Si", "As"): 2.38, ("Si", "H"): 1.48,  ("Si", "F"): 1.60,
    ("Si", "Cl"): 2.05, ("Si", "O"): 1.63,  ("Si", "S"): 2.14,
    ("Si", "Se"): 2.32,
    ("Ti", "N"): 2.10,  ("Ti", "P"): 2.50,  ("Ti", "As"): 2.60,
    ("La", "N"): 2.55,  ("Ce", "N"): 2.52,  ("Nd", "N"): 2.48,
    ("Y",  "N"): 2.35,
    ("P", "H"):  1.42,  ("As", "H"): 1.52,
    ("P", "P"):  2.21,  ("As", "As"): 2.42,
    ("S", "H"):  1.34,  ("Se", "H"): 1.47,
}

def get_bond_len(a, b):
    """Look up ideal bond length, trying both orderings."""
    return BOND_LENGTHS.get((a, b)) or BOND_LENGTHS.get((b, a)) or 1.80


# ── Porphyrin core builder (simplified 24-atom macrocycle) ────────────────────
def build_porphyrin_core(center="Mg", backbone="C", pyrrole_hetero="N",
                         periph_h="H", keto_atom="O"):
    """
    Build a simplified porphyrin (porphine) core:
      - 4 pyrrole rings fused into one macrocycle
      - Central metal ion
      - 20 backbone atoms (C→Si), 4 heteroatoms (N→P/As)
      - 12 peripheral H (H→F/Cl), optional keto O (O→S/Se)

    Returns a pymatgen Molecule.
    """
    bb = backbone   # backbone element (C or Si)
    nh = pyrrole_hetero  # N or P or As
    ph = periph_h   # H, F, or Cl
    ko = keto_atom   # O, S, or Se

    # Scale factor: ratio of new bond length to C-N reference
    bb_nh_len = get_bond_len(bb, nh)
    bb_bb_len = get_bond_len(bb, bb)
    center_nh_len = get_bond_len(center, nh)
    bb_ph_len = get_bond_len(bb, ph)

    # Base C-porphyrin ring radius is ~2.04 Å (center to N)
    base_cn = 1.37
    base_cc = 1.40
    base_radius = 2.04

    scale = bb_nh_len / base_cn  # scale all distances

    # ── Build in xy-plane ──
    # 4 nitrogen-equivalent positions at 90° intervals
    species = []
    coords = []

    # Center metal
    species.append(center)
    coords.append([0.0, 0.0, 0.0])

    # 4 pyrrole rings, each: N + 4 backbone C (alpha, beta, beta, alpha)
    angles_deg = [0, 90, 180, 270]  # 4-fold symmetry

    for i, ang in enumerate(angles_deg):
        theta = np.radians(ang)
        ct, st = np.cos(theta), np.sin(theta)

        r_n = center_nh_len
        # Pyrrole nitrogen
        n_pos = np.array([r_n * ct, r_n * st, 0.0])
        species.append(nh)
        coords.append(n_pos.tolist())

        # Alpha carbons (bonded to N)
        for sign in [-1, 1]:
            perp = np.array([-st * sign, ct * sign, 0.0])
            alpha_pos = n_pos + bb_nh_len * perp * 0.6 + bb_nh_len * np.array([ct, st, 0.0]) * 0.4
            species.append(bb)
            coords.append(alpha_pos.tolist())

            # Beta carbon (outer edge of pyrrole)
            beta_pos = alpha_pos + bb_bb_len * np.array([ct, st, 0.0]) * 0.8
            species.append(bb)
            coords.append(beta_pos.tolist())

            # Peripheral H on beta
            h_pos = beta_pos + bb_ph_len * np.array([ct, st, 0.0])
            species.append(ph)
            coords.append(h_pos.tolist())

    # Meso carbons (bridging between pyrrole rings)
    meso_angles = [45, 135, 225, 315]
    for ang in meso_angles:
        theta = np.radians(ang)
        r_meso = (center_nh_len + bb_nh_len) * 0.95
        pos = np.array([r_meso * np.cos(theta), r_meso * np.sin(theta), 0.0])
        species.append(bb)
        coords.append(pos.tolist())

        # H on meso
        h_pos = pos + bb_ph_len * np.array([np.cos(theta), np.sin(theta), 0.0])
        species.append(ph)
        coords.append(h_pos.tolist())

    # Add keto groups (chlorophyll-specific: one keto on ring V)
    keto_pos = np.array([center_nh_len * 1.8, 0.0, 0.0])
    species.append(ko)
    coords.append(keto_pos.tolist())

    return Molecule(species, coords)


# ── Chlorophyll variants ──────────────────────────────────────────────────────
# Chlorophyll a/b/d/f differ mainly in peripheral substituents;
# we model the core macrocycle and note the chemical distinction.
CHLOROPHYLL_TYPES = {
    "Chl_a": {"desc": "Chlorophyll a — methyl at C7, vinyl at C3"},
    "Chl_b": {"desc": "Chlorophyll b — formyl at C7 instead of methyl"},
    "Chl_d": {"desc": "Chlorophyll d — formyl at C3 instead of vinyl"},
    "Chl_f": {"desc": "Chlorophyll f — formyl at C2"},
}

# ── Substitution matrix ──────────────────────────────────────────────────────
SUBSTITUTIONS = {
    "center":       ["Mg", "Ti", "La", "Ce", "Nd", "Y"],
    "backbone":     ["C", "Si"],
    "pyrrole_hetero": ["N", "P", "As"],
    "periph_h":     ["H", "F", "Cl"],
    "keto_atom":    ["O", "S", "Se"],
}

def compute_metrics(mol: Molecule) -> dict:
    """Compute basic structural metrics for a molecule."""
    dm = mol.distance_matrix
    n = len(mol)

    # Find bonds (distance < 3.0 Å between non-H heavy atoms, < 2.0 for H)
    bonds = []
    for i in range(n):
        for j in range(i + 1, n):
            d = dm[i][j]
            thresh = 2.0 if ("H" in [str(mol[i].specie), str(mol[j].specie)] or
                             "F" in [str(mol[i].specie), str(mol[j].specie)] or
                             "Cl" in [str(mol[i].specie), str(mol[j].specie)]) else 3.2
            if d < thresh:
                bonds.append({
                    "atoms": f"{mol[i].specie}-{mol[j].specie}",
                    "length": round(d, 3)
                })

    # Planarity: std of z-coordinates
    z_vals = [c[2] for c in mol.cart_coords]
    planarity_dev = float(np.std(z_vals))

    return {
        "n_atoms":        n,
        "formula":        str(mol.composition.formula),
        "bond_count":     len(bonds),
        "avg_bond_len":   round(np.mean([b["length"] for b in bonds]), 3) if bonds else 0,
        "planarity_std":  round(planarity_dev, 4),
        "bonds_sample":   bonds[:10],
    }


# ── Main: generate key combinations ──────────────────────────────────────────
def main():
    results = {}

    # We don't run *all* 6×2×3×3×3 = 324 combos — pick scientifically-motivated ones
    key_combos = [
        # Original carbon chlorophyll
        {"center": "Mg", "backbone": "C",  "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "O"},
        # Direct C→Si
        {"center": "Mg", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "O"},
        # Si backbone + Ti center
        {"center": "Ti", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "O"},
        # Si backbone + rare earths
        {"center": "La", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "O"},
        {"center": "Ce", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "O"},
        {"center": "Nd", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "O"},
        {"center": "Y",  "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "O"},
        # Si + P pyrrole
        {"center": "Ti", "backbone": "Si", "pyrrole_hetero": "P",  "periph_h": "H",  "keto_atom": "O"},
        {"center": "La", "backbone": "Si", "pyrrole_hetero": "P",  "periph_h": "H",  "keto_atom": "S"},
        # Si + As pyrrole
        {"center": "Ti", "backbone": "Si", "pyrrole_hetero": "As", "periph_h": "H",  "keto_atom": "Se"},
        # Si + F-terminated
        {"center": "Ti", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "F",  "keto_atom": "O"},
        {"center": "Ce", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "F",  "keto_atom": "S"},
        # Si + Cl-terminated
        {"center": "Ti", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "Cl", "keto_atom": "O"},
        # Si + S keto
        {"center": "Ti", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "S"},
        # Si + Se keto
        {"center": "Ti", "backbone": "Si", "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "Se"},
        # Full exotic: Si-P-Ti-F-S
        {"center": "Ti", "backbone": "Si", "pyrrole_hetero": "P",  "periph_h": "F",  "keto_atom": "S"},
        # Nd full exotic
        {"center": "Nd", "backbone": "Si", "pyrrole_hetero": "P",  "periph_h": "F",  "keto_atom": "Se"},
        # Y full exotic
        {"center": "Y",  "backbone": "Si", "pyrrole_hetero": "As", "periph_h": "Cl", "keto_atom": "S"},
        # Carbon backbone with Ti center (for comparison)
        {"center": "Ti", "backbone": "C",  "pyrrole_hetero": "N",  "periph_h": "H",  "keto_atom": "O"},
    ]

    print(f"Building {len(key_combos)} porphyrin variants × {len(CHLOROPHYLL_TYPES)} chlorophyll types...")
    print("=" * 80)

    for chl_name, chl_info in CHLOROPHYLL_TYPES.items():
        for combo in key_combos:
            label = f"{chl_name}_{combo['center']}_{combo['backbone']}{combo['pyrrole_hetero']}_{combo['periph_h']}_{combo['keto_atom']}"

            try:
                mol = build_porphyrin_core(**combo)
                metrics = compute_metrics(mol)

                # Save XYZ
                xyz_path = os.path.join(OUT_DIR, f"{label}.xyz")
                mol.to(filename=xyz_path)

                results[label] = {
                    "chlorophyll": chl_name,
                    "substitution": combo,
                    "metrics": metrics,
                    "xyz_file": xyz_path,
                    "status": "OK",
                }

                print(f"  ✓ {label}: {metrics['n_atoms']} atoms, "
                      f"avg bond {metrics['avg_bond_len']} Å, "
                      f"planarity σ={metrics['planarity_std']} Å")

            except Exception as e:
                results[label] = {
                    "chlorophyll": chl_name,
                    "substitution": combo,
                    "status": "ERROR",
                    "error": str(e),
                }
                print(f"  ✗ {label}: {e}")

    # Save summary JSON
    summary_path = os.path.join(OUT_DIR, "build_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'=' * 80}")
    print(f"Built {sum(1 for v in results.values() if v['status'] == 'OK')} / {len(results)} structures")
    print(f"Summary written to {summary_path}")
    print(f"XYZ files in {OUT_DIR}/")

    return results


if __name__ == "__main__":
    main()
