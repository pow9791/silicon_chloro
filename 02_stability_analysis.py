#!/usr/bin/env python3
"""
02_stability_analysis.py
========================
Assess thermodynamic stability of all porphyrin variants using:
  1. CHGNet universal ML potential — energy, forces, stress
  2. Bond-energy heuristic model — sum of tabulated bond energies
  3. Geometric strain analysis — deviation from ideal bond lengths

Generates comparison plots and a ranked stability table.
"""

import json, os, glob, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymatgen.core import Molecule, Structure, Lattice

warnings.filterwarnings("ignore")

STRUCT_DIR = "structures"
OUT_DIR = "stability_results"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Tabulated bond dissociation energies (kJ/mol) ────────────────────────────
# Used for heuristic stability estimate
BDE = {
    ("C","C"):  346, ("C","N"):  305, ("C","O"):  358, ("C","H"):  411,
    ("C","S"):  272, ("C","Se"): 234, ("C","F"):  485, ("C","Cl"): 339,
    ("Si","Si"): 226, ("Si","N"): 355, ("Si","O"): 452, ("Si","H"): 318,
    ("Si","P"): 290, ("Si","As"): 240, ("Si","S"): 360, ("Si","Se"): 285,
    ("Si","F"): 565, ("Si","Cl"): 416,
    ("N","H"):  386, ("P","H"):  322, ("As","H"): 274,
    ("O","H"):  459, ("S","H"):  363, ("Se","H"): 305,
    ("Ti","N"): 476, ("Ti","O"): 672, ("Ti","S"): 418,
    ("La","N"): 519, ("Ce","N"): 527, ("Nd","N"): 471,
    ("Y","N"):  477, ("Y","O"):  715,
    ("Mg","N"): 220, ("Mg","O"): 394,
    ("La","O"): 799, ("Ce","O"): 795, ("Nd","O"): 703,
    ("Ti","P"): 290, ("La","P"): 350, ("La","S"): 573,
    ("Ti","As"): 260, ("Ti","Se"): 318,
}

def get_bde(a, b):
    return BDE.get((a, b)) or BDE.get((b, a)) or 200  # default fallback


def bond_energy_heuristic(mol: Molecule) -> dict:
    """Estimate total bond energy from distance-based bond detection + BDE table."""
    dm = mol.distance_matrix
    n = len(mol)
    total_be = 0.0
    bond_count = 0
    bond_details = []

    for i in range(n):
        for j in range(i + 1, n):
            d = dm[i][j]
            si = str(mol[i].specie)
            sj = str(mol[j].specie)
            # Adaptive bond threshold
            max_bond = 3.2
            if si in ("H", "F", "Cl") or sj in ("H", "F", "Cl"):
                max_bond = 2.2
            if d < max_bond:
                bde = get_bde(si, sj)
                total_be += bde
                bond_count += 1
                bond_details.append({"pair": f"{si}-{sj}", "dist": round(d, 3), "bde": bde})

    return {
        "total_bond_energy_kJ": round(total_be, 1),
        "per_atom_kJ": round(total_be / n, 1) if n > 0 else 0,
        "bond_count": bond_count,
        "bond_details": bond_details[:15],  # sample
    }


def geometric_strain(mol: Molecule) -> dict:
    """Compute strain as deviation from ideal bond lengths."""
    from collections import defaultdict

    IDEAL = {
        ("C","C"): 1.40, ("C","N"): 1.37, ("C","H"): 1.09, ("C","O"): 1.43,
        ("Si","Si"): 2.34, ("Si","N"): 1.74, ("Si","P"): 2.25, ("Si","As"): 2.38,
        ("Si","H"): 1.48, ("Si","F"): 1.60, ("Si","Cl"): 2.05, ("Si","O"): 1.63,
        ("Si","S"): 2.14, ("Si","Se"): 2.32,
        ("Ti","N"): 2.10, ("La","N"): 2.55, ("Ce","N"): 2.52, ("Nd","N"): 2.48,
        ("Y","N"): 2.35, ("Mg","N"): 2.07,
        ("Ti","P"): 2.50, ("Ti","As"): 2.60,
        ("N","H"): 1.01, ("P","H"): 1.42, ("As","H"): 1.52,
        ("O","H"): 0.96, ("S","H"): 1.34, ("Se","H"): 1.47,
        ("C","F"): 1.35, ("C","Cl"): 1.77, ("C","S"): 1.82,
        ("Ti","O"): 1.94, ("Ti","S"): 2.30, ("Ti","Se"): 2.45,
        ("La","O"): 2.40, ("La","P"): 2.80, ("La","S"): 2.85,
    }

    def get_ideal(a, b):
        return IDEAL.get((a, b)) or IDEAL.get((b, a)) or 2.0

    dm = mol.distance_matrix
    n = len(mol)
    strains = []
    strain_by_type = defaultdict(list)

    for i in range(n):
        for j in range(i + 1, n):
            d = dm[i][j]
            si, sj = str(mol[i].specie), str(mol[j].specie)
            max_bond = 2.2 if (si in ("H","F","Cl") or sj in ("H","F","Cl")) else 3.2
            if d < max_bond:
                ideal = get_ideal(si, sj)
                strain = abs(d - ideal) / ideal
                strains.append(strain)
                pair_key = f"{min(si,sj)}-{max(si,sj)}"
                strain_by_type[pair_key].append(strain)

    return {
        "mean_strain": round(float(np.mean(strains)), 4) if strains else 0,
        "max_strain": round(float(np.max(strains)), 4) if strains else 0,
        "strain_by_type": {k: round(float(np.mean(v)), 4) for k, v in strain_by_type.items()},
    }


def chgnet_energy(mol: Molecule) -> dict:
    """
    Use CHGNet to compute energy for the structure.
    CHGNet needs a periodic Structure, so we put the molecule in a large box.
    """
    try:
        from chgnet.model.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator

        # Put molecule in a large box (vacuum padding)
        cart_coords = mol.cart_coords
        center = cart_coords.mean(axis=0)
        max_extent = np.max(np.ptp(cart_coords, axis=0))
        box_size = max_extent + 15.0  # 15 Å vacuum

        lattice = Lattice.cubic(box_size)
        frac_coords = lattice.get_fractional_coords(cart_coords - center + box_size / 2)
        species = [str(s) for s in mol.species]

        struct = Structure(lattice, species, frac_coords)

        model = CHGNet.load()
        prediction = model.predict_structure(struct)

        energy = float(prediction["e"])
        forces = prediction["f"]
        max_force = float(np.max(np.linalg.norm(forces, axis=1)))
        mean_force = float(np.mean(np.linalg.norm(forces, axis=1)))

        return {
            "chgnet_energy_eV": round(energy, 4),
            "chgnet_energy_per_atom_eV": round(energy / len(mol), 4),
            "max_force_eV_A": round(max_force, 4),
            "mean_force_eV_A": round(mean_force, 4),
            "status": "OK",
        }

    except Exception as e:
        return {"status": "ERROR", "error": str(e)}


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Load build summary
    with open(os.path.join(STRUCT_DIR, "build_summary.json")) as f:
        build_data = json.load(f)

    results = {}
    print("Running stability analysis...")
    print("=" * 90)

    # Deduplicate: only analyze unique combos (use Chl_a as representative)
    unique_labels = [k for k in build_data.keys() if k.startswith("Chl_a_")]

    for label in sorted(unique_labels):
        info = build_data[label]
        if info["status"] != "OK":
            continue

        xyz_file = info["xyz_file"]
        mol = Molecule.from_file(xyz_file)
        combo = info["substitution"]

        short_label = label.replace("Chl_a_", "")
        print(f"\n  Analyzing {short_label} ({mol.composition.formula})...")

        # 1. Bond energy heuristic
        be = bond_energy_heuristic(mol)
        print(f"    Bond energy: {be['total_bond_energy_kJ']} kJ/mol "
              f"({be['per_atom_kJ']} kJ/atom), {be['bond_count']} bonds")

        # 2. Geometric strain
        gs = geometric_strain(mol)
        print(f"    Strain: mean={gs['mean_strain']}, max={gs['max_strain']}")

        # 3. CHGNet energy
        chg = chgnet_energy(mol)
        if chg["status"] == "OK":
            print(f"    CHGNet: {chg['chgnet_energy_per_atom_eV']} eV/atom, "
                  f"max_force={chg['max_force_eV_A']} eV/Å")
        else:
            print(f"    CHGNet: {chg.get('error', 'failed')[:80]}")

        results[short_label] = {
            "substitution": combo,
            "formula": str(mol.composition.formula),
            "bond_energy": be,
            "geometric_strain": gs,
            "chgnet": chg,
        }

    # ── Save results ──
    with open(os.path.join(OUT_DIR, "stability_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ── Generate comparison plots ──
    labels_sorted = sorted(results.keys(),
                           key=lambda x: results[x]["bond_energy"]["per_atom_kJ"],
                           reverse=True)

    # Plot 1: Bond energy per atom
    fig, axes = plt.subplots(3, 1, figsize=(14, 16))

    be_vals = [results[l]["bond_energy"]["per_atom_kJ"] for l in labels_sorted]
    colors = ["#2ecc71" if "CN" in l else "#e74c3c" if "SiN" in l else
              "#3498db" if "SiP" in l else "#9b59b6" for l in labels_sorted]
    axes[0].barh(range(len(labels_sorted)), be_vals, color=colors, edgecolor="white")
    axes[0].set_yticks(range(len(labels_sorted)))
    axes[0].set_yticklabels(labels_sorted, fontsize=8)
    axes[0].set_xlabel("Bond Energy per Atom (kJ/mol)", fontsize=11)
    axes[0].set_title("Heuristic Bond Energy (higher = more stable)", fontsize=13, fontweight="bold")
    axes[0].invert_yaxis()

    # Plot 2: Geometric strain
    strain_vals = [results[l]["geometric_strain"]["mean_strain"] for l in labels_sorted]
    axes[1].barh(range(len(labels_sorted)), strain_vals, color=colors, edgecolor="white")
    axes[1].set_yticks(range(len(labels_sorted)))
    axes[1].set_yticklabels(labels_sorted, fontsize=8)
    axes[1].set_xlabel("Mean Geometric Strain", fontsize=11)
    axes[1].set_title("Geometric Strain (lower = less distorted)", fontsize=13, fontweight="bold")
    axes[1].invert_yaxis()

    # Plot 3: CHGNet energy per atom (if available)
    chg_labels = [l for l in labels_sorted if results[l]["chgnet"]["status"] == "OK"]
    if chg_labels:
        chg_vals = [results[l]["chgnet"]["chgnet_energy_per_atom_eV"] for l in chg_labels]
        chg_colors = ["#2ecc71" if "CN" in l else "#e74c3c" if "SiN" in l else
                      "#3498db" if "SiP" in l else "#9b59b6" for l in chg_labels]
        axes[2].barh(range(len(chg_labels)), chg_vals, color=chg_colors, edgecolor="white")
        axes[2].set_yticks(range(len(chg_labels)))
        axes[2].set_yticklabels(chg_labels, fontsize=8)
        axes[2].set_xlabel("CHGNet Energy per Atom (eV)", fontsize=11)
        axes[2].set_title("CHGNet ML Potential Energy (lower = more stable)", fontsize=13, fontweight="bold")
        axes[2].invert_yaxis()
    else:
        axes[2].text(0.5, 0.5, "CHGNet data not available", ha="center", va="center",
                     fontsize=14, transform=axes[2].transAxes)
        axes[2].set_title("CHGNet Energy", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plot_path = os.path.join(OUT_DIR, "stability_comparison.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"\n\nPlot saved to {plot_path}")

    # ── Ranked summary ──
    print("\n" + "=" * 90)
    print("STABILITY RANKING (by heuristic bond energy per atom, descending)")
    print("-" * 90)
    print(f"{'Rank':>4}  {'Label':<30}  {'BE/atom':>10}  {'Strain':>8}  {'CHGNet eV/at':>14}")
    print("-" * 90)

    for rank, l in enumerate(labels_sorted, 1):
        r = results[l]
        chg_str = (f"{r['chgnet']['chgnet_energy_per_atom_eV']:>14.4f}"
                   if r["chgnet"]["status"] == "OK" else "          N/A")
        print(f"{rank:>4}  {l:<30}  {r['bond_energy']['per_atom_kJ']:>10.1f}  "
              f"{r['geometric_strain']['mean_strain']:>8.4f}  {chg_str}")

    print("=" * 90)
    print(f"Results saved to {OUT_DIR}/")

    return results


if __name__ == "__main__":
    main()
