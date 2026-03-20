#!/usr/bin/env python3
"""
03_si_polymer_design.py
=======================
Design stable silicon-based polymers with porphyrin-like structures.
Based on Step 2 results, the best Si-candidates use:
  - Ti, La, Ce, Nd, Y centers
  - Si-N or Si-P backbones
  - F or Cl termination for extra stability

We build and optimize:
  1. Silicon phthalocyanine (SiPc) — known stable
  2. Ti-porphyrin (TiP) with Si-N ring
  3. Rare-earth Si-porphyrin chains
  4. Polysilazane-linked porphyrin polymers
  5. Si-P backbone macrocycles (phosphasilazanes)
  6. Hybrid combinatorial: best element at each position

Uses CHGNet for energy + ASE for geometry optimization.
"""

import json, os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymatgen.core import Molecule, Structure, Lattice
from ase import Atoms
from ase.optimize import BFGS
from ase.constraints import FixAtoms

warnings.filterwarnings("ignore")

OUT_DIR = "polymer_results"
os.makedirs(OUT_DIR, exist_ok=True)


# ── Helper: Build an ASE Atoms object from pymatgen Molecule ──────────────────
def mol_to_ase(mol: Molecule, vacuum=12.0) -> Atoms:
    """Convert pymatgen Molecule to ASE Atoms in a box."""
    symbols = [str(s) for s in mol.species]
    positions = mol.cart_coords
    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.center(vacuum=vacuum)
    atoms.pbc = True
    return atoms


def mol_to_struct(mol: Molecule, vacuum=12.0) -> Structure:
    """Convert pymatgen Molecule to periodic Structure in a box."""
    cart = mol.cart_coords
    center = cart.mean(axis=0)
    extent = np.max(np.ptp(cart, axis=0))
    box = extent + vacuum * 2
    lattice = Lattice.cubic(box)
    shifted = cart - center + box / 2
    frac = lattice.get_fractional_coords(shifted)
    return Structure(lattice, [str(s) for s in mol.species], frac)


# ── Polymer builders ─────────────────────────────────────────────────────────
def build_silicon_phthalocyanine(center="Si", halogen="F"):
    """
    Silicon phthalocyanine (SiPc): 4 isoindole units linked by aza-bridges.
    Known stable compound with Si(IV) center.
    """
    species = [center]  # central Si
    coords = [[0.0, 0.0, 0.0]]

    # 4 N-aza bridge + 4 N-isoindole = 8 N atoms
    r_inner = 1.74 if center == "Si" else 2.10 if center == "Ti" else 2.50
    r_outer = r_inner + 1.40

    # Inner isoindole nitrogens (bonded to center)
    for i, ang in enumerate([0, 90, 180, 270]):
        theta = np.radians(ang)
        species.append("N")
        coords.append([r_inner * np.cos(theta), r_inner * np.sin(theta), 0.0])

    # Aza-bridge nitrogens (between isoindole units)
    for i, ang in enumerate([45, 135, 225, 315]):
        theta = np.radians(ang)
        species.append("N")
        coords.append([r_outer * np.cos(theta), r_outer * np.sin(theta), 0.0])

    # Si backbone atoms in each isoindole
    for ang in [0, 90, 180, 270]:
        theta = np.radians(ang)
        for dr in [0.7, 1.4]:
            r = r_inner + dr
            for dang in [-15, 15]:
                t2 = theta + np.radians(dang)
                species.append("Si")
                coords.append([r * np.cos(t2), r * np.sin(t2), 0.0])

        # Terminal halogens on outer Si atoms
        r_term = r_inner + 1.4 + 1.60
        for dang in [-15, 15]:
            t2 = theta + np.radians(dang)
            species.append(halogen)
            coords.append([r_term * np.cos(t2), r_term * np.sin(t2), 0.0])

    # Axial ligands on center
    ax_dist = 1.60 if halogen == "F" else 2.05
    species.extend([halogen, halogen])
    coords.extend([[0, 0, ax_dist], [0, 0, -ax_dist]])

    return Molecule(species, coords)


def build_ti_porphyrin_chain(n_units=3):
    """
    Ti-centered porphyrin units linked by Si-O-Si bridges.
    Creates a short polymer chain.
    """
    species = []
    coords = []
    spacing = 8.0  # Å between porphyrin units

    for unit in range(n_units):
        x_off = unit * spacing
        # Ti center
        species.append("Ti")
        coords.append([x_off, 0, 0])

        # 4 N atoms around Ti
        r_ti_n = 2.10
        for ang in [0, 90, 180, 270]:
            theta = np.radians(ang)
            species.append("N")
            coords.append([x_off + r_ti_n * np.cos(theta),
                          r_ti_n * np.sin(theta), 0])

        # 8 Si atoms (alpha positions)
        for ang in [45, 135, 225, 315]:
            theta = np.radians(ang)
            r = r_ti_n + 1.0
            species.append("Si")
            coords.append([x_off + r * np.cos(theta), r * np.sin(theta), 0])
            # Beta Si
            r2 = r + 1.5
            species.append("Si")
            coords.append([x_off + r2 * np.cos(theta), r2 * np.sin(theta), 0])

        # Bridging O between units (Si-O-Si)
        if unit < n_units - 1:
            species.append("O")
            coords.append([x_off + spacing / 2, 0, 0])

    # Terminal F on outer Si
    for i, (s, c) in enumerate(zip(species, coords)):
        if s == "Si":
            r = np.sqrt(c[1]**2 + c[2]**2)
            if r > 3.5:
                theta = np.arctan2(c[2], c[1])
                species.append("F")
                coords.append([c[0], c[1] + 1.6 * np.cos(theta + np.pi/2),
                              c[2] + 1.6 * np.sin(theta + np.pi/2)])

    return Molecule(species, coords)


def build_rare_earth_macrocycle(center="La", backbone="Si", hetero="N"):
    """
    Expanded porphyrin macrocycle sized for rare-earth centers.
    Uses larger ring to accommodate big RE ions.
    """
    species = [center]
    coords = [[0, 0, 0]]

    r_center = {"La": 2.55, "Ce": 2.52, "Nd": 2.48, "Y": 2.35}.get(center, 2.50)
    bb_len = 2.34 if backbone == "Si" else 1.40

    # 4 or 5 heteroatom ring (larger for RE)
    n_pyrroles = 5  # expanded porphyrin for large RE
    for i in range(n_pyrroles):
        ang = 2 * np.pi * i / n_pyrroles
        # Heteroatom
        species.append(hetero)
        coords.append([r_center * np.cos(ang), r_center * np.sin(ang), 0])

        # Two backbone atoms per pyrrole unit
        for sign in [-1, 1]:
            perp_ang = ang + sign * np.pi / (2 * n_pyrroles)
            r = r_center + bb_len * 0.8
            species.append(backbone)
            coords.append([r * np.cos(perp_ang), r * np.sin(perp_ang), 0])

    # Meso bridges between pyrrole units
    for i in range(n_pyrroles):
        ang = 2 * np.pi * (i + 0.5) / n_pyrroles
        r = r_center + bb_len * 0.6
        species.append(backbone)
        coords.append([r * np.cos(ang), r * np.sin(ang), 0])

    # Terminal H/F
    for i in range(len(species)):
        if species[i] == backbone:
            c = coords[i]
            r = np.sqrt(c[0]**2 + c[1]**2)
            ang = np.arctan2(c[1], c[0])
            h_dist = 1.48 if backbone == "Si" else 1.09
            species.append("H")
            coords.append([c[0] + h_dist * np.cos(ang),
                          c[1] + h_dist * np.sin(ang), 0])

    return Molecule(species, coords)


def build_polysilazane_chain(n_repeat=6, halogen="F"):
    """
    Polysilazane: -[SiH2-NH]n- chain.
    Linear polymer backbone relevant to chlorophyll ring structure.
    """
    species = []
    coords = []
    x = 0.0

    for i in range(n_repeat):
        # Si atom
        species.append("Si")
        coords.append([x, 0, 0])
        # H on Si (up/down)
        species.extend(["H", "H"])
        coords.extend([[x, 1.48, 0], [x, -1.48, 0]])

        x += 1.74  # Si-N bond

        # N atom
        species.append("N")
        coords.append([x, 0, 0])
        # H on N
        species.append("H")
        coords.append([x, 1.01, 0])

        x += 1.74  # N-Si bond

    # Terminal: replace last H with halogen for stability
    if len(species) > 2:
        species[-1] = halogen

    return Molecule(species, coords)


def build_phosphasilazane_macrocycle(center="Ti"):
    """
    Si-P macrocycle: phosphorus replacing nitrogen in the pyrrole positions.
    Larger ring accommodates Si-P bonds (~2.25 Å vs Si-N ~1.74 Å).
    """
    species = [center]
    coords = [[0, 0, 0]]

    r_center = 2.50 if center == "Ti" else 2.80
    si_p_len = 2.25

    for i in range(4):
        ang = 2 * np.pi * i / 4
        # P atom
        species.append("P")
        coords.append([r_center * np.cos(ang), r_center * np.sin(ang), 0])

        # Two Si alpha
        for sign in [-1, 1]:
            perp = ang + sign * np.pi / 8
            r = r_center + si_p_len * 0.7
            species.append("Si")
            coords.append([r * np.cos(perp), r * np.sin(perp), 0])

    # Meso Si bridges
    for i in range(4):
        ang = 2 * np.pi * (i + 0.5) / 4
        r = r_center + si_p_len * 0.5
        species.append("Si")
        coords.append([r * np.cos(ang), r * np.sin(ang), 0])

    # Terminal F
    for i in range(1, len(species)):
        if species[i] == "Si":
            c = coords[i]
            r = np.sqrt(c[0]**2 + c[1]**2)
            ang = np.arctan2(c[1], c[0])
            species.append("F")
            coords.append([c[0] + 1.60 * np.cos(ang),
                          c[1] + 1.60 * np.sin(ang), 0])

    return Molecule(species, coords)


# ── CHGNet optimization ──────────────────────────────────────────────────────
def optimize_with_chgnet(mol: Molecule, label: str, fmax=0.5, steps=50):
    """Optimize structure with CHGNet and return energy data."""
    try:
        from chgnet.model.dynamics import CHGNetCalculator

        atoms = mol_to_ase(mol, vacuum=10.0)
        calc = CHGNetCalculator()
        atoms.calc = calc

        e_before = atoms.get_potential_energy()
        f_before = np.max(np.linalg.norm(atoms.get_forces(), axis=1))

        # Optimize
        opt = BFGS(atoms, logfile=None)
        try:
            opt.run(fmax=fmax, steps=steps)
            converged = opt.converged()
        except Exception:
            converged = False

        e_after = atoms.get_potential_energy()
        f_after = np.max(np.linalg.norm(atoms.get_forces(), axis=1))

        # Save optimized structure
        from ase.io import write
        xyz_path = os.path.join(OUT_DIR, f"{label}_optimized.xyz")
        write(xyz_path, atoms)

        return {
            "label": label,
            "n_atoms": len(atoms),
            "e_before_eV": round(float(e_before), 4),
            "e_after_eV": round(float(e_after), 4),
            "e_per_atom_eV": round(float(e_after) / len(atoms), 4),
            "delta_e_eV": round(float(e_after - e_before), 4),
            "f_before_max": round(float(f_before), 4),
            "f_after_max": round(float(f_after), 4),
            "converged": converged,
            "xyz_file": xyz_path,
            "status": "OK",
        }
    except Exception as e:
        return {"label": label, "status": "ERROR", "error": str(e)}


# ── Vibrational analysis ─────────────────────────────────────────────────────
def vibrational_analysis(mol: Molecule, label: str):
    """Compute vibrational frequencies using finite differences + CHGNet."""
    try:
        from chgnet.model.dynamics import CHGNetCalculator
        from ase.vibrations import Vibrations

        atoms = mol_to_ase(mol, vacuum=10.0)
        calc = CHGNetCalculator()
        atoms.calc = calc

        vib_dir = os.path.join(OUT_DIR, f"vib_{label}")
        vib = Vibrations(atoms, name=vib_dir)
        vib.clean()
        vib.run()

        freqs = vib.get_frequencies()
        real_freqs = [f.real for f in freqs if abs(f.imag) < 1e-6 and f.real > 0]
        imag_freqs = [f for f in freqs if abs(f.imag) > 1e-6]

        vib.clean()

        return {
            "n_real_modes": len(real_freqs),
            "n_imaginary": len(imag_freqs),
            "is_minimum": len(imag_freqs) == 0,
            "lowest_real_cm1": round(min(real_freqs), 1) if real_freqs else 0,
            "highest_real_cm1": round(max(real_freqs), 1) if real_freqs else 0,
        }
    except Exception as e:
        return {"error": str(e), "is_minimum": None}


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 80)
    print("SILICON PORPHYRIN POLYMER DESIGN & OPTIMIZATION")
    print("=" * 80)

    polymers = {}

    # 1. Silicon Phthalocyanine
    print("\n1. Silicon Phthalocyanine (SiPc-F₂)")
    sipc = build_silicon_phthalocyanine("Si", "F")
    print(f"   Built: {sipc.composition.formula}, {len(sipc)} atoms")
    polymers["SiPc_F2"] = {"mol": sipc, "desc": "Silicon phthalocyanine with axial F"}

    # 2. Ti-Phthalocyanine
    print("\n2. Titanium Phthalocyanine (TiPc-F₂)")
    tipc = build_silicon_phthalocyanine("Ti", "F")
    print(f"   Built: {tipc.composition.formula}, {len(tipc)} atoms")
    polymers["TiPc_F2"] = {"mol": tipc, "desc": "Titanium phthalocyanine with axial F"}

    # 3. Ti-Porphyrin chain
    print("\n3. Ti-Porphyrin chain (3 units, Si-O-Si bridged)")
    ti_chain = build_ti_porphyrin_chain(3)
    print(f"   Built: {ti_chain.composition.formula}, {len(ti_chain)} atoms")
    polymers["Ti_porph_chain"] = {"mol": ti_chain, "desc": "Ti-porphyrin polymer chain"}

    # 4. Rare-earth macrocycles
    for re_el in ["La", "Ce", "Nd", "Y"]:
        print(f"\n4{re_el}. {re_el}-Si-N expanded macrocycle")
        re_mac = build_rare_earth_macrocycle(re_el, "Si", "N")
        print(f"   Built: {re_mac.composition.formula}, {len(re_mac)} atoms")
        polymers[f"{re_el}_SiN_macro"] = {"mol": re_mac,
                                          "desc": f"{re_el}-centered expanded Si-N macrocycle"}

    # 5. Polysilazane chain
    print("\n5. Polysilazane chain (-[SiH₂-NH]₆-F)")
    psa = build_polysilazane_chain(6, "F")
    print(f"   Built: {psa.composition.formula}, {len(psa)} atoms")
    polymers["polysilazane_6"] = {"mol": psa, "desc": "Polysilazane 6-mer with F terminal"}

    # 6. Phosphasilazane macrocycles
    for center in ["Ti", "La"]:
        print(f"\n6{center}. {center}-Phosphasilazane macrocycle")
        psm = build_phosphasilazane_macrocycle(center)
        print(f"   Built: {psm.composition.formula}, {len(psm)} atoms")
        polymers[f"{center}_SiP_macro"] = {"mol": psm,
                                           "desc": f"{center}-centered Si-P macrocycle with F termination"}

    # ── Optimize all with CHGNet ──
    print("\n" + "=" * 80)
    print("OPTIMIZING POLYMERS WITH CHGNet...")
    print("=" * 80)

    all_results = {}
    for name, pdata in polymers.items():
        print(f"\n  Optimizing {name}...")
        opt_result = optimize_with_chgnet(pdata["mol"], name)

        if opt_result["status"] == "OK":
            print(f"    Energy: {opt_result['e_per_atom_eV']:.4f} eV/atom "
                  f"(∆E = {opt_result['delta_e_eV']:.4f} eV)")
            print(f"    Force: {opt_result['f_before_max']:.2f} → {opt_result['f_after_max']:.2f} eV/Å")
            print(f"    Converged: {opt_result['converged']}")
        else:
            print(f"    ERROR: {opt_result.get('error', 'unknown')[:80]}")

        all_results[name] = {
            "description": pdata["desc"],
            "formula": str(pdata["mol"].composition.formula),
            "optimization": opt_result,
        }

    # ── Save results ──
    # Remove non-serializable items
    save_results = {}
    for k, v in all_results.items():
        save_results[k] = {
            "description": v["description"],
            "formula": v["formula"],
            "optimization": v["optimization"],
        }

    with open(os.path.join(OUT_DIR, "polymer_results.json"), "w") as f:
        json.dump(save_results, f, indent=2)

    # ── Summary plot ──
    ok_results = {k: v for k, v in all_results.items()
                  if v["optimization"]["status"] == "OK"}

    if ok_results:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

        labels = sorted(ok_results.keys(),
                       key=lambda x: ok_results[x]["optimization"]["e_per_atom_eV"])
        e_vals = [ok_results[l]["optimization"]["e_per_atom_eV"] for l in labels]
        f_vals = [ok_results[l]["optimization"]["f_after_max"] for l in labels]

        colors = []
        for l in labels:
            if "Ti" in l: colors.append("#e74c3c")
            elif "La" in l or "Ce" in l or "Nd" in l or "Y" in l: colors.append("#3498db")
            elif "poly" in l: colors.append("#2ecc71")
            else: colors.append("#9b59b6")

        ax1.barh(range(len(labels)), e_vals, color=colors, edgecolor="white", height=0.7)
        ax1.set_yticks(range(len(labels)))
        ax1.set_yticklabels(labels, fontsize=10)
        ax1.set_xlabel("Energy per Atom (eV)", fontsize=12)
        ax1.set_title("Polymer Design — CHGNet Energy (lower = more stable)",
                      fontsize=14, fontweight="bold")
        ax1.invert_yaxis()
        ax1.axvline(x=0, color="gray", linestyle="--", alpha=0.5)

        ax2.barh(range(len(labels)), f_vals, color=colors, edgecolor="white", height=0.7)
        ax2.set_yticks(range(len(labels)))
        ax2.set_yticklabels(labels, fontsize=10)
        ax2.set_xlabel("Max Force After Optimization (eV/Å)", fontsize=12)
        ax2.set_title("Residual Forces (lower = closer to equilibrium)",
                      fontsize=14, fontweight="bold")
        ax2.invert_yaxis()

        plt.tight_layout()
        plot_path = os.path.join(OUT_DIR, "polymer_comparison.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved to {plot_path}")

    # ── Ranked table ──
    print("\n" + "=" * 80)
    print("POLYMER STABILITY RANKING (CHGNet Energy per Atom)")
    print("-" * 80)
    print(f"{'Rank':>4}  {'Name':<25}  {'Formula':<30}  {'eV/atom':>10}  {'Max F':>8}  {'Conv':>5}")
    print("-" * 80)

    for rank, l in enumerate(labels, 1):
        r = ok_results[l]["optimization"]
        print(f"{rank:>4}  {l:<25}  {ok_results[l]['formula']:<30}  "
              f"{r['e_per_atom_eV']:>10.4f}  {r['f_after_max']:>8.2f}  "
              f"{'✓' if r['converged'] else '✗':>5}")

    print("=" * 80)

    return all_results


if __name__ == "__main__":
    main()
