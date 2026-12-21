"""PPC number density for P7/P10 (columns) and nd/hm (rows)."""
from pathlib import Path

import MDAnalysis as mda
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/media/hindol/Seagate_8TB/hindol/lysolipids")
BINS = 150
CONDITIONS = ("nd", "hm")
LEVELS = ("P7", "P10")


def density_maps(level, condition):
    system = f"{level}_{condition}"
    production = ROOT / condition / {"P7": "PPC_07", "P10": "PPC_10"}[level] / "production"
    first, stop, length = (15001, 20001, "20us") if condition == "nd" else (10001, 15001, "15us")
    xtc = production / "trajs/mod" / f"{system}_{length}_final.xtc"
    u = mda.Universe(str(production / "step6.8_equilibration_dry.tpr"), str(xtc))
    labels = np.load(ROOT / "ana_scripts/apl" / f"{system}_lf.npy").ravel()
    heads = u.select_atoms("resname DAPC DPPC PPC and name PO4")
    if len(labels) != len(heads) or not np.isin(labels, (-1, 1)).all():
        raise ValueError(f"{system}: leaflet labels must match the full PO4 selection")
    ppc = heads.resnames == "PPC"
    groups = [heads[ppc & (labels == side)] for side in (1, -1)]
    edges = np.linspace(0, 1, BINS + 1)
    rho = np.zeros((2, BINS, BINS))
    with u.trajectory:
        frames = u.trajectory[first:stop]
        if len(frames) != stop - first:
            raise ValueError(f"{system}: expected {stop-first} frames")
        for ts in frames:
            if not np.allclose(ts.dimensions[3:], 90):
                raise ValueError(f"{system}: expected orthorhombic box")
            box_nm = ts.dimensions[:2] / 10.0
            area = np.prod(box_nm) / BINS**2
            for i, group in enumerate(groups):
                frac = ((group.positions[:, :2] / 10.0) / box_nm) % 1.0
                rho[i] += np.histogram2d(*frac.T, bins=(edges, edges))[0] / area
    print(f"{system}: averaged {stop-first} frames", flush=True)
    return rho / (stop - first)


@plt.rc_context({"font.family": "Arial", "mathtext.fontset": "custom",
                 "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
def plot_leaflet(maps, index, leaflet, vmax):
    fig = plt.figure(figsize=(8.1, 7.15))
    grid = fig.add_gridspec(2, 2, left=.153, right=.83, bottom=.108, top=.855,
                            wspace=.075, hspace=.09)
    for row, condition in enumerate(CONDITIONS):
        for col, level in enumerate(LEVELS):
            ax = fig.add_subplot(grid[row, col])
            ax.set_box_aspect(1)
            image = ax.imshow(maps[level, condition][index].T, origin="lower",
                              extent=(0, 1, 0, 1), vmin=0, vmax=vmax, cmap="viridis",
                              interpolation="gaussian", aspect="equal")
            ax.set(xticks=(0, .5, 1), yticks=(0, .5, 1))
            ax.tick_params(labelbottom=row == 1, labelleft=col == 0, labelsize=9)
            plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")
            if row == 0:
                ax.set_title(level, fontsize=14, weight="semibold", pad=10)
            if col == 0:
                ax.text(-.25, .5, condition, transform=ax.transAxes, ha="right",
                        va="center", fontsize=14, weight="semibold")
    fig.text(.153, .948, f"PPC density · {leaflet} leaflet", fontsize=19, weight="semibold")
    fig.text(.495, .036, r"$x/L_x$", ha="center", fontsize=12)
    fig.text(.045, .484, r"$y/L_y$", rotation=90, va="center", fontsize=12)
    cax = fig.add_axes([.867, .22, .021, .52])
    fig.colorbar(image, cax=cax, label="PPC number density (molecules/nm²)")
    output = Path(f"PPC_density_{leaflet.lower()}_four_panel.png")
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)
    print(output.resolve(), flush=True)


if __name__ == "__main__":
    maps = {(level, condition): density_maps(level, condition)
            for condition in CONDITIONS for level in LEVELS}
    vmax = max(rho.max() for rho in maps.values())
    for index, leaflet in enumerate(("Upper", "Lower")):
        plot_leaflet(maps, index, leaflet, vmax)
