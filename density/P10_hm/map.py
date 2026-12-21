from pathlib import Path

import MDAnalysis as mda
import matplotlib.pyplot as plt
import numpy as np
from tqdm.auto import tqdm

root = Path("/media/hindol/Seagate_8TB/hindol/lysolipids")
prod = root / "hm/PPC_10/production"
u = mda.Universe(str(prod / "step6.8_equilibration_dry.tpr"),
                 str(prod / "trajs/mod/P10_hm_15us_final.xtc"))
leaflet = np.load(root / "ana_scripts/apl/P10_hm_lf.npy").ravel()

# The leaflet file follows this full headgroup selection in topology order.
heads = u.select_atoms("resname DAPC DPPC PPC and name PO4")
if len(leaflet) != len(heads) or not np.isin(leaflet, [-1, 1]).all():
    raise ValueError("Leaflet labels must match the full PO4 selection.")
is_ppc = heads.resnames == "PPC"
groups = [heads[is_ppc & (leaflet == side)] for side in (1, -1)]

bins = 150
edges = np.linspace(0, 1, bins + 1)
density = np.zeros((2, bins, bins))
frames = u.trajectory[10001:15001]
if len(frames) != 5000:
    raise ValueError("Expected frames 15001 through 20000.")

for ts in tqdm(frames):
    if not np.allclose(ts.dimensions[3:], 90):
        raise ValueError("Expected an orthorhombic box.")
    box_nm = ts.dimensions[:2] / 10.0
    bin_area_nm2 = np.prod(box_nm) / bins**2
    for i, group in enumerate(groups):
        xy_nm = group.positions[:, :2] / 10.0
        x, y = ((xy_nm / box_nm) % 1.0).T
        counts = np.histogram2d(x, y, bins=(edges, edges))[0]
        density[i] += counts / bin_area_nm2

density /= len(frames)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True,
                         constrained_layout=True)
for ax, rho, name, group in zip(axes, density, ("Upper", "Lower"), groups):
    image = ax.imshow(rho.T, origin="lower", extent=(0, 1, 0, 1),
                      vmin=0, vmax=density.max(), cmap="viridis", interpolation="gaussian")
    ax.set(title=f"{name} leaflet ({len(group)} PPC)", xlabel="x / Lx", aspect="equal")
axes[0].set_ylabel("y / Ly")
fig.colorbar(image, ax=axes, label="PPC number density (molecules/nm²)")
fig.savefig("P10_nd_PPC_density.png", dpi=300)
plt.show()

