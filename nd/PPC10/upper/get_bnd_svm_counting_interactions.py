"""Count interfacial Lo–Ld pairs from the raw SVM boundary; write one value per frame."""

import argparse
from pathlib import Path
import math
import MDAnalysis as mda
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as Contour
import numpy as np
from scipy.spatial import cKDTree
from sklearn import svm
from tqdm import tqdm as tq

# Edit these settings and the original coordinate corrections below for each system.
start_frame = 15001
end_frame = 20001  # exclusive
# The original new_frames receive their coordinate corrections in count_frame().
excluded_frames = {17639,18594}
top_file = Path("../../../../../nd/PPC_10/production/step6.8_equilibration_dry.tpr")
xtc_file = Path("../../../../../nd/PPC_10/production/trajs/mod/P10_nd_20us_final.xtc")
cutoff_nm = 1.1
svm_gamma = 0.1


def count_interaction_sites(raw_xy, labels, boundary_xy, box_nm):
    """Count distinct Lo–Ld pairs whose shortest periodic segment crosses the contour."""
    lo, ld = raw_xy[labels == 0], raw_xy[labels == 1]
    lo_tree = cKDTree(lo % box_nm, boxsize=box_nm)
    ld_tree = cKDTree(ld % box_nm, boxsize=box_nm)
    pairs = lo_tree.sparse_distance_matrix(ld_tree, cutoff_nm, output_type="ndarray")
    a, b = lo[pairs["i"]], ld[pairs["j"]]
    delta = b - a
    delta -= box_nm * np.rint(delta / box_nm)

    # Place each candidate segment in the image occupied by this closed domain.
    if np.any(np.ptp(boundary_xy, axis=0) + cutoff_nm >= box_nm):
        raise ValueError("contour is too wide for a unique periodic image")
    center = (boundary_xy.min(axis=0) + boundary_xy.max(axis=0)) / 2
    midpoint = a + delta / 2
    a = a + box_nm * np.rint((center - midpoint) / box_nm)
    boundary = Contour(boundary_xy, closed=True)
    return sum(boundary.intersects_path(Contour([p, q]), filled=False)
               for p, q in zip(a, a + delta))


def count_frame(filename, frame_no, box_nm):
    xy_idn = np.loadtxt(filename, ndmin=2)
    if (xy_idn.shape[1] != 3 or not np.isfinite(xy_idn).all()
            or not np.array_equal(np.unique(xy_idn[:, 2]), [0, 1])):
        raise ValueError("expected finite x, y coordinates and both lipid labels 0 and 1")
    raw_xy = xy_idn[:, :2].copy()  # Keep physical PO4 positions before SVM shifts.
    x_idn = xy_idn[:, 0]
    y_idn = xy_idn[:, 1]
    Lx = np.max(x_idn) - np.min(x_idn)
    Ly = np.max(y_idn) - np.min(y_idn)
    
    if np.isin(frame_no,np.array([16989,17033])) == True:
        for i in range(len(y_idn)):
            if y_idn[i] <= 4: #360 for frames between 1000-1100 . for rest 330
                y_idn[i] = np.mod(y_idn[i] - 4, Ly)

    if np.isin(frame_no,np.array([15198])) == True:
        for i in range(len(x_idn)):
            if x_idn[i] <= 2: #360 for frames between 1000-1100 . for rest 330
                x_idn[i] = np.mod(x_idn[i] - 2, Lx)

    if np.isin(frame_no,np.array([18126])) == True:
        for i in range(len(y_idn)):
            if y_idn[i] >= 45: #360 for frames between 1000-1100 . for rest 330
                y_idn[i] = y_idn[i] - np.max(y_idn)

    if (frame_no > 15006) & (frame_no < 15073):
        for i in range(len(y_idn)):
            if y_idn[i] >= 45: #360 for frames between 1000-1100 . for rest 330
                y_idn[i] = y_idn[i] - np.max(y_idn)
    if (frame_no > 16980) & (frame_no < 17205):
        for i in range(len(y_idn)):
            if y_idn[i] <= 2: #360 for frames between 1000-1100 . for rest 330
                y_idn[i] = np.mod(y_idn[i] - 2, Ly)
    
    x_max = np.max(x_idn)
    y_max = np.max(y_idn)
    x_min = np.min(x_idn)
    y_min = np.min(y_idn)
    
    chi_sqr = xy_idn[:, 2]



    xx, yy = np.meshgrid(np.linspace(-0.5, x_max, 50), np.linspace(-0.5, y_max, 50))
    clf = svm.SVC(kernel='rbf', gamma=svm_gamma)

    X_idn = np.column_stack((x_idn, y_idn))
    Y_idn = chi_sqr

    clf.fit(X_idn, Y_idn)
    if hasattr(clf, "decision_function"):
        Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
    else:
        Z = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1]

    Z = Z.reshape(xx.shape)
    contours = plt.contour(xx, yy, Z, levels=[0], linewidths=2, linestyles='solid', colors='k')
    plt.clf()

    paths = contours.get_paths()
    if not paths:
        raise ValueError("no SVM contour")
    bnd_len = np.empty(len(paths))
    for i in range(len(paths)):
        bnd_len[i] = len(paths[i])
    bnd_len_srtd = bnd_len.argsort()[::-1][:2]
    path_number = bnd_len_srtd[0]
    boundary_contour = contours.get_paths()[path_number]
    boundary_xy = boundary_contour.vertices

    compound = (boundary_contour.codes is not None
                and np.count_nonzero(boundary_contour.codes == Contour.MOVETO) > 1)
    if (len(boundary_xy) < 4 or compound
            or not np.allclose(boundary_xy[0], boundary_xy[-1], atol=1e-8, rtol=0)):
        raise ValueError("selected contour is not a single closed loop")
    return count_interaction_sites(raw_xy, Y_idn, boundary_xy, box_nm)


def save_counts(counts, output):
    """Fill each skipped slot with the mean of measured slots, including measured zeros."""
    measured = np.isfinite(counts)
    if not measured.any():
        raise ValueError("no measured frames; cannot compute a mean or write counts")
    mean = math.ceil(counts[measured].mean())
    np.savetxt(output, np.where(measured, counts, mean), fmt="%.17g")
    print(f"{measured.sum()} measured, {(~measured).sum()} mean-filled "
          f"(mean {mean:.10f}). Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("."),
                        help="directory containing data_file (default: current directory)")
    parser.add_argument("--top",type=Path,help="topology file")
    parser.add_argument("--xtc", type=Path, help="trajectory path, overriding xtc_file")
    parser.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        default=(start_frame, end_frame - 1), help="inclusive output range")
    parser.add_argument("--output", type=Path, default=Path("interaction_site_count.txt"))
    args = parser.parse_args()
    first, last = args.frames
    if first < 0 or first > last:
        parser.error("expected 0 <= FIRST <= LAST")
    data_dir = args.folder / "data_file"
    if not data_dir.is_dir():
        parser.error(f"missing coordinate directory: {data_dir}")

    counts = np.full(last - first + 1, np.nan)
    u = mda.Universe(str(args.top or args.folder / top_file),str(args.xtc or args.folder / xtc_file), to_guess=())
    with u.trajectory:
        for ts in tq(u.trajectory[first:last + 1], desc="Counting sites"):
            frame_no = ts.frame
            if frame_no in excluded_frames:
                continue
            filename = data_dir / f"xyz-{frame_no}.dat"
            try:
                dims = ts.dimensions
                if (dims is None or not np.isfinite(dims).all() or np.any(dims[:3] <= 0)
                        or not np.allclose(dims[3:], 90, atol=1e-4, rtol=0)):
                    raise ValueError("expected an orthorhombic box")
                counts[frame_no - first] = count_frame(filename, frame_no, dims[:2] / 10.0)
            except (FileNotFoundError, ValueError) as exc:
                tq.write(f"Skipping frame {frame_no}: {exc}")
    save_counts(counts, args.output)


if __name__ == "__main__":
    main()

