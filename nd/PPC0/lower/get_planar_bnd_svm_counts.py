"""Count planar Lo–Ld contacts. One output row per frame, in trajectory order."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import math
import contourpy
import MDAnalysis as mda
from matplotlib.path import Path as Polyline
import numpy as np
from scipy.spatial import cKDTree
from sklearn import svm

start_frame = 15001
end_frame = 20001  # exclusive
excluded_frames = {19719,19730}
top_file = Path("../../../../../nd/PPC_0/production/step6.8_equilibration_dry.tpr")
xtc_file = Path("../../../../../nd/PPC_0/production/trajs/mod/P0_nd_20us_final.xtc")
cutoff_nm = 1.1
gma = 0.1


def raw_interfaces(xy, labels):
    """Same SVM and grid as get_bnd_svm.py. Return the two open zero contours."""
    x_max, y_max = xy.max(axis=0)
    gx = np.linspace(-0.5, x_max, 100)
    gy = np.linspace(-0.5, y_max, 100)
    xx, yy = np.meshgrid(gx, gy)
    clf = svm.SVC(gamma=gma).fit(xy, labels)
    z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    paths, _ = contourpy.contour_generator(x=gx, y=gy, z=z, name="mpl2014").lines(0)
    spanning = [p for p in paths if len(p) >= 2 and
                np.allclose(np.sort(p[[0, -1], 0]), gx[[0, -1]], rtol=0, atol=1e-7)]
    if len(spanning) != 2:
        raise ValueError(f"expected two left-to-right interfaces, found {len(spanning)}")
    return sorted(spanning, key=lambda p: p[:, 1].mean(), reverse=True)  # boundary 1, 2


def count_contacts(xy, labels, interfaces, box):
    lo, ld = (xy[labels == label] % box for label in (0, 1))
    pairs = cKDTree(lo, boxsize=box).sparse_distance_matrix(
        cKDTree(ld, boxsize=box), cutoff_nm, output_type="ndarray")
    a = lo[pairs["i"]]
    delta = ld[pairs["j"]] - a
    delta -= box * np.rint(delta / box)
    b = a + delta
    if not len(a):
        return 0
    hits = np.zeros(len(a), dtype=bool)
    seg_min, seg_max = np.minimum(a, b), np.maximum(a, b)
    for vertices in interfaces:
        curve = Polyline(vertices)  # open, with no closing edge across the stripe
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        # Test all periodic copies whose bounding boxes can touch a pair.
        first = np.ceil((seg_min.min(axis=0) - high) / box).astype(int)
        last = np.floor((seg_max.max(axis=0) - low) / box).astype(int)
        for image in product(*(range(i, j + 1) for i, j in zip(first, last))):
            shift = np.asarray(image) * box
            possible = ((seg_max >= low + shift) & (seg_min <= high + shift)).all(axis=1)
            for k in np.flatnonzero(possible & ~hits):
                segment = Polyline([a[k] - shift, b[k] - shift])
                hits[k] = curve.intersects_path(segment, filled=False)
    return int(hits.sum())


def count_frame(job):
    frame, filename, box = job
    try:
        data = np.loadtxt(filename, ndmin=2)
        if (data.shape[1] != 3 or not np.isfinite(data).all()
                or not np.array_equal(np.unique(data[:, 2]), [0, 1])):
            raise ValueError("expected x, y, and both lipid labels 0 and 1")
        xy, labels = data[:, :2], data[:, 2]
        curves = raw_interfaces(xy, labels)
        return frame, count_contacts(xy, labels, curves, box), None
    except (FileNotFoundError, ValueError) as exc:
        return frame, None, str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("."))
    parser.add_argument("--top",type=Path,help="topology file")
    parser.add_argument("--xtc", type=Path, help="override xtc_file for another system")
    parser.add_argument("--frames", type=int, nargs=2, default=(start_frame, end_frame - 1),
                        metavar=("FIRST", "LAST"), help="inclusive frame numbers")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("planar_interaction_site_count.txt"))
    args = parser.parse_args()
    first, last = args.frames
    if not 0 <= first <= last or args.workers < 1:
        parser.error("invalid frame range or worker count")
    data_dir = args.folder / "data_file"
    if not data_dir.is_dir():
        parser.error(f"missing coordinate directory: {data_dir}")
    counts = np.full(last - first + 1, np.nan)
    jobs = []
    u = mda.Universe(str(args.top or args.folder / top_file),str(args.xtc or args.folder / xtc_file), to_guess=())
    with u.trajectory:
        for ts in u.trajectory[first:last + 1]:
            if ts.frame in excluded_frames:
                continue
            dims = ts.dimensions
            if (dims is None or not np.isfinite(dims).all() or np.any(dims[:3] <= 0)
                    or not np.allclose(dims[3:], 90, rtol=0, atol=1e-4)):
                print(f"Skipping frame {ts.frame}: expected an orthorhombic box")
                continue
            jobs.append((ts.frame, data_dir / f"frame-{ts.frame}", dims[:2] / 10.0))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for frame, result, error in pool.map(count_frame, jobs, chunksize=8):
            if error is None:
                counts[frame - first] = result
            else:
                print(f"Skipping frame {frame}: {error}")
    measured = np.isfinite(counts)
    if not measured.any():
        raise SystemExit("No measured frames to compute a mean.")
    mean = counts[measured].mean()
    counts[~measured] = math.ceil(mean)
    np.savetxt(args.output, counts, fmt="%.17g")
    print(f"{measured.sum()} measured, {(~measured).sum()} mean-filled, "
          f"mean {mean:.6f}. Saved {args.output}")


if __name__ == "__main__":
    main()
