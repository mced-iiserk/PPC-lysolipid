#!/usr/bin/env python3
"""Calculate a membrane bending modulus from an XYZ trajectory.

Assumptions
-----------
1. Every XYZ frame contains equal-sized upper and lower leaflets.
2. Upper-leaflet records come first, followed by lower-leaflet records.
3. Coordinates and box lengths are in angstrom.
4. Lx and Ly are constant. For a variable-area simulation, supply a trajectory
   format containing per-frame box lengths and modify the reader accordingly.

Normalization
-------------
For N_total lipids in the bilayer, this program calculates

    u_q = (1/N_total) sum_{both leaflets,j} (z_j-zbar) exp(-i q.r_j)
    h_u(q) = (N_total/2) <|u_q|^2>

After conversion to nm, the tensionless Helfrich model (gamma=0, kBT=1) is

    S_u(q) = 1 / [a_lip * kappa*q^4]

where a_lip=2*Lx*Ly/N_total is the projected area per lipid. The fitted
numerical kappa is therefore reported in kBT.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np


def format_duration(seconds):
    if not np.isfinite(seconds) or seconds < 0:
        return "--:--"
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def show_progress(fraction, frame, selected, started, final=False):
    fraction = min(1.0, max(0.0, fraction))
    elapsed = time.monotonic()-started
    eta = elapsed*(1.0-fraction)/fraction if fraction > 0 else math.inf
    width = 30
    filled = int(round(width*fraction))
    bar = "#"*filled + "-"*(width-filled)
    message = (f"\r[{bar}] {100*fraction:6.2f}% | frame {frame} | selected {selected} "
               f"| elapsed {format_duration(elapsed)} | ETA {format_duration(eta)}")
    print(message, end="\n" if final else "", file=sys.stderr, flush=True)


def xyz_frames(path: Path, start: int, stop: int | None, stride: int,
               total_frames: int | None, progress: bool, progress_interval: float):
    """Yield (frame_index, xyz) for selected frames; stop is exclusive."""
    file_size = path.stat().st_size
    started = time.monotonic()
    last_update = -math.inf
    selected_count = 0
    with path.open() as handle:
        frame = 0
        while True:
            line = handle.readline()
            if not line:
                if progress:
                    show_progress(1.0, frame, selected_count, started, final=True)
                return
            if not line.strip():
                continue
            try:
                count = int(line)
            except ValueError as exc:
                raise ValueError(f"Invalid XYZ atom count at frame {frame}: {line!r}") from exc

            comment = handle.readline()
            if not comment:
                raise ValueError(f"Missing comment line at frame {frame}")

            selected = frame >= start and (stop is None or frame < stop) and (frame-start) % stride == 0
            xyz = np.empty((count, 3), dtype=float) if selected else None
            for row in range(count):
                fields = handle.readline().split()
                if len(fields) < 4:
                    raise ValueError(f"Malformed XYZ record {row} at frame {frame}")
                if selected:
                    xyz[row] = [float(fields[1]), float(fields[2]), float(fields[3])]

            if selected:
                selected_count += 1
                yield frame, xyz
            frame += 1
            now = time.monotonic()
            if progress and now-last_update >= progress_interval:
                denominator = stop if stop is not None else total_frames
                fraction = frame/denominator if denominator else handle.tell()/file_size
                show_progress(fraction, frame, selected_count, started)
                last_update = now
            if stop is not None and frame >= stop:
                if progress:
                    show_progress(1.0, frame, selected_count, started, final=True)
                return


def independent_modes(nmax: int):
    """Return one member of each +/-q pair, excluding q=0."""
    return [(nx, ny) for nx in range(0, nmax + 1)
            for ny in range(-nmax, nmax + 1)
            if not (nx == 0 and ny <= 0)]


def radial_average(q: np.ndarray, values: np.ndarray, bin_width: float):
    """Average modes in circular |q| bins of the requested width."""
    bin_ids = np.floor(q/bin_width + 0.5).astype(int)
    rows = []
    for key in np.unique(bin_ids):
        mask = bin_ids == key
        samples = values[:, mask].reshape(-1)
        # Report the mean magnitude of the discrete q vectors in each bin.
        rows.append((float(q[mask].mean()), float(samples.mean()),
                     float(samples.std(ddof=1) / np.sqrt(samples.size)) if samples.size > 1 else math.nan,
                     int(mask.sum()), int(samples.size)))
    return np.asarray(rows, dtype=float)


def bending_only(q, kappa_kbt, area_per_lipid):
    return 1.0 / (area_per_lipid * kappa_kbt * q**4)


def unweighted_helfrich_fit(q, su, area_per_lipid):
    """Simple unweighted curve fit of S_u(q)=m*q^-4."""
    try:
        from scipy.optimize import curve_fit
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The simple curve fit requires SciPy. Install it with "
            "'python3 -m pip install scipy'."
        ) from exc

    def q_minus_four(q_value, amplitude):
        return amplitude*q_value**-4

    initial_amplitude = float(np.median(su*q**4))
    parameters, covariance = curve_fit(
        q_minus_four,
        q,
        su,
        p0=[initial_amplitude],
        # No sigma argument: every fitted q bin has equal weight.
        maxfev=10000,
    )
    amplitude = float(parameters[0])
    if amplitude <= 0:
        raise ValueError("Fit returned a non-positive q^-4 amplitude")
    amplitude_error = float(np.sqrt(covariance[0, 0]))

    # With kBT=1 and gamma=0: kappa=1/(a*m).
    kappa = 1.0/(area_per_lipid*amplitude)
    kappa_error = kappa*amplitude_error/amplitude
    return kappa, kappa_error


def fit_selected_modes(q, su, area_per_lipid, fit_start_mode, fit_modes):
    valid = np.flatnonzero(np.isfinite(q) & np.isfinite(su) & (q > 0) & (su > 0))
    start = fit_start_mode-1
    stop = start+fit_modes
    if valid.size < stop:
        raise ValueError(
            f"Requested modes {fit_start_mode} through {fit_start_mode+fit_modes-1}, "
            f"but only {valid.size} valid q bins exist"
        )

    # Select ONLY the requested consecutive nonzero radial q bins.
    indices = valid[start:stop]
    q_fit = q[indices]
    su_fit = su[indices]
    assert q_fit.size == fit_modes and su_fit.size == fit_modes

    # curve_fit receives only q_fit and su_fit, never the complete q and su arrays.
    kappa, kappa_error = unweighted_helfrich_fit(
        q_fit, su_fit, area_per_lipid
    )
    if kappa <= 0:
        raise ValueError("Fit returned non-positive kappa; inspect the spectrum")
    return kappa, kappa_error, indices


def make_plot(path, q, su, sem, fit_indices, kappa_full, area_per_lipid,
              kappa_mean, kappa_std, blocks):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib. Install it with 'python3 -m pip install matplotlib' "
            "or run with --no-plot."
        ) from exc

    valid = np.isfinite(q) & np.isfinite(su) & (q > 0) & (su > 0)
    valid_error = valid & np.isfinite(sem) & (sem > 0)
    no_error = valid & ~valid_error

    blue, pale_blue, red = "#3568a8", "#9bb5d5", "#d1495b"
    fit_q = q[fit_indices]
    fit_su = su[fit_indices]
    amplitude = 1.0/(area_per_lipid*kappa_full)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), dpi=180)
    ax_spectrum, ax_linear, ax_plateau, ax_kappa = axes.flat

    # 1. Conventional log-log undulation spectrum.
    ax_spectrum.errorbar(q[valid_error], su[valid_error], yerr=sem[valid_error], fmt="o",
                ms=4, color=blue, ecolor=pale_blue, capsize=2,
                label=r"$S_u(q)$ (radial mean)")
    if np.any(no_error):
        ax_spectrum.plot(q[no_error], su[no_error], "o", ms=4, color=blue)
    ax_spectrum.plot(fit_q, fit_su, "o", ms=7, mfc="none", mew=1.5,
                     color=red, label="bins used for fit")

    q_fit_line = np.geomspace(fit_q.min(), fit_q.max(), 200)
    su_fit_line = bending_only(q_fit_line, kappa_full, area_per_lipid)
    ax_spectrum.plot(q_fit_line, su_fit_line, "-", lw=2, color=red,
                     label=rf"unweighted $q^{{-4}}$ fit; $\kappa={kappa_full:.2f}\,k_BT$")
    ax_spectrum.set_xscale("log")
    ax_spectrum.set_yscale("log")
    ax_spectrum.set_xlabel(r"$q$ (nm$^{-1}$)")
    ax_spectrum.set_ylabel(r"$S_u(q)$ (nm$^2$)")
    ax_spectrum.set_title(r"Spectrum: expected slope $-4$")
    ax_spectrum.legend(frameon=False, fontsize=8)

    # 2. The actual curve fit as a straight line through the origin:
    #    S_u(q) = m q^-4, where m=1/(a*kappa).
    x_all = q[valid]**-4
    ax_linear.errorbar(x_all, su[valid], yerr=np.where(np.isfinite(sem[valid]), sem[valid], 0.0),
                       fmt="o", ms=4, color=blue, ecolor=pale_blue, capsize=2,
                       label="all radial bins")
    x_fit = fit_q**-4
    ax_linear.plot(x_fit, fit_su, "o", ms=7, mfc="none", mew=1.5,
                   color=red, label="bins used for fit")
    x_line = np.linspace(0.0, 1.05*x_fit.max(), 200)
    ax_linear.plot(x_line, amplitude*x_line, "-", lw=2, color=red,
                   label=rf"$S_u=mq^{{-4}}$; $m={amplitude:.3g}$")
    ax_linear.set_xlabel(r"$q^{-4}$ (nm$^4$)")
    ax_linear.set_ylabel(r"$S_u(q)$ (nm$^2$)")
    ax_linear.set_title("Direct unweighted fit")
    ax_linear.legend(frameon=False, fontsize=8)

    # 3. Helfrich plateau diagnostic: q^4*S_u(q)=1/(a*kappa).
    plateau = q[valid]**4*su[valid]
    plateau_error = q[valid]**4*np.where(np.isfinite(sem[valid]), sem[valid], 0.0)
    ax_plateau.errorbar(q[valid], plateau, yerr=plateau_error, fmt="o", ms=4,
                        color=blue, ecolor=pale_blue, capsize=2)
    ax_plateau.plot(fit_q, fit_q**4*fit_su, "o", ms=7, mfc="none", mew=1.5, color=red)
    ax_plateau.axhline(amplitude, color=red, lw=2, label=r"fit: $1/(a\kappa)$")
    ax_plateau.set_xscale("log")
    ax_plateau.set_yscale("log")
    ax_plateau.set_xlabel(r"$q$ (nm$^{-1}$)")
    ax_plateau.set_ylabel(r"$q^4S_u(q)$ (nm$^{-2}$)")
    ax_plateau.set_title(r"Plateau test: $q^4S_u(q)$ should be constant")
    ax_plateau.legend(frameon=False, fontsize=8)

    # 4. Bending modulus implied separately by each q bin.
    kappa_mode = 1.0/(area_per_lipid*q[valid]**4*su[valid])
    kappa_mode_error = kappa_mode*np.where(
        np.isfinite(sem[valid]), sem[valid]/su[valid], 0.0
    )
    ax_kappa.errorbar(q[valid], kappa_mode, yerr=kappa_mode_error, fmt="o", ms=4,
                      color=blue, ecolor=pale_blue, capsize=2)
    ax_kappa.plot(q[fit_indices],
                  1.0/(area_per_lipid*q[fit_indices]**4*su[fit_indices]),
                  "o", ms=7, mfc="none", mew=1.5, color=red)
    ax_kappa.axhline(kappa_full, color=red, lw=2, label="full-trajectory fit")
    ax_kappa.set_xscale("log")
    ax_kappa.set_yscale("log")
    ax_kappa.set_xlabel(r"$q$ (nm$^{-1}$)")
    ax_kappa.set_ylabel(r"$\kappa(q)$ ($k_BT$)")
    ax_kappa.set_title(r"Mode test: $\kappa(q)$ should be constant")
    ax_kappa.legend(frameon=False, fontsize=8)

    for panel in axes.flat:
        panel.grid(True, which="both", alpha=0.2)

    fig.suptitle("Tensionless Helfrich diagnostics (unweighted fit)", fontsize=15)
    fig.text(0.5, 0.01,
            rf"{blocks} blocks: $\langle\kappa\rangle={kappa_mean:.2f}\pm{kappa_std:.2f}\,k_BT$ (SD)",
            ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--lx", type=float, required=True, help="box length x in angstrom")
    parser.add_argument("--ly", type=float, required=True, help="box length y in angstrom")
    parser.add_argument("--n-total-lipids", type=int, required=True,
                        help="total lipids in both leaflets; the spectrum uses N_total/2")
    parser.add_argument("--nmax", type=int, default=8, help="largest reciprocal-grid index")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=None, help="exclusive frame index")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--total-frames", type=int, default=None,
                        help="known trajectory frame count for frame-based progress/ETA")
    parser.add_argument("--progress-interval", type=float, default=1.0,
                        help="seconds between progress updates (default: 1)")
    parser.add_argument("--no-progress", action="store_true", help="disable the progress bar")
    parser.add_argument("--fit-modes", type=int, default=4,
                        help="number of consecutive nonempty radial q bins to fit (default: 4)")
    parser.add_argument("--fit-start-mode", type=int, default=2,
                        help="first nonzero radial q bin used in fit, counted from 1 (default: 2)")
    parser.add_argument("--dq", type=float, default=0.05,
                        help="radial |q| bin width in nm^-1 (Brandt protocol default: 0.05)")
    parser.add_argument("--blocks", type=int, default=5,
                        help="number of contiguous blocks for uncertainty analysis (default: 5)")
    parser.add_argument("--output", type=Path, default=Path("helfrich_spectrum.csv"))
    parser.add_argument("--plot", type=Path, default=None,
                        help="plot filename (default: OUTPUT stem with .png)")
    parser.add_argument("--no-plot", action="store_true", help="skip plot generation")
    args = parser.parse_args()

    if (args.stride < 1 or args.nmax < 1 or args.fit_modes < 2
            or args.fit_start_mode < 1 or args.blocks < 2
            or args.n_total_lipids < 2 or args.n_total_lipids % 2 or args.dq <= 0
            or args.progress_interval <= 0
            or (args.total_frames is not None and args.total_frames < 1)):
        parser.error(
            "require stride>=1, nmax>=1, fit-modes>=2, blocks>=2, and a positive even N_total"
        )
    expected_per_leaflet = args.n_total_lipids // 2

    modes = independent_modes(args.nmax)
    nx = np.asarray([m[0] for m in modes], dtype=float)
    ny = np.asarray([m[1] for m in modes], dtype=float)
    qx_a = 2.0*np.pi*nx/args.lx
    qy_a = 2.0*np.pi*ny/args.ly
    q_nm = 10.0*np.sqrt(qx_a*qx_a + qy_a*qy_a)

    spectra = []
    used_frames = []
    for frame_index, xyz in xyz_frames(
            args.trajectory, args.start, args.stop, args.stride,
            args.total_frames, not args.no_progress, args.progress_interval):
        if xyz.shape[0] % 2:
            raise ValueError(f"Frame {frame_index} has odd record count {xyz.shape[0]}")
        n_leaf = xyz.shape[0] // 2
        if n_leaf != expected_per_leaflet:
            raise ValueError(
                f"Frame {frame_index}: XYZ has {xyz.shape[0]} records, hence {n_leaf} per leaflet; "
                f"expected N_total/2 = {expected_per_leaflet} from "
                f"--n-total-lipids {args.n_total_lipids}."
            )

        z_centered = xyz[:, 2] - xyz[:, 2].mean()
        phase = np.exp(-1j * (xyz[:, 0, None]*qx_a + xyz[:, 1, None]*qy_a))
        # u(q) = (1/N_total) sum over both leaflets. This is equivalent to
        # 1/2 [u_upper(q) + u_lower(q)] when each leaflet contains N_total/2 lipids.
        uq_a = np.sum(z_centered[:, None]*phase, axis=0) / args.n_total_lipids
        # Eq. (10): h_u(q) = (N_total/2) <|u(q)|^2>; A^2 -> nm^2.
        spectra.append((args.n_total_lipids/2.0) * np.abs(uq_a)**2 * 0.01)
        used_frames.append(frame_index)

    if not spectra:
        raise ValueError("No frames selected")
    spectra = np.asarray(spectra)
    radial = radial_average(q_nm, spectra, args.dq)
    q, su, sem, mode_count, sample_count = radial.T

    if spectra.shape[0] < args.blocks:
        raise ValueError(f"Only {spectra.shape[0]} frames are available for {args.blocks} blocks")

    area_nm2 = (args.lx*0.1)*(args.ly*0.1)
    # Eq. (10): A is projected area per lipid = box area/(N_total/2).
    area_per_lipid = 2.0*area_nm2/args.n_total_lipids
    kappa_full, kappa_full_fit_error, fit_indices = fit_selected_modes(
        q, su, area_per_lipid, args.fit_start_mode, args.fit_modes
    )
    fit = np.zeros(q.shape, dtype=bool)
    fit[fit_indices] = True

    # Evaluate the fitted model at every q only for CSV output and plotting.
    # These extra q values do NOT enter curve_fit.
    predicted_for_plot = bending_only(q, kappa_full, area_per_lipid)

    block_results = []
    for block_number, frame_rows in enumerate(np.array_split(np.arange(spectra.shape[0]), args.blocks), 1):
        block_radial = radial_average(q_nm, spectra[frame_rows], args.dq)
        block_q, block_su, block_sem = block_radial[:, 0], block_radial[:, 1], block_radial[:, 2]
        block_kappa, block_fit_error, block_fit_indices = fit_selected_modes(
            block_q, block_su, area_per_lipid, args.fit_start_mode, args.fit_modes
        )
        block_results.append((block_number, int(frame_rows.size),
                              used_frames[int(frame_rows[0])], used_frames[int(frame_rows[-1])],
                              block_kappa, block_fit_error))

    block_kappas = np.asarray([row[4] for row in block_results])
    kappa_mean = float(block_kappas.mean())
    kappa_std = float(block_kappas.std(ddof=1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["q_nm^-1", "Su_nm2", "SEM_nm2", "mode_count", "sample_count", "fit_model_nm2"])
        for row in zip(q, su, sem, mode_count.astype(int), sample_count.astype(int), predicted_for_plot):
            writer.writerow(row)

    block_output = args.output.with_name(args.output.stem + "_blocks.csv")
    with block_output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["block", "frame_count", "first_frame", "last_frame",
                         "kappa_unweighted_kBT", "unweighted_fit_error_kBT"])
        writer.writerows(block_results)

    plot_output = args.plot if args.plot is not None else args.output.with_suffix(".png")
    if not args.no_plot:
        make_plot(plot_output, q, su, sem, fit_indices, kappa_full, area_per_lipid,
                  kappa_mean, kappa_std, args.blocks)

    print(f"Frames used: {len(used_frames)} ({used_frames[0]} through {used_frames[-1]})")
    print(f"Total lipids N: {args.n_total_lipids}")
    print(f"Lipids per leaflet N/2: {expected_per_leaflet}")
    print(f"Projected area: {area_nm2:.6g} nm^2")
    print(f"Area per lipid/site: {area_per_lipid:.6g} nm^2")
    print(f"Reciprocal grid nmax: {args.nmax} ({len(modes)} independent wavevectors)")
    print(f"Radial q-bin width: {args.dq:.6g} nm^-1")
    print(f"First nonzero q-bin used in fit: {args.fit_start_mode}")
    print(f"Number of consecutive q bins fitted: {args.fit_modes}")
    print("Fitted q values (nm^-1): " + ", ".join(f"{value:.6g}" for value in q[fit]))
    print("Fit method: scipy.optimize.curve_fit (unweighted; no sigma argument)")
    print("Model: S_u(q) = m q^-4; gamma=0; kBT=1; kappa=1/(a*m)")
    print(f"Full-trajectory kappa (unweighted) = {kappa_full:.6g} kBT "
          f"(unweighted fit error {kappa_full_fit_error:.3g} kBT)")
    for block_number, frame_count, first_frame, last_frame, value, fit_error in block_results:
        print(f"Block {block_number}: frames {first_frame}-{last_frame} "
              f"({frame_count} selected), kappa (unweighted) = {value:.6g} kBT")
    print(f"Block mean kappa (unweighted) = {kappa_mean:.6g} kBT")
    print(f"Block sample standard deviation (unweighted) = {kappa_std:.6g} kBT")
    print(f"Spectrum written to: {args.output}")
    print(f"Block results written to: {block_output}")
    if not args.no_plot:
        print(f"Fit plot written to: {plot_output}")


if __name__ == "__main__":
    main()
