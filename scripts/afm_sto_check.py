"""Batch check of the AFM module on the STO substrate images.

Usage: python scripts/afm_sto_check.py <folder with .spm files>
Writes <folder>/output/<name>.png and <folder>/output/summary.csv.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evalprog.core import afm  # noqa: E402

STO = 0.3905


def analyse(path: Path, outdir: Path, bow: int = 2, png: bool = True) -> dict:
    t0 = time.time()
    f = afm.load_afm(path)
    chans = []
    for c in f.channels:
        chans.append(f"{c.label} [{c.unit}] {c.width_nm:.0f}x{c.height_nm:.0f} nm "
                     f"{c.data.shape[1]}x{c.data.shape[0]} px "
                     f"min {np.nanmin(c.data):.3g} max {np.nanmax(c.data):.3g}")
    ch = f.height_channel()
    dx, dy = ch.dx, ch.dy
    ny, nx = ch.data.shape

    cor = afm.correct(ch.data, afm.Corrections(background="terraces (facet level)",
                                               rows="median of differences",
                                               smooth="gaussian", smooth_nm=5,
                                               terrace_bow=bow), dx, dy)
    z = cor.z
    raw = afm.correct(ch.data, afm.Corrections(background="terraces (facet level)",
                                               rows="median of differences", smooth="none",
                                               terrace_bow=bow), dx, dy)
    rough = afm.roughness(raw.z)

    hist = afm.height_histogram(z, bins=400)
    lf = afm.fit_levels(hist, STO)

    # step direction from the structure tensor of the step edges, width from terrace width
    zs = afm.smooth(z, "gaussian", 20, dx, dy)
    gy, gx = np.gradient(zs, dy, dx)
    nrm = np.hypot(float(np.median(gx)), float(np.median(gy)))
    W, H = ch.width_nm, ch.height_nm
    ap = afm.auto_profile(z, dx, dy)
    p0, p1, width = ap.p0, ap.p1, ap.width_px
    ux, uy = ap.steps.direction
    s, h = afm.line_profile(z, dx, dy, p0, p1, width=width)
    excl = max(30.0, 10 * dx)
    ps = afm.profile_steps(s, h, edge_exclusion_nm=excl)
    sg = np.sign(np.sum(ps.heights)) or 1.0
    maj = ps.heights[np.sign(ps.heights) == sg] * sg
    ah = np.abs(ps.heights)
    n = len(ah)
    mean_step = float(ah.mean()) if n else np.nan
    sem_step = float(ah.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    terr = float(np.mean(ps.terraces)) if len(ps.terraces) else np.nan
    miscut = float(np.degrees(np.arctan(mean_step / terr))) if np.isfinite(terr) and terr > 0 else np.nan
    # independent miscut estimate from the mean staircase slope of the smoothed image
    miscut_grad = float(np.degrees(np.arctan(nrm)))

    row = {
        "file": path.name, "channels": " | ".join(chans), "height_ch": ch.label,
        "size_nm": f"{W:.0f}x{H:.0f}", "px": f"{nx}x{ny}", "dx_nm": dx,
        "z_raw_range_nm": float(np.ptp(ch.data)),
        "log": "; ".join(cor.log),
        "levels": " ".join(f"{v:.3f}" for v in (lf.centers if lf else hist.levels)),
        "level_steps": " ".join(f"{v:.3f}" for v in (lf.steps if lf else hist.steps)),
        "ladder_step": lf.ladder.get("step", np.nan) if lf else np.nan,
        "ladder_err": lf.ladder.get("error", np.nan) if lf else np.nan,
        "n_levels": len(lf.centers) if lf else len(hist.levels),
        "dir_deg": ap.steps.angle_deg, "coherence": ap.steps.coherence,
        "terrace_fft_nm": ap.steps.terrace_nm, "miscut_sd_deg": ap.steps.miscut_deg, "width_px": width,
        "profile_steps": " ".join(f"{v:+.3f}" for v in ps.heights),
        "n_steps": n, "mean_step": mean_step, "n_major": len(maj),
        "mean_major": float(maj.mean()) if len(maj) else np.nan,
        "sem_major": float(maj.std(ddof=1) / np.sqrt(len(maj))) if len(maj) > 1 else np.nan, "sem_step": sem_step,
        "terrace_nm": terr, "terrace_std": float(np.std(ps.terraces)) if len(ps.terraces) else np.nan,
        "miscut_deg": miscut, "miscut_grad_deg": miscut_grad,
        "miscut_count_deg": float(np.degrees(np.arctan(STO / ap.steps.terrace_nm))),
        "prof_res_rms": ps.residual_rms, "Sq": rough["Sq"], "Sz": rough["Sz"],
        "scar_px": int(raw.scars.sum()), "secs": time.time() - t0,
    }

    if not png:
        return row
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    lo, hi = np.percentile(z, [0.5, 99.5])
    im = ax[0].imshow(z, cmap="afmhot", vmin=lo, vmax=hi, extent=(0, W, H, 0))
    ax[0].plot([p0[0], p1[0]], [p0[1], p1[1]], "c-", lw=1.2)
    off = width * min(dx, dy) / 2
    for sgn in (-1, 1):
        ax[0].plot([p0[0] - sgn * uy * off, p1[0] - sgn * uy * off],
                   [p0[1] + sgn * ux * off, p1[1] + sgn * ux * off], "c:", lw=0.8)
    ax[0].set(title=f"{path.stem}\n{ch.label}, {W:.0f}x{H:.0f} nm, {nx}x{ny} px",
              xlabel="x (nm)", ylabel="y (nm)")
    fig.colorbar(im, ax=ax[0], label="height (nm)", fraction=0.046)
    ax[1].plot(s, h, "k-", lw=0.8, label="profile")
    ax[1].plot(s, ps.model, "r-", lw=1.2, label="staircase fit")
    for e in ps.edges:
        ax[1].axvline(e, color="0.7", lw=0.6)
    ax[1].set(title=f"{n} steps, |step| = {mean_step:.3f} ± {sem_step:.3f} nm, "
                    f"terrace {terr:.0f} nm, miscut {miscut:.3f}°",
              xlabel="distance (nm)", ylabel="height (nm)")
    ax[1].legend(fontsize=8)
    ax[2].plot(hist.centers, hist.counts, "k-", lw=0.7, label="histogram")
    if lf is not None:
        ax[2].plot(hist.centers, lf.model, "r-", lw=1.0, label="Gaussian fit")
        for c in lf.centers:
            ax[2].axvline(c, color="0.7", lw=0.6)
    lad = (f"ladder {row['ladder_step']:.3f} ± {row['ladder_err']:.3f} nm"
           if np.isfinite(row["ladder_step"]) else "no ladder")
    ax[2].set(title=f"{row['n_levels']} levels, {lad}", xlabel="height (nm)", ylabel="counts")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / f"{path.stem}.png", dpi=110)
    plt.close(fig)
    return row


def main():
    folder = Path(sys.argv[1])
    bow = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    png = len(sys.argv) <= 3 or sys.argv[3] != "nopng"
    outdir = folder / "output"
    outdir.mkdir(exist_ok=True)
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() == ".spm"
                    or (p.suffix[1:].isdigit() and len(p.suffix) == 4)],
                   key=lambda p: p.name.rsplit("_", 1)[-1])
    rows = []
    for p in files:
        try:
            r = analyse(p, outdir, bow, png)
        except Exception as e:  # report, keep going
            import traceback
            traceback.print_exc()
            r = {"file": p.name, "error": f"{type(e).__name__}: {e}"}
        rows.append(r)
        print(r.get("file"), r.get("error") or
              f"lv={r['n_levels']} ladder={r['ladder_step']:.3f}+-{r['ladder_err']:.3f} "
              f"N={r['n_steps']} step={r['mean_step']:.3f}+-{r['sem_step']:.3f} maj={r['mean_major']:.3f}({r['n_major']}) T={r['terrace_nm']:.0f} "
              f"Tc={r['terrace_fft_nm']:.0f} w={r['width_px']} coh={r['coherence']:.2f} "
              f"mis={r['miscut_deg']:.3f}/{r['miscut_count_deg']:.3f}/{r['miscut_grad_deg']:.3f} "
              f"Sq={r['Sq']:.3f} {r['secs']:.0f}s", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(outdir / f"summary_bow{bow}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
