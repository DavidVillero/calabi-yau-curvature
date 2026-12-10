"""Regenerate REPORT.md and results.csv from the run coordinator's state.json."""

import csv
import io
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
COLUMNS = ("ψ", "degree", "setup", "fitted peak ρ", "predicted ρ", "gap %",
           "fit residual", "wall time", "peak memory")
# Full-precision peaks from the two archived enriched degree-12 records cited in the report.
HISTORICAL_PEAKS = {0.8: 35.36281329768119, 0.95: 240.7265892729524}


def gap(peak, pred):
    return 100 * (peak - pred) / pred


def csv_text(rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow([row["psi"], row["k"], row["setup"], row["peak"], row["pred"],
                         gap(row["peak"], row["pred"]), row["sigma"], row["seconds"],
                         row["rss_bytes"]])
    return buf.getvalue()


def trend_text(rows):
    lines = []
    defaults = [r for r in rows if r["setup"] == "default"]
    for psi in (0.8, 0.9, 0.95):
        measured = sorted((r for r in defaults if r["psi"] == psi), key=lambda r: r["k"])
        if not measured:
            continue
        points = [(r["k"], gap(r["peak"], r["pred"]), "") for r in measured]
        if psi in HISTORICAL_PEAKS and points[0][0] > 12:
            points.insert(0, (12, gap(HISTORICAL_PEAKS[psi], measured[0]["pred"]),
                              ", repository"))
        if len(points) < 2:
            continue
        changes = [abs(right[1]) - abs(left[1]) for left, right in zip(points, points[1:])]
        if all(x < 0 for x in changes):
            trend = "shrank"
        elif all(x > 0 for x in changes):
            trend = "grew"
        elif all(x == 0 for x in changes):
            trend = "was unchanged"
        else:
            trend = "varied nonmonotonically" if min(changes) < 0 < max(changes) else "included a plateau"
        sequence = " → ".join(f"{g:+.4f}% (k={k}{source})" for k, g, source in points)
        lines.append(f"- At ψ = {psi}, the absolute gap {trend}. Signed gaps were {sequence}.")
    if not lines:
        lines.append("A comparison of the default fit at two degrees is still unavailable.")
    return lines


def spread_text(rows):
    defaults = [r for r in rows if r["psi"] == 0.9 and r["setup"] == "default"]
    if not defaults:
        return "The setup spread at ψ = 0.9 is unmeasured."
    base = max(defaults, key=lambda r: r["k"])
    variants = [r for r in rows if r["psi"] == 0.9 and r["k"] == base["k"]
                and r["setup"] != "default"]
    if not variants:
        return f"The setup spread at ψ = 0.9, k = {base['k']} is unmeasured."
    lo, hi = (fn([base, *variants], key=lambda r: r["peak"]) for fn in (min, max))
    width = hi["peak"] - lo["peak"]
    pred = base["pred"]
    width_pct = 100 * width / pred
    signed = gap(base["peak"], pred)
    relation = "larger than" if abs(signed) > width_pct else (
        "smaller than" if abs(signed) < width_pct else "equal to")
    expected = {"eps0.7", "eps1.4", "wnear0.15", "wnear0.6"}
    complete = expected <= {r["setup"] for r in variants}
    scope = "all four variants" if complete else f"{len(variants)} of four variants"
    above = gap(hi["peak"], pred) - signed
    below = signed - gap(lo["peak"], pred)
    if lo["peak"] > pred:
        location = f"All these peaks lie above the exact-period prediction ({pred:.5f})."
    elif hi["peak"] < pred:
        location = f"All these peaks lie below the exact-period prediction ({pred:.5f})."
    else:
        location = f"The observed interval contains the exact-period prediction ({pred:.5f})."
    summary = (f"**At ψ = 0.9, k = {base['k']}, the absolute default gap "
               f"({abs(signed):.4f}%) is {relation} the observed setup range ({width_pct:.4f}%).** "
               f"The default and {scope} span ρ = {lo['peak']:.5f} ({lo['setup']}) to "
               f"{hi['peak']:.5f} ({hi['setup']}). {location} Relative to the default, "
               f"the signed gap shifts down by up to {below:.4f} and up by up to {above:.4f} "
               "percentage points. All percentages use the period prediction as denominator.")
    factors = []
    for prefix, param in [("eps", "enrichment width (`eps_factor`)"),
                          ("wnear", "near-node training weight (`WNEAR`)")]:
        changed = [r for r in variants if r["setup"].startswith(prefix)]
        if changed:
            peaks = [r["peak"] for r in [base, *changed]]
            factors.append(f"- Varying only the {param} gave ρ = {min(peaks):.5f} to "
                           f"{max(peaks):.5f}, including the default.")
    design = ("The ψ = 0.9 runs share seed 5 and the same training and validation points. "
              "Each variant changes one parameter. The setup spread at ψ = 0.8 and 0.95 "
              "remains unmeasured.")
    return "\n\n".join([summary, "\n".join(factors), design]) if factors else summary


def optimizer_summary(rows):
    groups = {}
    capped = {}
    for r in rows:
        psi, k, setup = r["psi"], r["k"], r["setup"]
        path = Path("logs") / f"psi{psi}_k{k}_{setup}.log"
        if not (ROOT / path).is_file():
            continue
        log = (ROOT / path).read_text(encoding="utf-8")
        link = f"[ψ = {psi}, k = {k}, {setup}]({path})"
        if "native coefficient Jacobian=1" in log:
            kernel = "native"
        elif "native coefficient Jacobian=0" in log or (
            (psi, k, setup) == (0.8, 14, "default") and "bounded_fit.py" in log
        ):
            # The first blocked run predates the mode line. It was the NumPy reference.
            kernel = "blocked"
        elif (psi, k, setup) == (0.9, 12, "default") or "/src/enrich_run.py" in log:
            kernel = "upstream"
        else:
            kernel = "unknown"
        groups.setdefault(kernel, []).append(link)
        if "stop reason: iteration cap" in log or re.search(r"Fit complete after 120 accepted iterations", log):
            capped.setdefault(k, []).append((psi, setup))
    notes = []
    if "upstream" in groups:
        notes.append("The original NumPy fitter ran " + ", ".join(groups["upstream"]) + ".")
    if "blocked" in groups:
        notes.append("The row-blocked NumPy Jacobian served as the higher-degree reference for "
                     + ", ".join(groups["blocked"]) + ".")
    if "native" in groups:
        names = ", ".join(groups["native"])
        if set(groups) == {"native", "blocked", "upstream"} and len(groups["native"]) > 1:
            names = "every other completed higher-degree fit in the table"
        notes.append("The corrected native Jacobian ran " + names + ". It evaluates independent "
                     "points across CPU cores and reproduces this Mac’s NumPy complex multiplication "
                     "order. The tested Jacobian entries agreed bit-for-bit. On 645 points at "
                     "degree 6 the fitted coefficients and training loss also agreed exactly. "
                     "[Jacobian check](checks/native_jacobian.log) · "
                     "[Whole-fit check](checks/native_bounded_fit_candidate.log)")
    if "unknown" in groups:
        notes.append("The logs omit the Jacobian selection for " + ", ".join(groups["unknown"]) + ".")
    caveat = ""
    if capped:
        by_degree = []
        for k, fits in sorted(capped.items()):
            total = sum(r["k"] == k for r in rows)
            if len(fits) == total:
                by_degree.append(f"all {total} completed fits at degree {k}" if total > 1
                                 else f"the degree-{k} fit at ψ = {fits[0][0]} ({fits[0][1]})")
                continue
            defaults = [str(psi) for psi, setup in fits if setup == "default"]
            labels = ["default at ψ = " + ", ".join(defaults)] if defaults else []
            labels.extend(f"{setup} at ψ = {psi}" for psi, setup in fits if setup != "default")
            by_degree.append(f"{len(fits)} of {total} fits at degree {k} ({', '.join(labels)})")
        caveat = ("The optimizer reached its 120-iteration limit for " + " and ".join(by_degree) +
                  ". These peaks may still depend on the iteration budget. [Optimizer logs](logs/)")
    return notes, caveat


def report_text(state):
    rows = state["completed"]
    kernel_notes, cap_note = optimizer_summary(rows)
    lines = ["# Quintic curvature fits on Apple M1", "", state["status"], "",
             "[Results CSV](results.csv) · [Run logs](logs/) · [Fitted coefficients](pickles/) · "
             "[Validation checks](checks/)", "",
             "## Degree dependence and fitting setup", "",
             *trend_text(rows), "", spread_text(rows), ""]
    if cap_note:
        lines.extend([cap_note, ""])
    lines.extend(["Finite-degree fits and the tested setup variations cannot establish the "
                  "infinite-degree peak, a physical correction to the period prediction, or a "
                  "statistical error bar.", "", "## Completed runs", ""])
    if rows:
        lines.extend(["| ψ | Degree | Setup | Fitted peak ρ | Predicted ρ | Gap | "
                      "Fit residual σ | Wall time (s) | Peak RSS (GiB) |",
                      "|---:|---:|:---|---:|---:|---:|---:|---:|---:|"])
        for row in rows:
            log = f"logs/psi{row['psi']}_k{row['k']}_{row['setup']}.log"
            lines.append(f"| {row['psi']} | {row['k']} | [{row['setup']}]({log}) | {row['peak']:.6f} "
                         f"| {row['pred']:.6f} | {gap(row['peak'], row['pred']):+.5f}% "
                         f"| {row['sigma']:.6g} | {row['seconds']:.2f} "
                         f"| {row['rss_bytes'] / 2**30:.3f} |")
        lines.extend(["", "The signed gap is 100 × (fitted peak − predicted peak) / predicted "
                      "peak. The prediction uses the exact-period calculation in "
                      "`verify_periods.py`. The fitter normalizes ρ by dividing |Rm|² by "
                      "120/k². The peak search starts from the two highest sampled "
                      "points on the vanishing S³ and refines each locally on the quintic with "
                      "Nelder–Mead. A peak elsewhere could be higher. The fit residual σ "
                      "is the weighted mean absolute deviation of the "
                      "normalized volume ratio from one on the global validation sample. "
                      "A small σ gives no bound on the error in peak curvature. "
                      "The CSV records elapsed seconds and peak resident memory in bytes."])
        if any(r["psi"] in HISTORICAL_PEAKS and r["k"] > 12 for r in rows):
            lines.extend(["", "The degree-12 comparisons at ψ = 0.8 and 0.95 use the full-precision "
                          "peaks in the repository’s archived coefficients (35.362813 and 240.726589). "
                          "The degree-12 comparison at ψ = 0.9 uses the Mac reproduction. The table "
                          "and CSV contain only completed Mac fits. "
                          "[ψ = 0.8 archive](../src/enr_0.8_10_12_3_1.0_m1.pkl) · "
                          "[ψ = 0.95 archive](../src/enr_0.95_12_3_1.0_m1.pkl)"])
    else:
        lines.append("No fit has completed.")
    lines.extend(["", "## Machine and environment", "",
                  "Mac mini (Macmini9,1), Apple M1, eight CPU cores (four performance and "
                  "four efficiency), 16 GiB unified memory. macOS 27.2.1, native arm64 "
                  "Python 3.13.18."])
    for title, key in [("Validation", "checks"), ("Runtime projections and skips", "projections"),
                       ("Implementation notes", "notes")]:
        items = state.get(key, [])
        if key == "notes":
            items = [item for item in items if not item.startswith(
                "Higher-degree runs start with the row-blocked NumPy Jacobian")]
            items.extend(kernel_notes)
        if items:
            lines.extend(["", "## " + title, ""])
            lines.extend("- " + item for item in items)
    return "\n".join(lines) + "\n"


def write_atomic(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            prefix=path.name + ".", delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    state = json.loads((ROOT / "state.json").read_text(encoding="utf-8"))
    csv_data = csv_text(state["completed"])
    report = report_text(state)
    write_atomic(ROOT / "results.csv", csv_data)
    write_atomic(ROOT / "REPORT.md", report)
