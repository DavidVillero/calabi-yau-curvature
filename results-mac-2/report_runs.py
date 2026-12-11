"""Publish native fit results to human-readable Markdown and machine-readable CSV."""
import csv
import io
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "results-mac" / "results.csv"
WIDTHS = (0.5, 0.7, 0.85, 1.0, 1.2, 1.4)
COLUMNS = ("ψ", "degree", "setup", "iterations", "converged (yes/no)", "fitted peak ρ",
           "predicted ρ", "gap %", "fit residual", "wall time", "peak memory")
ARCHIVED12 = {0.8: 35.36281329768119, 0.95: 240.7265892729524}


def gap(peak, prediction):
    return 100 * (peak - prediction) / prediction


def width(row):
    if row.get("eps_factor") is not None:
        return float(row["eps_factor"])
    if row["setup"] == "default":
        return 1.0
    return float(row["setup"].removeprefix("eps"))


def mark(row):
    return "yes" if row["converged"] else "no"


def by_width(rows, psi, k):
    return {width(r): r for r in rows if r["psi"] == psi and r["k"] == k}


def signed_change(old, new):
    if new < old:
        return "smaller"
    if new > old:
        return "larger"
    return "unchanged"


def spans(rows):
    vals = [r["peak"] for r in rows]
    return min(vals), max(vals)


def width_labels(widths):
    return ", ".join(f"{w:g}" for w in sorted(widths))


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(COLUMNS)
    for r in rows:
        g = gap(r["peak"], r["pred"])
        writer.writerow((r["psi"], r["k"], r["setup"], r["iterations"], mark(r), r["peak"],
                         r["pred"], g, r["sigma"], r["seconds"], r["rss_bytes"]))
    return stream.getvalue()


def historical():
    with OLD.open(encoding="utf-8", newline="") as f:
        return {(float(r["ψ"]), int(r["degree"]), r["setup"]): float(r["fitted peak ρ"])
                for r in csv.DictReader(f)}


def main_spread(rows):
    series = {k: by_width(rows, 0.9, k) for k in (14, 16)}
    full = set(WIDTHS)
    good = {k: {w for w, r in s.items() if r["converged"] and w in full} for k, s in series.items()}
    common = good[14] & good[16]
    lines = []
    descriptions = []
    if len(common) >= 2:
        spread = {}
        for k in (14, 16):
            lo, hi = spans(series[k][w] for w in sorted(common))
            spread[k] = hi - lo
        relation = signed_change(spread[14], spread[16])
        scope = "all six widths" if common == full else f"the matched converged widths {width_labels(common)}"
        pred = next(iter(series[16].values()))["pred"]
        magnitude = ""
        if spread[14] > 0 and relation != "unchanged":
            magnitude = f"{100*abs(spread[16]-spread[14])/spread[14]:.2f}% "
        descriptions.append(f"**Across {scope}, the degree-16 spread is {magnitude}{relation}.** "
                            f"Degree 14 gives Δρ = {spread[14]:.6f} ({100*spread[14]/pred:.4f}% of prediction) "
                            f"and degree 16 gives Δρ = {spread[16]:.6f} ({100*spread[16]/pred:.4f}%).")
    elif any(series.values()):
        descriptions.append("Fewer than two widths have passed at both degrees, so a matched converged range is unavailable.")
    if common != full:
        counts = ", ".join(f"{len(good[k])}/6 at degree {k}" for k in (14, 16))
        descriptions.append(f"The full six-width convergence comparison is unresolved ({counts} met the loss criterion).")
    lines.append(" ".join(descriptions))
    if any(series.values()):
        lines.extend(["", "| Degree | Completed widths | Widths meeting the criterion | Observed range, all completed fits | Observed Δρ |",
                      "|---:|:---|:---|:---|---:|"])
        for k, s in series.items():
            if s:
                lo, hi = spans(s.values())
                lines.append(f"| {k} | {width_labels(s)} | {width_labels(good[k]) or '—'} "
                             f"| {lo:.6f} to {hi:.6f} | {format(hi-lo, '.6f') if len(s) >= 2 else '—'} |")
        if all(full <= s.keys() for s in series.values()) and common != full:
            s14 = spans(series[14].values())
            s16 = spans(series[16].values())
            result = signed_change(s14[1] - s14[0], s16[1] - s16[0])
            lines.extend(["", f"The observed range across all six returned fits is {result} at degree 16. "
                          "That comparison includes fits that stopped before satisfying the loss criterion."])
        if all(full <= s.keys() for s in series.values()) and (ROOT / "width-sweep.png").is_file():
            lines.extend(["", "![Signed peak gap against enrichment width at degrees 14 and 16](width-sweep.png)"])
    return lines


def changes_from_first(rows, old):
    table = []
    converged_changes = []
    for r in rows:
        setup = "default" if width(r) == 1 else f"eps{width(r):g}"
        key = (r["psi"], r["k"], setup)
        if key not in old or r["k"] != 16:
            continue
        left = old[key]
        diff = r["peak"] - left
        if r["converged"]:
            converged_changes.append(diff)
        table.append(f"| {r['psi']:g} | {width(r):g} | {left:.6f} | {r['peak']:.6f} | {diff:+.6f} | "
                     f"{100*diff/r['pred']:+.4f} | {mark(r)} |")
    if not table:
        return ["A matched pair with a newly completed degree-16 fit is pending."]
    comparison = (f"For {len(converged_changes)} matched fits meeting the new criterion, "
                  f"the signed changes in ρ range from {min(converged_changes):+.6f} to "
                  f"{max(converged_changes):+.6f}." if converged_changes else
                  "A numerical change for a criterion-meeting degree-16 fit is still unavailable.")
    return [comparison + " The first-run fits below stopped at 120 iterations. "
            "Peak changes use the same ψ, degree and width on both sides.",
            "", "| ψ | Width | First-run peak | New peak | Change in ρ | Change in gap (percentage points) | New fit converged |",
            "|---:|---:|---:|---:|---:|---:|:---:|", *table]


def default_trend(rows, old):
    lines = []
    for psi in (0.8, 0.9, 0.95):
        current = {r["k"]: r for r in rows if r["psi"] == psi and width(r) == 1.0}
        if not current:
            continue
        pred = next(iter(current.values()))["pred"]
        points = []
        resolved = []
        for k in sorted({12, 14, 16} | current.keys()):
            if k in current:
                r = current[k]
                g = gap(r["peak"], pred)
                label = "loss criterion met" if r["converged"] else r["stop_reason"]
                if r["converged"]:
                    resolved.append((k, abs(g)))
            elif (psi, k, "default") in old:
                g = gap(old[psi, k, "default"], pred)
                label = "first run"
            elif k == 12 and psi in ARCHIVED12:
                g = gap(ARCHIVED12[psi], pred)
                label = "archive"
            else:
                continue
            points.append(f"k={k} {g:+.4f}% ({label})")
        evidence = "A degree trend among fits meeting this run’s criterion is unresolved."
        if len(resolved) >= 2:
            decreasing = all(x[1] > y[1] for x, y in zip(resolved, resolved[1:]))
            increasing = all(x[1] < y[1] for x, y in zip(resolved, resolved[1:]))
            direction = "shrank" if decreasing else ("grew" if increasing else "did not change monotonically")
            degrees = ", ".join(str(k) for k, _ in resolved)
            evidence = f"Across criterion-meeting degrees {degrees}, the absolute gap {direction}."
        lines.append(f"- At ψ = {psi:g}, " + " → ".join(points) + ". " + evidence)
    return lines or ["A new default fit is pending."]


def bracketing(rows):
    lines = []
    for psi in (0.8, 0.9, 0.95):
        s = by_width(rows, psi, 16)
        target = set(WIDTHS if psi == 0.9 else (0.7, 1.0, 1.4))
        measured = [s[w] for w in sorted(target & s.keys())]
        if not measured:
            lines.append(f"- At ψ = {psi:g}, the width sweep is pending.")
            continue
        pred = measured[0]["pred"]
        lo, hi = spans(measured)
        prefix = f"- At ψ = {psi:g}, the prediction is {pred:.6f}. "
        inside = lo <= pred <= hi
        if len(measured) == 1:
            observed = f"One of {len(target)} widths has returned, with peak {lo:.6f}. "
        else:
            coverage = ("All" if len(measured) == len(target) else "The available")
            observed = (f"{coverage} {len(measured)} returned fits span {lo:.6f} to {hi:.6f}, "
                        f"{'including' if inside else 'excluding'} the prediction. ")
        good = [r for r in measured if r["converged"]]
        if not good:
            qualified = "None met the loss criterion, so a converged bracket remains unresolved."
        elif len(good) == len(target):
            qualified = "All these fits met the loss criterion."
        elif len(good) == 1:
            qualified = (f"Only width {width(good[0]):g} met the loss criterion "
                         f"(ρ = {good[0]['peak']:.6f}), leaving a converged bracket unresolved.")
        else:
            lo, hi = spans(good)
            qualified = (f"The {len(good)} criterion-meeting peaks span {lo:.6f} to {hi:.6f}, "
                         f"{'including' if lo <= pred <= hi else 'excluding'} the prediction.")
            if pred < lo or pred > hi:
                qualified += " A bracket across all converged widths remains unresolved."
        lines.append(prefix + observed + qualified)
    return lines


def k3_summary(rows):
    lines = []
    for psi in sorted({r["psi"] for r in rows}):
        fits = sorted((r for r in rows if r["psi"] == psi), key=lambda r: r["k"])
        gaps = [gap(r["peak"], r["pred"]) for r in fits]
        seq = " → ".join(f"k={r['k']} {g:+.4f}%" for r, g in zip(fits, gaps))
        passed = [str(r["k"]) for r in fits if r["converged"]]
        convergence = ("All returned fits met the loss criterion." if len(passed) == len(fits)
                       else f"The loss criterion was met at {'degree' if len(passed) == 1 else 'degrees'} {', '.join(passed)}." if passed
                       else "None of the returned fits met the loss criterion.")
        lines.append(f"- At ψ = {psi:g}, the closed-form prediction is {fits[0]['pred']:.6f}. "
                     f"The signed peak gaps were {seq}. {convergence}")
    return lines


def result_table(rows):
    if not rows:
        return ["No fit has completed."]
    lines = ["| ψ | Degree | Setup | Iterations | Converged | Stop reason | Peak ρ | Prediction | Gap | Fit residual σ | Wall (s) | Peak RSS (GiB) |",
             "|---:|---:|:---|---:|:---:|:---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        stem = f"psi{r['psi']}_k{r['k']}_{r['setup']}"
        lines.append(f"| {r['psi']:g} | {r['k']} | [{r['setup']}](logs/{stem}.log) | {r['iterations']} | "
                     f"{mark(r)} | {r['stop_reason']} | {r['peak']:.6f} | {r['pred']:.6f} | "
                     f"{gap(r['peak'],r['pred']):+.4f}% | {r['sigma']:.6g} | {r['seconds']:.2f} | "
                     f"{r['rss_bytes']/2**30:.3f} |")
    return lines


def report_text(state):
    rows = state["completed"]
    quintic = [r for r in rows if r["family"].lower() == "quintic"]
    k3 = [r for r in rows if r["family"].lower() == "k3"]
    old = historical()
    lines = ["# Quintic peak curvature after extended fitting", "", state["status"], "",
             "[Results CSV](results.csv) · [Per-run logs](logs/) · [Fitted coefficients](pickles/) · "
             "[Validation checks](checks/)", "",
             "## Does the width spread shrink at ψ = 0.9?", "", *main_spread(quintic), "",
             "The spread is the maximum minus the minimum fitted peak over the indicated widths. "
             "The fits at a given ψ reuse seed 5 and the same training and validation samples. "
             "These ranges measure sensitivity to the chosen widths on those samples. A statistical error "
             "bar and evidence of convergence to the exact peak would require additional information.", "",
             "## Degree 16 against the earlier iteration cap", "", *changes_from_first(quintic, old), "",
             "## Default gap by degree", "", *default_trend(quintic, old), "",
             "Earlier comparison points use the archived degree-12 coefficients or the first Mac run’s "
             "stopping rule. The signed gap is 100 × (fitted peak − prediction) / prediction. "
             "[First Mac report](../results-mac/REPORT.md)", "",
             "## Does the converged degree-16 range contain the prediction?", "", *bracketing(quintic), "",
             "Finite-degree fits, a fixed enrichment family and a local peak search leave the exact "
             "infinite-degree peak unknown. Meeting the relative training-loss threshold gives no bound "
             "on curvature error.", "", "## Quintic runs", "", *result_table(quintic), "",
             "Iterations count accepted optimizer steps. Convergence requires a relative training-loss "
             "change below 10⁻⁴ over 20 accepted steps. A cap or stalled optimizer without that threshold "
             "is recorded as unconverged. The cap is 600. The reported σ is the global validation residual. "
             "Quintic predictions use the exact periods. The CSV stores wall time in seconds and maximum "
             "resident set size in bytes."]
    reproduction = next((r for r in quintic if r["k"] == 12 and r["psi"] == 0.9 and width(r) == 1), None)
    if reproduction:
        value = reproduction["peak"]
        lines.extend(["", f"The degree-12 reproduction at ψ = 0.9 yielded ρ = {value:.6f}, "
                      f"a difference of {value - 93.65:+.6f} from the 93.65 benchmark."])
    if k3:
        lines.extend(["", "## K3 degree check", "", *k3_summary(k3), "",
                      "The scan reports the larger of the highest refined critical-orbit value and "
                      "the validation-sample maximum. Other starting points might find a higher peak.",
                      "", *result_table(k3)])
    lines.extend(["", "## Machine and environment", "",
                  "Mac mini (Macmini9,1), Apple M1 with 8 CPU cores (4 performance and 4 efficiency), "
                  "16 GiB unified memory, macOS 27.2.1. Native arm64 Python 3.13.18 in the first run’s "
                  "virtual environment, NumPy 2.5.5 with Apple Accelerate, SciPy 1.18.1 and JAX 0.12.1 "
                  "with float64 on CPU."])
    for key, title in (("checks", "Validation"), ("notes", "Implementation and sampling"),
                       ("projections", "Projections and run decisions")):
        if state.get(key):
            lines.extend(["", f"## {title}", "", *["- " + text for text in state[key]]])
    return "\n".join(lines) + "\n"


def write_atomic(path, content):
    fd, name = tempfile.mkstemp(prefix="."+path.name+".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def publish(state):
    outputs = [("state.json", json.dumps(state, indent=2, ensure_ascii=False) + "\n"),
               ("results.csv", csv_text(state["completed"])), ("REPORT.md", report_text(state))]
    for name, content in outputs:
        write_atomic(ROOT / name, content)


if __name__ == "__main__":
    publish(json.loads((ROOT / "state.json").read_text(encoding="utf-8")))
