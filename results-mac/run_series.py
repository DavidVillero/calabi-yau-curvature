"""Schedule the Mac fits and publish each completed result before starting the next."""
import argparse
import json
import math
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys

from report_runs import csv_text, report_text, write_atomic

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent
STATE = OUT / "state.json"
PICKLES = OUT / "pickles"
BASELINE = "psi0.9_k12_default"
PRED = {float(parts[0]): float(parts[3])
        for line in (OUT / "checks/verify_periods.log").read_text().splitlines()[1:]
        if (parts := line.split())}
REFERENCE_SECONDS = {0.8: 831, 0.9: 543, 0.95: 572}
# Work in polynomial orbit pairs, with the measured speed at the nearest degree.
PAIRS = {12: 27590, 14: 76680, 16: 190605}
LIMIT_SECONDS = 6 * 3600


def publish(state, status):
    state["status"] = status
    write_atomic(STATE, json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    write_atomic(OUT / "results.csv", csv_text(state["completed"]))
    write_atomic(OUT / "REPORT.md", report_text(state))
    print(status, flush=True)


def record(state, psi, degree, setup):
    stem = f"psi{psi}_k{degree}_{setup}"
    with (PICKLES / (stem + ".pkl")).open("rb") as f:
        rec, = pickle.load(f)
    log = (OUT / "logs" / (stem + ".log")).read_text()
    seconds = float(re.search(r"^real ([.\d]+)$", log, re.M)[1])
    rss = int(re.search(r"^\s*(\d+)\s+maximum resident set size$", log, re.M)[1])
    assert rec["psi"] == psi and rec["k"] == degree and rec["n_w"] == 3
    metrics = {name: float(rec[name]) for name in ("peak", "sigma", "core_rms")}
    assert all(math.isfinite(v) and v >= 0 for v in metrics.values())
    state["completed"].append(dict(psi=psi, k=degree, setup=setup, pred=PRED[psi],
                                   seconds=seconds, rss_bytes=rss, **metrics))
    return metrics["peak"]


def gate(state):
    if not state["completed"]:
        peak = record(state, 0.9, 12, "default")
        passed = abs(peak - 93.65) <= 0.10
        verdict = "passed" if passed else "failed"
        state["checks"].append(f"Degree 12 at ψ = 0.9 gave {peak:.6f} against 93.65 "
                               f"(difference {peak - 93.65:+.6f}). The reproduction {verdict}.")
        publish(state, "Reproduction passed. Higher-degree fits are pending." if passed
                else "Stopped at the degree-12 reproduction gate. No higher-degree fits were started.")
    return abs(state["completed"][0]["peak"] - 93.65) <= 0.10


def estimate(state, psi, degree):
    eligible = [r for r in state["completed"] if r["setup"] == "default" and r["k"] <= degree]
    # Prefer direct same-degree measurements. At a new degree use the same psi.
    ref = max(eligible, key=lambda r: (r["k"], r["psi"] == psi,
                                        -abs(r["psi"] - psi)))
    multiplier = PAIRS[degree] / PAIRS[ref["k"]]
    multiplier *= REFERENCE_SECONDS[psi] / REFERENCE_SECONDS[ref["psi"]]
    return ref["seconds"] * multiplier, ref, multiplier


def fit(state, psi, degree, setup, driver, eps=None, weight=None):
    stem = f"psi{psi}_k{degree}_{setup}"
    if any((r["psi"], r["k"], r["setup"]) == (psi, degree, setup) for r in state["completed"]):
        return
    seconds, ref, factor = estimate(state, psi, degree)
    msg = (f"ψ = {psi}, k = {degree}, {setup} — {seconds / 3600:.2f} h, from "
           f"the measured {ref['seconds']:.1f} s at ψ = {ref['psi']}, k = {ref['k']} "
           f"multiplied by {factor:.2f}.")
    if seconds > LIMIT_SECONDS:
        state["projections"].append(msg + " Skipped because this exceeds six hours.")
        publish(state, f"Skipped {stem} under the six-hour projection limit.")
        return
    state["projections"].append(msg)
    publish(state, f"In progress. Running ψ = {psi}, degree {degree}, setup {setup}.")
    env = os.environ.copy()
    for key in ("MORSE", "PDEC", "WNEAR", "A0"):
        env.pop(key, None)
    env.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1", OMP_NUM_THREADS="8",
               VECLIB_MAXIMUM_THREADS="8", PYTHONDONTWRITEBYTECODE="1")
    if weight is not None:
        env["WNEAR"] = str(weight)
    command = ["/usr/bin/time", "-lp", sys.executable, "-u", str(driver),
               str(psi), str(degree), "3"]
    if eps is not None:
        command.append(str(eps))
    raw = PICKLES / f"enr_{psi}_{degree}_3_{eps or 1.0}_m1.pkl"
    final = PICKLES / (stem + ".pkl")
    if raw.exists() or final.exists():
        raise FileExistsError(f"Unrecorded pickle present for {stem}")
    with (OUT / "logs" / (stem + ".log")).open("x") as log:
        print(f"Driver: {driver}\nSetup: {setup}\nProjection: {msg}", file=log, flush=True)
        subprocess.run(command, cwd=PICKLES, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    raw.rename(final)
    record(state, psi, degree, setup)
    publish(state, f"Completed {stem}.")
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--high-driver", type=Path, default=PROJECT / "src/enrich_run.py")
    args = parser.parse_args()
    state = json.loads(STATE.read_text())
    try:
        if not gate(state) or args.gate_only:
            return
        driver = args.high_driver.resolve()
        projection_note = ("Runtime estimates scale measured time by the number of monomial pairs "
                           "(27,590, 76,680 and 190,605 at degrees 12, 14 and 16). When ψ differs, "
                           "estimates also apply the relative degree-12 times in the repository logs. "
                           "Each new default measurement recalibrates subsequent estimates. A variant "
                           "at the same ψ and degree uses the measured default time.")
        if projection_note not in state["notes"]:
            state["notes"].append(projection_note)
        for degree in (14, 16):
            for psi in (0.8, 0.9, 0.95):
                fit(state, psi, degree, "default", driver)
        highest = max(r["k"] for r in state["completed"] if r["psi"] == 0.9 and r["setup"] == "default")
        variant_driver = driver if highest > 12 else PROJECT / "src/enrich_run.py"
        for eps in (0.7, 1.4):
            fit(state, 0.9, highest, f"eps{eps}", variant_driver, eps=eps)
        for weight in (0.15, 0.6):
            fit(state, 0.9, highest, f"wnear{weight}", variant_driver, weight=weight)
        publish(state, f"Completed the scheduled series with {len(state['completed'])} measured fits.")
    except Exception as e:
        publish(state, f"Interrupted while processing the series. {type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
