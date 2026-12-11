"""Ordered Mac run 2 coordinator. Each measured fit is recorded before the next starts."""
import csv
import json
import math
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time

import numpy as np
from report_runs import publish

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent
PICKLES = OUT / "pickles"
LOGS = OUT / "logs"
PRED = {float(v[0]): float(v[3]) for line in (OUT / "checks/verify_periods.log").read_text().splitlines()[1:]
        if (v := line.split())}
FIRST = list(csv.DictReader((PROJECT / "results-mac/results.csv").open()))
SIX_HOURS = 21600
SIZES = {14: 660, 16: 1424, 18: 2904}
K3_SIZES = {10: 172, 12: 385, 14: 0}


def save(state, status):
    state["status"] = status
    publish(state)
    print(status, flush=True)


def name(psi, k, setup):
    return f"psi{psi}_k{k}_{setup}"


def get_record(path):
    with path.open("rb") as f:
        data = pickle.load(f)
    return data[0] if isinstance(data, list) else data


def collect(state, family, psi, k, setup, eps):
    stem = name(psi, k, setup)
    rec = get_record(PICKLES / (stem + ".pkl"))
    log = (LOGS / (stem + ".log")).read_text()
    assert (float(rec["psi"]), int(rec["k"])) == (psi,k)
    seconds = float(re.search(r"^real ([.\d]+)$",log,re.M)[1])
    rss = int(re.search(r"^\s*(\d+)\s+maximum resident set size$",log,re.M)[1])
    assert np.isfinite(rec["c"]).all()
    if family == "quintic":
        assert len(rec["a"]) == rec["n_w"] == 3 and np.isfinite(rec["a"]).all()
        assert rec["eps_factor"] == eps
        losses = np.asarray(rec["accepted_losses"])
        assert len(losses) == rec["iterations"] + 1 and len(losses) <= 601
        assert np.isfinite(losses).all() and (np.diff(losses)<0).all()
        if len(losses)>20:
            changes = np.abs(losses[:-20] - losses[20:]) / losses[:-20]
            assert (changes[:-1] >= 1e-4).all()
            assert bool(changes[-1] < 1e-4) == bool(rec["converged"])
            assert math.isclose(float(changes[-1]),rec["last20rel"],rel_tol=1e-12,abs_tol=1e-15)
        assert rec["converged"] or rec["iterations"] == 600 or rec["stop_reason"] == "damping limit"
    pred = PRED[psi] if family=="quintic" else float(rec["pred"])
    row = dict(family=family, psi=psi, k=k, setup=setup, eps_factor=eps,
               iterations=int(rec["iterations"]), converged=bool(rec["converged"]),
               stop_reason=str(rec["stop_reason"]), peak=float(rec["peak"]), pred=pred,
               sigma=float(rec["sigma"]), seconds=seconds, rss_bytes=rss)
    for key in ("last20rel","training_loss","rank"):
        val=rec.get(key)
        if val is not None: row[key] = int(val) if key=="rank" else float(val)
    assert all(math.isfinite(row[key]) for key in ("peak","pred","sigma","seconds","rss_bytes"))
    state["completed"].append(row)
    return row


def q_estimate(psi,k,eps,state):
    if k == 18:
        ref = next(r for r in state["completed"] if r["psi"]==psi and r["k"]==16 and r["setup"]=="default")
        # Max-iteration scenario, scaling the per-coefficient quadratic operations.
        factor = (SIZES[18]/SIZES[16])**2 * max(1,600/ref["iterations"])
        return ref["seconds"]*factor, f"degree-16 default wall × (2904/1424)² × 600/{ref['iterations']} steps"
    setup = "default" if eps==1 else f"eps{eps}"
    first = [r for r in FIRST if int(r["degree"])==k and float(r["ψ"])==psi]
    ref = next((r for r in first if r["setup"]==setup), next(r for r in first if r["setup"]=="default"))
    # Charge the entire first-run wall time at the 600/120 ratio, including fixed work.
    # The degree 14/16 reference runs at ψ=.9 and degree 16 at all ψ reached the cap.
    return 5*float(ref["wall time"]), f"5 × {ref['wall time']} s for the first-run {ref['setup']} at this ψ and degree"


def k3_estimate(psi,k,state):
    prior = [r for r in state["completed"] if r["family"]=="K3"]
    if not prior:
        return 152*6, "six times the archived 152 s degree-10 scan at ψ = 0.6"
    ref = max(prior, key=lambda r:(r["k"]==k, r["psi"]==psi,r["k"]))
    # Derivative evaluations scale with the monomial basis. Quadratic feature count
    # covers the fit solve. Compare like-for-like measurements as soon as available.
    factor = (K3_SIZES[k]/K3_SIZES[ref["k"]])**2 if k!=ref["k"] else 1.
    return ref["seconds"]*factor, f"{ref['seconds']:.1f} s measured at ψ = {ref['psi']}, degree {ref['k']} × {factor:.2f}"


def try_run(state,priority,psi,k,eps=1.,family="quintic"):
    setup= ("k3" if family=="K3" else ("default" if eps==1.0 else f"eps{eps}"))
    if any((r["psi"],r["k"],r["setup"])==(psi,k,setup) for r in state["completed"]):
        return
    stem=name(psi,k,setup)
    est, why = (q_estimate(psi,k,eps,state) if family=="quintic" else k3_estimate(psi,k,state))
    projection=f"{stem} — {est/60:.1f} min ({why})."
    state["projections"].append(projection)
    if est>SIX_HOURS:
        state["projections"][-1]+=" Skipped under the six-hour rule."
        save(state,f"Skipped {stem}. The single-run projection exceeds six hours.")
        return
    final=PICKLES/(stem+".pkl")
    logfile=LOGS/(stem+".log")
    raw=PICKLES/f"enr_{psi}_{k}_3_{eps}_m1.pkl" if family=="quintic" else final
    if final.exists() or raw.exists() or logfile.exists(): raise FileExistsError(stem)
    save(state,f"Priority {priority} in progress. Running {family} at ψ = {psi}, degree {k}, setup {setup}.")
    driver=OUT/("converged_fit.py" if family=="quintic" else "k3_run.py")
    cmd=["/usr/bin/time","-lp",sys.executable,"-Bu",str(driver),str(psi),str(k)]
    if family=="quintic": cmd += ["3",str(eps)]
    env=os.environ.copy()
    env.update(JAX_ENABLE_X64="1",JAX_PLATFORMS="cpu",PYTHONDONTWRITEBYTECODE="1",VECLIB_MAXIMUM_THREADS="8",OMP_NUM_THREADS="8")
    with logfile.open("x") as log:
        print(f"Priority {priority}\nSetup {setup}\nProjection {projection}",file=log,flush=True)
        subprocess.run(cmd,cwd=PICKLES,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if raw!=final: raw.rename(final)
    r=collect(state,family,psi,k,setup,eps if family=="quintic" else None)
    save(state,f"Completed {stem} after {r['iterations']} accepted iterations. Stop reason: {r['stop_reason']}.")


def memory_gate(state):
    refs={r["k"]:r for r in state["completed"] if r["psi"]==.9 and r["setup"]=="default" and r["k"] in (14,16)}
    if len(refs)!=2:
        state["projections"].append("Degree 18 skipped because a matched degree-14/16 memory measurement is unavailable.")
        return False
    a,b=(refs[k]["rss_bytes"] for k in (14,16))
    est=b+(b-a)*(SIZES[18]-SIZES[16])/(SIZES[16]-SIZES[14])
    allowed=est<14_000_000_000
    state["projections"].append(f"Degree-18 memory gate — peak RSS of {a/1e9:.4f} GB and {b/1e9:.4f} GB in matched ψ = 0.9 default runs at degrees 14 and 16. Linear extrapolation in symmetry-reduced coefficient count (660, 1,424, 2,904) gives {est/1e9:.4f} GB (decimal). The threshold is strictly below 14 GB. " + ("Eligible." if allowed else "Skipped."))
    save(state,"Degree-18 memory projection complete.")
    return allowed


def main():
    state=json.loads((OUT/"state.json").read_text())
    try:
        if not state["completed"]:
            # The first process was started immediately after its driver passed validation.
            path=PICKLES/"psi0.9_k12_default.pkl"
            if not path.exists(): raise FileNotFoundError(path)
            r=collect(state,"quintic",.9,12,"default",1.)
            state["projections"].append("Degree-12 reproduction — 20.0 min from 5 × 240.26 s in the first run.")
            state["checks"].append(f"New-rule degree-12 ψ = 0.9 reproduction: {r['peak']:.6f}, difference {r['peak']-93.65:+.6f} from 93.65. It used {r['iterations']} accepted steps ({r['stop_reason']}).")
            save(state,"Degree-12 reproduction recorded.")
        if abs(state["completed"][0]["peak"]-93.65)>.10:
            raise ValueError("Degree-12 reproduction differs by more than 0.10; inspect before advancing.")
        for psi,eps in ((.9,.7),(.9,1.),(.9,1.4),(.8,1.),(.95,1.)):
            try_run(state,1,psi,16,eps)
        for k in (14,16):
            for eps in (.5,.7,.85,1.,1.2,1.4): try_run(state,2,.9,k,eps)
        for psi in (.8,.95):
            for eps in (.7,1.4): try_run(state,3,psi,16,eps)
        if memory_gate(state): try_run(state,4,.9,18)
        # Compute parameter counts before the optional K3 sequence, using only its own basis.
        sys.path.insert(0,str(PROJECT/"src"))
        import k3psi
        for k in K3_SIZES: K3_SIZES[k]=k3psi.BasisPsi(k).M
        for k in (10,12,14):
            for psi in (.6,.8): try_run(state,5,psi,k,family="K3")
        save(state,f"Finished the requested priority sequence with {len(state['completed'])} measured fits.")
    except BaseException as exc:
        save(state,f"Interrupted. {type(exc).__name__}: {exc}")
        raise


if __name__=="__main__":
    main()
