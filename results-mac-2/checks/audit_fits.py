"""Read-only run-2 check. Use the native .venv/bin/python -B; add --final for completeness."""
import argparse
import csv
from decimal import Decimal
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time

import mpmath as mp
import numpy as np

OUT = Path(__file__).resolve().parents[1]
PROJECT = OUT.parent
FIRST = PROJECT / "results-mac"
SRC = PROJECT / "src"
HEAD = "ffcd2e6be2482457d5e1c7cdac4b137bb49f1aa8"
COLUMNS = ["ψ", "degree", "setup", "iterations", "converged (yes/no)", "fitted peak ρ",
           "predicted ρ", "gap %", "fit residual", "wall time", "peak memory"]
WIDTHS = (0.5, 0.7, 0.85, 1., 1.2, 1.4)
WINDOW, RTOL, CAP = 20, 1e-4, 600


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, *, rel=2e-13, abs_tol=0):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def rounded_match(value, printed):
    # Half of one least significant printed decimal, with a binary64 roundoff allowance.
    last_place = 10.0 ** Decimal(printed).as_tuple().exponent
    return abs(value - float(printed)) <= 0.5 * last_place + math.ulp(float(value))


def stmt(pattern, log):
    matches = re.findall(pattern, log, re.M)
    check(len(matches) == 1, f"expected one log match for {pattern!r}, found {len(matches)}")
    return matches[0]


def stem(psi, degree, setup):
    return f"psi{psi}_k{degree}_{setup}"


def schedule():
    cases = [(.9, 12, "default")]
    def quintic(psi, degree, width):
        return psi, degree, ("default" if width == 1.0 else f"eps{width}")
    cases.extend(quintic(p,16,e) for p,e in ((.9,.7),(.9,1.),(.9,1.4),(.8,1.),(.95,1.)))
    cases.extend(quintic(.9,k,e) for k in (14,16) for e in WIDTHS)
    cases.extend(quintic(p,16,e) for p in (.8,.95) for e in (.7,1.4))
    cases.append((.9,18,"default"))
    cases.extend((p,k,"k3") for k in (10,12,14) for p in (.6,.8))
    return list(dict.fromkeys(cases))


def first_run_integrity():
    expected = json.loads((OUT / "checks/first_run_hashes.json").read_text())
    actual = {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in FIRST.rglob("*") if p.is_file()}
    check(expected == actual, "first-run file set or SHA-256 digest changed")
    git = ["git","-C",str(PROJECT)]
    check(subprocess.check_output(git+["rev-parse","HEAD"], text=True).strip() == HEAD,
          "checkout HEAD differs from the pulled input revision")
    subprocess.run(git+["diff","--exit-code","HEAD","--",".",":(exclude)results-mac",
                        ":(exclude)results-mac-2"], check=True)
    check(not subprocess.check_output(git+["ls-files","--others","--exclude-standard","--","src","logs"]),
          "untracked source or archive files appeared")
    print(f"Verified SHA-256 of all {len(actual)} original run files and repository source against {HEAD[:7]}.")


@lru_cache(maxsize=5)
def prediction(family, psi):
    with mp.workdps(40):
        p = mp.mpf(str(psi))
        if family == "quintic":
            sys.path.insert(0, str(SRC))
            try:
                from verify_periods import mass, vanishing_period
            finally:
                sys.path.pop(0)
            two_thirds = mp.mpf(2)/3
            constant = mp.mpf(24)/5 * (2 * mp.pi**2)**(2 * two_thirds)
            return float(constant * (mass(p)/vanishing_period(p)**2)**two_thirds / 120)
        x = 1-p**4
        f0 = mp.hyp2f1(mp.mpf(1)/8, mp.mpf(1)/8, mp.mpf(1)/2, x)
        f1 = mp.hyp2f1(mp.mpf(5)/8, mp.mpf(5)/8, mp.mpf(3)/2, x)
        alpha = ((1+mp.sqrt(2))*mp.pi/(4*mp.sqrt(2))
                 * (mp.gamma(mp.mpf(3)/8)/mp.gamma(mp.mpf(7)/8))**2)
        ratio = f0/(mp.sqrt(x)*f1)
        return float((2*alpha/mp.pi*ratio-mp.pi/(4*alpha*ratio))**2)


def snapshot():
    for _ in range(10):
        state = json.loads((OUT/"state.json").read_text())
        reader = csv.DictReader(io.StringIO((OUT/"results.csv").read_text()))
        table = list(reader)
        report = (OUT/"REPORT.md").read_text()
        check(reader.fieldnames == COLUMNS, "unexpected CSV columns")
        if len(table) == len(state["completed"]) and all(
                f"logs/{stem(row['psi'],row['k'],row['setup'])}.log" in report for row in state["completed"]):
            return state, table, report
        time.sleep(0.2)  # state, CSV and report are atomically published in succession
    raise ValueError("state, CSV and report do not describe the same completed run set")


def audit_stopping(row, rec):
    iterations = rec["iterations"]
    check(type(iterations) is int and 0 <= iterations <= CAP, "invalid iteration count")
    losses = np.array(rec["accepted_losses"], dtype=float)
    check(losses.shape == (iterations+1,) and np.isfinite(losses).all() and np.all(losses>=0),
          "invalid accepted loss history")
    check(np.all(np.diff(losses)<0) and losses[-1] == rec["training_loss"],
          "accepted losses did not strictly descend through the stored final objective")
    if iterations >= WINDOW:
        changes = (losses[:-WINDOW] - losses[WINDOW:]) / losses[:-WINDOW]
        check(np.all(changes[:-1]>=RTOL), "solver continued past an earlier qualifying window")
        rel = changes[-1]
        check(close(rel,rec["last20rel"],abs_tol=2e-15), "stored 20-step relative change differs")
        check(close(rel,row["last20rel"],abs_tol=2e-15), "state row 20-step relative change differs")
        converged = bool(rel < RTOL)
    else:
        check(rec["last20rel"] is None and row.get("last20rel") is None,
              "window populated before 20 accepts")
        converged = False
    reason = rec["stop_reason"]
    check(type(rec["converged"]) is bool and rec["converged"] == converged, "wrong convergence flag")
    if converged:
        check("threshold" in reason, "converged fit missing threshold stop reason")
    elif iterations == CAP:
        check(reason=="iteration cap", "missing cap stop reason")
    else:
        check("damping limit" in reason, "early nonconvergence missing stall explanation")
    return losses


def compare_120(run, losses):
    path = FIRST / "logs" / (run+".log")
    if not path.exists():
        return
    old = re.search(r'Accepted iteration 120, training loss ([0-9.eE+-]+)',path.read_text())
    if old is None:
        return
    if len(losses)<=120:
        print(f"  First run logged step 120, new fit ended at step {len(losses)-1}.")
        return
    text = old[1]
    delta = losses[120] - float(text)
    if rounded_match(losses[120], text):
        print(f"  Step 120 matched the archived loss at its printed precision ({text}).")
    else:
        print(f"  TRAJECTORY FLAG: step 120 archived={text}, current={losses[120]:.17g}, "
              f"relative difference={delta/float(text):+.3e}. The difference exceeds the rounding "
              "of the archived log; inspect rank, kernel and initialization before interpreting this pair.")


def quintic_settings(row, rec, log):
    p, k, setup = row["psi"], row["k"], row["setup"]
    width = 1.0 if setup=="default" else float(setup.removeprefix("eps"))
    check(width == rec["eps_factor"] == row["eps_factor"], "width differs between setup and metadata")
    check(tuple(map(float,stmt(r'Native bounded fitter; seed=(\d+), n_w=(\d+), MORSE=(\d+), '
            r'PDEC=(\d+), WNEAR=([\d.]+), A0=([\d.]+), eps_factor=([\d.]+), cap=(\d+), '
            r'window=(\d+), relative tolerance=([\deE.+-]+)', log)))
            == (5,3,1,8,.3,1.,width,600,20,1e-4), "logged settings differ from the prescription")
    coeff_count = {12:290,14:660,16:1424,18:2904}[k]
    check(len(rec["c"]) == coeff_count and len(rec["a"]) == rec["n_w"] == 3 and rec["p"] == 8,
          "incorrect count of coefficients or enrichment profile")
    check(np.isfinite(rec["a"]).all(), "nonfinite enrichment amplitudes")
    rank,total = map(int,stmt(r'SVD kept (\d+) of (\d+) directions;',log))
    check(0 < rank == rec["rank"] == row["rank"] <= total == coeff_count, "invalid SVD rank")
    check("Training features: 22500 points," in log, "wrong training set size")
    check(math.isfinite(rec["eps"]) and rec["eps"]>0, "invalid physical width")
    if k==12:
        check(abs(rec["peak"]-93.65)<=.1, "degree-12 gate missed")
    ptxt,ktxt,peak,mc = stmt(r'^psi=([\d.]+) k=\s*(\d+) n_w=3 .*? peak (\S+)  predicted (\S+)',log)
    check((float(ptxt),int(ktxt))==(p,k) and rounded_match(rec["peak"],peak)
          and rounded_match(rec["pred"],mc), "rounded fit log does not match stored metric or MC prediction")
    steps,end,why = stmt(r'Fit complete after (\d+) accepted iterations; training loss ([\deE.+-]+); '
                         r'last20rel=\S+; stop reason: ([^;]+);',log)
    check((int(steps),why)==(rec["iterations"],rec["stop_reason"]) and rounded_match(rec["training_loss"],end),
          "quintic stop line differs from numeric results")


def k3_settings(row,rec,log):
    p, k = row["psi"], row["k"]
    check(row["setup"]=="k3" and rec["family"]=="K3", "wrong K3 family label")
    check(f"K3 psi={p} k={k}, seed=5, 3000 training and 3000 validation lines" in log and
          "240 random plus 30 high/30 low starts" in log, "unexpected K3 sample/search setup")
    check(0 < rec["rank"] == row["rank"] <= len(rec["c"]), "impossible K3 rank")
    check(close(rec["pred"],prediction("K3",p)), "K3 pickle prediction differs from closed form")
    check(rec["peak"] == max(rec["rmax"],max(o["rho"] for o in rec["found"])), "K3 peak inconsistent")
    peak,pred,sigma = stmt(r'K3 peak (\S+), prediction (\S+), global validation sigma (\S+),',log)
    check(all(rounded_match(rec[key],v) for key,v in zip(("peak","pred","sigma"),(peak,pred,sigma))),
          "printed K3 result differs")
    steps,why,obj = stmt(r'Fit ended after (\d+) accepted iterations: ([^,]+), training loss (\S+)',log)
    check((int(steps),why)==(rec["iterations"],rec["stop_reason"]) and rounded_match(rec["training_loss"],obj),
          "K3 stop line differs from pickle")


def audit_row(row, csvrow, report):
    p, k, setup = row["psi"], row["k"], row["setup"]
    run = stem(p,k,setup)
    log = (OUT/"logs"/(run+".log")).read_text()
    with (OUT/"pickles"/(run+".pkl")).open("rb") as f:
        rec, = pickle.load(f)
    check((rec["psi"],rec["k"]) == (p,k) and np.isfinite(rec["c"]).all(), "bad seed family or coefficients")
    family = row["family"]
    check(family in ("quintic","K3"),"unknown family")
    if family=="quintic":
        quintic_settings(row,rec,log)
    else:
        k3_settings(row,rec,log)
    losses = audit_stopping(row,rec)
    for key in ("iterations","converged","peak","sigma","training_loss","stop_reason"):
        check(row[key] == rec[key], f"state and pickle disagree on {key}")
    check(close(row["pred"],prediction(family,p)), "state prediction differs from independent period calculation")
    seconds = float(stmt(r'^real ([\d.]+)$',log))
    rss = int(stmt(r'^\s*(\d+)\s+maximum resident set size\s*$',log))
    check(seconds > 0 and rss > 0 and (row["seconds"],row["rss_bytes"]) == (seconds,rss), "timing/RSS mismatch")
    check((float(csvrow["ψ"]),int(csvrow["degree"]),csvrow["setup"]) == (p,k,setup), "CSV key/order mismatch")
    check(csvrow["converged (yes/no)"] == ("yes" if rec["converged"] else "no"),"CSV convergence mismatch")
    expected = (rec["iterations"],rec["peak"],row["pred"],100*(rec["peak"]-row["pred"])/row["pred"],
                rec["sigma"],seconds,rss)
    for col,v in zip(["iterations",*COLUMNS[5:]], expected):
        check(float(csvrow[col])==v, f"CSV mismatch for {col}")
    line = stmt(r'^\| [^\n]+\(logs/'+re.escape(run)+r'\.log\) [^\n]+$',report)
    check(f"| {rec['peak']:.6f} | {row['pred']:.6f} |" in line and
          f"| {row['stop_reason']} |" in line,"report values differ")
    print(f"{run}: {rec['iterations']} accepted; {rec['stop_reason']}; "
          f"ρ={rec['peak']:.7f}, {seconds:.2f}s, {rss/2**30:.3f} GiB.")
    if family=="quintic":
        compare_120(run,losses)


def permitted_skip(case, state, report):
    p,k,setup = case
    name = stem(p,k,setup)
    lines = state.get("projections",[])
    for entry in lines:
        if name in entry and "skip" in entry.lower() and entry in report:
            duration = re.search(r'— ([\d.]+) min',entry)
            if duration and float(duration[1]) >= 360:
                return entry
            if setup=="k3" and "optional" in entry.lower():
                return entry
    if case==(.9,18,"default"):
        for entry in lines:
            if entry.startswith("Degree-18") and "skip" in entry.lower() and entry in report:
                if "unavailable" in entry:
                    return entry
                refs={r["k"]:r["rss_bytes"] for r in state["completed"] if
                      r["family"]=="quintic" and r["psi"]==.9 and r["k"] in (14,16) and r["setup"]=="default"}
                est=refs[16]+(refs[16]-refs[14])*(2904-1424)/(1424-660)
                check(est >= 14_000_000_000, "degree-18 skip contradicts memory projection")
                check(f"{est/1e9:.4f} GB" in entry, "degree-18 projected memory differs in report")
                return entry
    return None


def audit_gates(state, cases):
    for entry in state.get("projections", []):
        match = re.match(r'(psi\S+) — ([\d.]+) min', entry)
        if match is not None and match[1] in {stem(*case) for case in cases}:
            check(float(match[2]) <= 360.0 and "skip" not in entry.lower(),
                  f"measured fit conflicts with its runtime decision: {entry}")
    gate = next((s for s in state.get("projections",[]) if s.startswith("Degree-18 memory gate")), None)
    if gate is None:
        check((.9,18,"default") not in cases,"degree 18 ran without a memory projection")
        return
    refs = {r["k"]:r["rss_bytes"] for r in state["completed"] if r["psi"]==.9 and r["k"] in (14,16)
            and r["family"]=="quintic" and r["setup"]=="default"}
    value = refs[16]+(refs[16]-refs[14])*(2904-1424)/(1424-660)
    eligible = value < 14_000_000_000
    check(f"{value/1e9:.4f} GB" in gate and ("Eligible." in gate)==eligible,
          "recorded memory gate differs from extrapolated default RSS values")
    check(eligible or (.9,18,"default") not in cases, "degree 18 ran with disqualifying memory projection")


def audit(final=False):
    first_run_integrity()
    state, table, report = snapshot()
    records = state["completed"]
    cases = [(r["psi"],r["k"],r["setup"]) for r in records]
    expected = schedule()
    check(len(cases)==len(set(cases)), "duplicate fit")
    check(cases == [case for case in expected if case in cases], "unexpected fit or wrong priority order")
    for row,csvrow in zip(records,table):
        name = stem(row["psi"],row["k"],row["setup"])
        try:
            audit_row(row,csvrow,report)
        except Exception as e:
            raise ValueError(f"{name}: {e}") from e
    # The physical eps scale is calculated from fixed points before applying eps_factor.
    for psi in {.8,.9,.95}:
        scales=[]
        for row in records:
            if row["family"]=="quintic" and row["psi"]==psi:
                with (OUT/"pickles"/(stem(psi,row["k"],row["setup"])+".pkl")).open("rb") as f:
                    rec,=pickle.load(f)
                scales.append(rec["eps"]/rec["eps_factor"])
        check(all(close(value,scales[0]) for value in scales), f"inconsistent width scale at psi={psi}")
    audit_gates(state, cases)
    missing = [case for case in expected if case not in cases]
    if final:
        for case in missing:
            why = permitted_skip(case,state,report)
            check(why is not None, f"requested case {case} has no measured result or documented skip")
            print(f"Verified skip {stem(*case)}: {why}")
        measured = {stem(*case) for case in cases}
        check({p.stem for p in (OUT/"pickles").glob("*.pkl")}==measured,"orphan coefficient pickle")
        check({p.stem for p in (OUT/"logs").glob("*.log")}==measured,"orphan full-run log")
        check(not list((OUT/"pickles").glob("*.partial")),"incomplete coefficient pickle")
    print(f"Verified {len(records)} measured fits, CSV rows, report rows and resource measurements.")
    print(f"Final suite audit passed with {len(missing)} documented skips." if final else
          f"Checkpoint audit passed; {len(missing)} possible fits are pending or skipped.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final",action="store_true",help="require a result or documented skip for every requested case")
    audit(parser.parse_args().final)
