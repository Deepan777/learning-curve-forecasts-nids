"""Forecast outcomes under the protocol rule (Eq. 7) and under the operational budget rule (work package A).

Budget rule (primary in the revision; post hoc, fixed after the protocol):
  B = max(n_min, ceil(k * n_hat)) labelled source flows per class, n_min = 4 (smallest evaluated size).
  verifiable  <=>  n_hat finite and B <= n_max
  unsafe      <=>  verifiable and e_tgt(B) > eps, with e_tgt read from the MEAN target curve, linear in log2 n between
                   adjacent evaluated sizes (exact on the grid). Error is read at the budget itself, so a curve that
                   reaches eps and rises again is judged at B.
  boundary    <=>  n_hat < n_min and the target is met at n_min ("met at the smallest size"): safe under the rule,
                   reported separately and left out of the accuracy denominator (n*_tgt is left-censored there).
  infinite    <=>  n_hat = inf (fitted asymptote >= eps): never verifiable.
Sensitivity variants (columns): protocol rule; pessimistic (largest evaluated size <= B); optimistic (smallest evaluated
size >= B); interval-censored classification (crossing in (last size above eps, first size at or below eps]).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import common as C  # noqa: I001  (sets the import path for lcurve)
from lcurve.fitting import fit, invert, nstar

N_MIN = 4.0
_CACHE = {}


def _err_at(n, e, x):
    """Mean target error at size x, linear in log2 n; nan if x outside [n0, n_max]."""
    if not np.isfinite(x) or x < n[0] - 1e-9 or x > n[-1] + 1e-9:
        return np.nan
    return float(np.interp(np.log2(x), np.log2(n), e))


def base(eps=0.01, pilot=128):
    """One row per forecast with the pilot forecasts (M1, M2), the mean curves and n*_src, n*_tgt at eps."""
    key = (eps, pilot)
    if key in _CACHE:
        return _CACHE[key]
    c = C.curves()
    f0 = C.forecasts().set_index(["sid", "learner"])
    rows = []
    for (sid, L), g in c.groupby(["sid", "learner"]):
        m = g.groupby("n")[["be_val", "be_tgt"]].mean()
        n = m.index.values.astype(float)
        ev, et = m.be_val.values, m.be_tgt.values
        e0 = 1.0 / (2 * g.n_val_a.iloc[0])
        sel = n <= pilot
        fc = {}
        for mdl in ("M1", "M2"):
            if sel.sum() >= 5:
                p, _, _ = fit(n[sel], ev[sel], e0, mdl)
                fc[mdl] = invert(mdl, p, eps)
            else:
                fc[mdl] = np.nan
        r = f0.loc[(sid, L)]
        rows.append(dict(sid=sid, learner=L, kind=r.kind, dataset=r.dataset, family=r.family, heldout=r.heldout,
                         n_max=float(n.max()), fc_M1=fc["M1"], fc_M2=fc["M2"],
                         nstar_src=nstar(n, ev, eps), nstar_tgt=nstar(n, et, eps), n=n, ev=ev, et=et,
                         e_tgt_max=float(et[-1])))
    b = pd.DataFrame(rows)
    _CACHE[key] = b
    return b


def classify(b, col="fc_M2", eps=0.01, k=2.0):
    """Protocol and budget-rule outcomes for forecast column `col`."""
    out = []
    for r in b.itertuples():
        fc = float(getattr(r, col))
        n, et, nm = r.n, r.et, r.n_max
        ob = float(r.nstar_tgt)
        fin = np.isfinite(fc)
        # protocol (Eq. 7) and categories
        fc_in = fin and fc <= nm
        ob_in = np.isfinite(ob)
        cat = ("measurable" if fc_in and ob_in else "both_beyond" if (not fc_in) and (not ob_in)
               else "false_assurance" if fc_in else "conservative_miss")
        p_ver = fc_in and k * fc <= nm
        p_uns = p_ver and ((not ob_in) or ob > k * fc)
        # budget rule
        boundary = fin and fc < N_MIN and et[0] <= eps
        B = float(max(N_MIN, math.ceil(k * fc - 1e-9))) if (fin and np.isfinite(k * fc)) else np.inf
        b_ver = fin and B <= nm
        eB = _err_at(n, et, B) if b_ver else np.nan
        b_uns = bool(b_ver and eB > eps)
        # pessimistic / optimistic grid reads
        lo_n = n[n <= B + 1e-9].max() if b_ver else np.nan
        hi_idx = np.flatnonzero(n >= B - 1e-9)
        hi_n = n[hi_idx[0]] if (b_ver and len(hi_idx)) else np.nan
        pes = bool(b_ver and et[n == lo_n][0] > eps)
        opt = bool(b_ver and et[n == hi_n][0] > eps)
        # interval-censored crossing (first attainment), relative to B
        hit = np.flatnonzero(et <= eps)
        if len(hit):
            U = n[hit[0]]
            Lw = n[hit[0] - 1] if hit[0] > 0 else 0.0
        else:
            U, Lw = np.inf, nm
        if not b_ver:
            ic = "unverifiable"
        elif U <= B + 1e-9:
            ic = "safe"
        elif Lw >= B - 1e-9:
            ic = "unsafe"
        else:
            ic = "undetermined"
        measurable_acc = cat == "measurable" and not boundary
        within = measurable_acc and abs(math.log2(fc / ob)) <= math.log2(k)
        out.append(dict(sid=r.sid, learner=r.learner, kind=r.kind, dataset=r.dataset, family=r.family,
                        heldout=r.heldout, fc=fc, n_max=nm, nstar_tgt=ob, nstar_src=float(r.nstar_src),
                        category=cat, infinite=not fin, boundary=boundary, budget=B, e_tgt_at_B=eB,
                        p_verifiable=p_ver, p_unsafe=p_uns, verifiable=b_ver, unsafe=b_uns,
                        unsafe_pess=pes, unsafe_opt=opt, ic_class=ic, ic_L=Lw, ic_U=U,
                        measurable_acc=measurable_acc, within=within,
                        log2_ratio=math.log2(fc / ob) if measurable_acc else np.nan, e_tgt_max=r.e_tgt_max))
    return pd.DataFrame(out)


def primary(col="fc_M2", eps=0.01, pilot=128, k=2.0):
    """Primary outcome table with the stored label-free scores attached."""
    f = classify(base(eps, pilot), col, eps, k)
    sc = C.forecasts()[["sid", "learner"] + [s for s in C.A.SIGNALS]]
    return f.merge(sc, on=["sid", "learner"], how="left")


def turnbull(L, U, tol=1e-10, it=5000):
    """NPMLE of the distribution of an interval-censored variable with observations in (L, U] (U may be inf).
    Returns support points (right ends of Turnbull intervals) and probability masses."""
    L, U = np.asarray(L, float), np.asarray(U, float)
    lefts = np.unique(L)
    rights = np.unique(U)
    # innermost intervals (q, p]: q a left end, p a right end, no other end strictly inside
    # intervals are (L, U]: at a tie a right end closes before a left end opens (type 0 = right, 1 = left)
    ends = sorted([(x, 1) for x in lefts] + [(x, 0) for x in rights], key=lambda t: (t[0], t[1]))
    inner = []
    for (x0, t0), (x1, t1) in zip(ends[:-1], ends[1:]):
        if t0 == 1 and t1 == 0 and x1 > x0:
            inner.append((x0, x1))
    inner = np.array(inner)
    A_ = np.array([[(l <= q) and (p <= u) for (q, p) in inner] for l, u in zip(L, U)], float)
    s = np.full(len(inner), 1.0 / len(inner))
    for _ in range(it):
        den = A_ @ s
        new = s * (A_ / den[:, None]).sum(0) / len(L)
        if np.max(np.abs(new - s)) < tol:
            s = new
            break
        s = new
    return inner, s


def km(times, events):
    """Kaplan-Meier: arrays of event times and survival just after each."""
    t = np.asarray(times, float); e = np.asarray(events, bool)
    ts, surv, S_ = [], [], 1.0
    for ti in np.unique(t[e]):
        at = (t >= ti).sum(); d = ((t == ti) & e).sum()
        S_ *= 1 - d / at
        ts.append(ti); surv.append(S_)
    return np.array(ts), np.array(surv)
