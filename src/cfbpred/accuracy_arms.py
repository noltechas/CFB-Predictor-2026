"""Training-recipe and output-head arms for the football pregame model.

Runs only on GitHub Actions. One data load per season, then every arm x seed is a
forked single-thread fit. Each fold trains through year-1 and predicts `year`;
nothing is published and no pipeline state is saved. Closing lines are used only
to grade, after the forecasts exist.

    python -m cfbpred.accuracy_arms fit --year 2025 --seeds 0 1 2 --arms base gauss512
    python -m cfbpred.accuracy_arms grade --years 2021 2022 2023 2024 2025
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cfbpred.architecture_research_net import IndependentEnsembleLinear
from cfbpred.config import N_MARGIN_BINS, N_TOTAL_BINS
from cfbpred.ensemble import median_readout
from cfbpred.model import MARGIN_CENTRES, TOTAL_CENTRES, margin_bin, smoothed_targets, total_bin
from cfbpred.player_sequence_train import _ce, fit, predict

VARIANT = "full_context_v5a_fcs"                 # the live v10 network and inputs
OUT = Path("models/experiments/accuracy_arms")
# head: free softmax bins (live) or centre+spread with one learned shape per bin.
# schedule: live = constant 2e-3 at batch 2048 for 14 epochs (~250 optimiser steps).
ARMS = {
    "base": dict(head="softmax", batch=2048, epochs=14, max_lr=None),
    "anneal": dict(head="softmax", batch=2048, epochs=14, max_lr=3e-3),
    "anneal512": dict(head="softmax", batch=512, epochs=10, max_lr=2e-3),
    "gauss": dict(head="gaussian", batch=2048, epochs=14, max_lr=None),
    "gauss512": dict(head="gaussian", batch=512, epochs=10, max_lr=2e-3),
}


class GaussianLogits(nn.Module):
    """[..., 2] raw outputs -> per-bin logits of a discretised normal times a shared
    learned shape. The shape keeps key numbers (3, 7, 10); one output moves the whole
    distribution instead of 115 logits having to agree on where the game sits."""

    def __init__(self, centres, loc, scale):
        super().__init__()
        self.register_buffer("centres", centres.clone().float())
        self.loc, self.scale = float(loc), float(scale)
        self.shape = nn.Parameter(torch.zeros(len(centres)))

    def forward(self, raw):
        mu = self.loc + self.scale * raw[..., :1]
        sd = self.scale * torch.exp(0.5 * torch.tanh(raw[..., 1:]))
        z = (self.centres - mu) / sd
        return -0.5 * z * z + 5.0 * self.shape


def use_gaussian_heads(model, k=16):
    core = model.pre.core
    width = core.margin.weight.shape[-1]
    core.margin = nn.Sequential(IndependentEnsembleLinear(width, 2, k), GaussianLogits(MARGIN_CENTRES, 0.0, 17.0))
    core.total = nn.Sequential(IndependentEnsembleLinear(width, 2, k), GaussianLogits(TOTAL_CENTRES, 53.0, 16.0))
    hidden = model.pre.roster_head[0].out_features
    model.pre.roster_head[-1] = nn.Sequential(nn.Linear(hidden, 2), GaussianLogits(MARGIN_CENTRES, 0.0, 17.0))
    return model


def fit_annealed(model, d, train_indices, epochs, batch, max_lr, micro=64, fcs_share=1.0):
    """player_sequence_train.fit with a one-cycle rate, a chosen batch and gradient clipping."""
    from cfbpred.train import game_batch
    train_indices = np.asarray(train_indices)
    if (d["G_season"][train_indices] >= 2026).any() or not d["G_labeled"][train_indices].all():
        raise ValueError("Invalid training labels")
    fi = d["G_fbs_inv"]
    fbs, fcs = train_indices[fi[train_indices]], train_indices[~fi[train_indices]]
    n_fcs = int(len(fcs) * fcs_share)
    tm = smoothed_targets(margin_bin(d["G_margin"]), N_MARGIN_BINS)
    tt = smoothed_targets(total_bin(d["G_total"]), N_TOTAL_BINS)
    params = list(model.pre.parameters())
    opt = torch.optim.AdamW(params, lr=max_lr, weight_decay=model.pre.weight_decay)
    steps = epochs * math.ceil((len(fbs) + n_fcs) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=steps, pct_start=.15)
    history = []
    for ep in range(epochs):
        t0 = time.monotonic(); model.train(); seen = 0.0
        sub = np.random.choice(fcs, n_fcs, replace=False) if n_fcs else np.empty(0, np.int64)
        perm = np.random.permutation(np.r_[fbs, sub])
        for start in range(0, len(perm), batch):
            full = perm[start:start + batch]; opt.zero_grad()
            for off in range(0, len(full), micro):
                ids = full[off:off + micro]; j = torch.tensor(ids)
                _, pm, pt = model.pregame(game_batch(d, j, torch.device("cpu")))
                loss = _ce(pm, tm[j], None) + .5 * _ce(pt, tt[j], None)
                seen += float(loss.detach()) * len(ids)
                loss = loss + model.pre.roster_head_weight * _ce(model.pre.roster_margin_logits, tm[j], None)
                (loss * (len(ids) / len(full))).backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step(); sched.step()
        history.append(dict(epoch=ep + 1, game_loss=seen / len(perm), seconds=time.monotonic() - t0))
    return history


STATE = {}


def _one(job):
    arm, seed, epochs_override = job
    torch.set_num_threads(1)
    from cfbpred.player_context_experiment import network
    d, idx, tr, va, year = (STATE[k] for k in ("d", "idx", "tr", "va", "year"))
    a = ARMS[arm]; epochs = epochs_override or a["epochs"]
    t0 = time.monotonic()
    torch.manual_seed(seed); np.random.seed(seed)
    model = network(d, VARIANT)
    if a["head"] == "gaussian":
        use_gaussian_heads(model)
    if a["max_lr"] is None:
        h = fit(model, d, torch.device("cpu"), tr, va, fixed_epochs=epochs, micro_batch_size=64, fcs_share=1.0)
    else:
        h = fit_annealed(model, d, tr, epochs, a["batch"], a["max_lr"])
    pm, pt = predict(model, d, idx, torch.device("cpu"))
    for p in (pm, pt):
        if not torch.isfinite(p).all() or not torch.allclose(p.sum(-1), torch.ones(len(p)), atol=1e-4):
            raise ValueError(f"Invalid probabilities: {arm} s{seed}")
    np.savez_compressed(OUT / f"{arm}_{year}_s{seed}.npz", pm=pm.numpy(), pt=pt.numpy())
    print(f"[arms {year}] {arm} s{seed}: loss {h[0]['game_loss']:.3f} -> {h[-1]['game_loss']:.3f}, "
          f"{(time.monotonic() - t0) / 60:.1f} min", flush=True)
    return arm, seed


def source_json():
    latest = json.loads(Path("models/player_sequence_production/refreshes/latest.json").read_text())
    return Path(latest["run_directory"]) / "context" / "source.json"


def run_fit(year, seeds, arms, epochs=None, workers=4):
    from cfbpred.architecture_experiment import fold_masks
    from cfbpred.player_context_experiment import fold, load
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    base, paths = load(source_json(), VARIANT)
    _, va, te, refit = fold_masks(base, year, None)
    if base["G_season"][refit].max() >= year:
        raise ValueError("Training reaches the forecast season")
    d = fold(base, refit, VARIANT)
    idx = np.flatnonzero(te)
    STATE.update(d=d, idx=idx, tr=np.flatnonzero(refit), va=np.flatnonzero(va), year=year)
    sched = pd.read_parquet(paths["inputs"] / "snapshot_schedule.parquet").set_index("game_id")
    pd.DataFrame(dict(game_id=base["G_gid"][idx], season=year, margin=base["G_margin"][idx].numpy(),
                      total=base["G_total"][idx].numpy(), fbs_fbs=base["G_fbs_fbs"][idx])).join(
        sched[["kick"]], on="game_id").to_parquet(OUT / f"games_{year}.parquet", index=False)
    print(f"[arms {year}] loaded in {(time.monotonic() - t0) / 60:.1f} min: train {refit.sum():,} games "
          f"(FBS-involved {(refit & base['G_fbs_inv']).sum():,}), predict {len(idx):,}", flush=True)
    jobs = [(a, s, epochs) for s in seeds for a in arms]
    with mp.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(_one, jobs):
            pass
    print(f"[arms {year}] all fits done in {(time.monotonic() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- grading
def closing_lines(ids):
    import psycopg
    from cfbpred.publish import dsn
    with psycopg.connect(dsn()) as c:
        rows = c.execute("select game_id, -spread, over_under from public.game_lines where game_id = any(%s)",
                         ([int(i) for i in ids],)).fetchall()
    return pd.DataFrame(rows, columns=["game_id", "line_m", "line_t"]).astype(
        {"line_m": float, "line_t": float}).set_index("game_id")


def readout(pm, pt):
    pm, pt = torch.tensor(pm), torch.tensor(pt)
    return dict(mm=median_readout(pm, MARGIN_CENTRES), em=(pm * MARGIN_CENTRES).sum(-1).numpy(),
                mt=median_readout(pt, TOTAL_CENTRES),
                wp=(pm * (MARGIN_CENTRES > 0).float()).sum(-1).numpy().clip(1e-6, 1 - 1e-6))


def table(years, seeds, arms):
    rows = []
    for y in years:
        g = pd.read_parquet(OUT / f"games_{y}.parquet")
        for a in arms:
            mem = [np.load(OUT / f"{a}_{y}_s{s}.npz") for s in seeds]
            pms, pts = [m["pm"] for m in mem], [m["pt"] for m in mem]
            for name, pm, pt in [*[(f"s{s}", p, t) for s, p, t in zip(seeds, pms, pts)],
                                 ("ens", np.mean(pms, 0), np.mean(pts, 0))]:
                rows.append(g.assign(arm=a, member=name, **readout(pm, pt)))
        if len(arms) > 1:                         # every arm averaged together
            allm = [np.load(OUT / f"{a}_{y}_s{s}.npz") for a in arms for s in seeds]
            rows.append(g.assign(arm="all_arms", member="ens", **readout(
                np.mean([m["pm"] for m in allm], 0), np.mean([m["pt"] for m in allm], 0))))
            for name in TABLES:
                if not (OUT / f"table_{name}_{y}.npz").exists():
                    continue
                r = np.load(OUT / f"table_{name}_{y}.npz")
                for a in [x for x in ("base", "gauss", "gauss512", "anneal512") if x in arms]:
                    mem = [np.load(OUT / f"{a}_{y}_s{s}.npz") for s in seeds]
                    pm, pt = np.mean([m["pm"] for m in mem], 0), np.mean([m["pt"] for m in mem], 0)
                    o = readout(pm, pt)
                    pm, pt = moved(pm, (r["m"] - o["mm"]) / 2), moved(pt, (r["t"] - o["mt"]) / 2)
                    rows.append(g.assign(arm=f"{a}+{name}", member="ens", **readout(pm, pt)))
                o = readout(moved(pm, r["m"] - readout(pm, pt)["mm"]), pt)
                rows.append(g.assign(arm=name, member="ens", **{**o, "mm": r["m"], "em": r["m"], "mt": r["t"]}))
    return pd.concat(rows, ignore_index=True)


def score(f):
    win = (f.margin > 0).astype(float)
    return pd.DataFrame(dict(game_id=f.game_id, m=(f.mm - f.margin).abs(), m_mean=(f.em - f.margin).abs(),
                             sq=(f.em - f.margin) ** 2, t=(f.mt - f.total).abs(),
                             ll=-(win * np.log(f.wp) + (1 - win) * np.log(1 - f.wp)))).set_index("game_id")


def grade(years, seeds, arms):
    f = table(years, seeds, arms)
    lines = closing_lines(f.game_id.unique())
    f = f.join(lines, on="game_id")
    f.to_parquet(OUT / "graded.parquet", index=False)
    print(f"readouts: margin/total = PMF median (live); {len(seeds)} seeds; years {years}")
    for cohort, sel in {"FBS-FBS lined": f.fbs_fbs & f.line_m.notna(), "FBS-FCS lined": ~f.fbs_fbs & f.line_m.notna()}.items():
        c = f[sel & (f.member == "ens")]
        ref = score(c[c.arm == arms[0]])
        one = c[c.arm == arms[0]].set_index("game_id")
        print(f"\n== {cohort}: {len(ref):,} games | line margin {(one.line_m - one.margin).abs().mean():.3f} "
              f"total {(one.line_t - one.total).abs().mean():.3f}")
        for a in c.arm.unique():
            s = score(c[c.arm == a]).loc[ref.index]
            diff = s - ref; se = diff.std() / math.sqrt(len(diff))
            single = f[sel & (f.arm == a) & (f.member != "ens")]
            sm = score(single).m.mean() if len(single) else float("nan")
            by = " ".join(f"{y}:{score(c[(c.arm == a) & (c.season == y)]).m.mean():.3f}" for y in years)
            slope = np.polyfit(c[c.arm == a].em, c[c.arm == a].margin, 1)[0]
            print(f"{a:>22} margin {s.m.mean():.3f} ({diff.m.mean():+.3f} +-{se.m:.3f}) mean-readout {s.m_mean.mean():.3f} "
                  f"rmse {math.sqrt(s.sq.mean()):.3f} | one seed {sm:.3f} | total {s.t.mean():.3f} ({diff.t.mean():+.3f} +-{se.t:.3f}) "
                  f"| logloss {s.ll.mean():.4f} ({diff.ll.mean():+.4f} +-{se.ll:.4f}) | slope {slope:.3f} | {by}")


# ---------------------------------------------------------------- diagnostic only
def ratings(lam=6.0, carry=0.6):
    """Point-in-time offence/defence ridge on final scores: each game's expected margin and
    total from results of earlier days only. A DIAGNOSTIC of what the network leaves on the
    table; it is not an input of any published model."""
    src = json.loads(source_json().read_text())
    inputs = Path(src["inputs"])
    g = pd.read_parquet(inputs / "game_scalars.parquet", columns=["game_id", "season", "margin", "total", "neutral_site"])
    s = pd.read_parquet(inputs / "snapshot_schedule.parquet")[["game_id", "home_team", "away_team", "kick"]]
    g = g.merge(s, on="game_id").reset_index(drop=True); g["day"] = pd.to_datetime(g.kick, utc=True).dt.floor("D")
    teams = pd.Index(sorted(set(g.home_team) | set(g.away_team))); n = len(teams)
    hh, aa = teams.get_indexer(g.home_team), teams.get_indexer(g.away_team)
    site = 1.0 - g.neutral_site.fillna(0).astype(float).to_numpy()
    y, t = g.margin.to_numpy(float), g.total.to_numpy(float)
    ph, pa = (t + y) / 2, (t - y) / 2
    out = np.full((len(g), 2), np.nan)
    # unknowns: offence[n], defence[n], league points per team, half the home edge
    k = 2 * n + 2; prior = np.zeros(k); prior[-2], prior[-1] = 26.0, 1.3
    reg = np.r_[np.full(2 * n, lam), 100.0, 400.0]
    for _, idx in sorted(g.groupby("season").indices.items()):
        idx = idx[np.argsort(g.day.to_numpy()[idx], kind="stable")]; day = g.day.to_numpy()[idx]
        A = np.diag(reg); b = reg * prior; r = prior.copy()
        for d in np.unique(day):
            q = idx[day == d]; h, a = hh[q], aa[q]
            eh = r[h] - r[n + a] + r[-2] + site[q] * r[-1]; ea = r[a] - r[n + h] + r[-2] - site[q] * r[-1]
            out[q, 0], out[q, 1] = eh - ea, eh + ea
            for i in q[~np.isnan(y[q])]:
                for off, dfn, sgn, pts in ((hh[i], aa[i], 1.0, ph[i]), (aa[i], hh[i], -1.0, pa[i])):
                    c = np.array([off, n + dfn, 2 * n, 2 * n + 1]); v = np.array([1.0, -1.0, 1.0, sgn * site[i]])
                    A[np.ix_(c, c)] += np.outer(v, v); b[c] += v * pts
            r = np.linalg.solve(A, b)
        prior = carry * r; prior[-2], prior[-1] = r[-2], r[-1]
    return pd.DataFrame(out, columns=["rating_margin", "rating_total"], index=g.game_id.to_numpy())


# ---------------------------------------------------------------- a different learner
TABLES = {
    "gbm": dict(),                               # trees on the live network's own scalar inputs
    "gbm_recent": dict(half_life=6.0),
    "ridge": dict(linear=True),
    "gbm_ratings": dict(ratings=True),           # diagnostic: the same plus our own ratings
    "ridge_ratings": dict(linear=True, ratings=True),
}


def table_model(X, cols, y, t, season, trn, te, seed=0, linear=False, half_life=None, **_):
    """Margin and total from the scalar table, trained on both team orders."""
    from cfbpred.consistent_net import swap_schema
    game = [c for c in cols if c in ("rating_margin", "rating_total")]
    core = [i for i, c in enumerate(cols) if c not in game]
    perm, sign = swap_schema([cols[i] for i in core])
    Xs = X.copy(); Xs[:, core] = X[:, core][:, perm] * sign
    if "rating_margin" in game:
        Xs[:, cols.index("rating_margin")] *= -1
    w = np.ones(2 * len(trn))
    if half_life:
        w = np.tile(0.5 ** ((season[trn].max() - season[trn]) / half_life), 2)
    out = {}
    if linear:
        both = np.r_[X[trn], Xs[trn]].astype(np.float64)
        mu, sd = np.nan_to_num(np.nanmean(both, 0)), np.nan_to_num(np.nanstd(both, 0), nan=1.0); sd[sd < 1e-6] = 1
        f = lambda A: np.clip(np.nan_to_num((A - mu) / sd), -5, 5)
        A = f(both); G = (A * w[:, None]).T @ A + 300.0 * np.eye(A.shape[1])
        for name, target, flip in (("m", y, -1.0), ("t", t, 1.0)):
            v = np.r_[target[trn], flip * target[trn]]; m0 = np.average(v, weights=w)
            beta = np.linalg.solve(G, (A * w[:, None]).T @ (v - m0))
            out[name] = 0.5 * ((m0 + f(X[te]) @ beta) + flip * (m0 + f(Xs[te]) @ beta))
        return out
    import lightgbm as lgb
    for name, target, flip in (("m", y, -1.0), ("t", t, 1.0)):
        ps = []
        for sd_ in (seed, seed + 1):
            P = dict(objective="regression", learning_rate=.03, num_leaves=20, min_data_in_leaf=120, feature_fraction=.3,
                     bagging_fraction=.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=sd_, num_threads=0)
            m = lgb.train(P, lgb.Dataset(np.r_[X[trn], Xs[trn]], np.r_[target[trn], flip * target[trn]], weight=w), num_boost_round=600)
            ps.append(0.5 * (m.predict(X[te]) + flip * m.predict(Xs[te])))
        out[name] = np.mean(ps, 0)
    return out


def run_tables(years):
    from cfbpred.architecture_experiment import fold_masks
    from cfbpred.player_context_experiment import load
    OUT.mkdir(parents=True, exist_ok=True)
    base, _ = load(source_json(), VARIANT)
    X, cols = base["G_raw_scalars"].astype(np.float32), list(base["scalar_cols"])
    R = ratings().reindex(base["G_gid"]).to_numpy(np.float32)
    y, t = base["G_margin"].numpy().astype(float), base["G_total"].numpy().astype(float)
    for year in years:
        _, _, te, refit = fold_masks(base, year, None)
        trn, idx = np.flatnonzero(refit), np.flatnonzero(te)
        assert np.array_equal(pd.read_parquet(OUT / f"games_{year}.parquet").game_id.to_numpy(), base["G_gid"][idx])
        for name, cfg in TABLES.items():
            t0 = time.monotonic()
            A, c = (np.concatenate([X, R], 1), cols + ["rating_margin", "rating_total"]) if cfg.get("ratings") else (X, cols)
            r = table_model(A, c, y, t, base["G_season"].astype(float), trn, idx, **cfg)
            np.savez_compressed(OUT / f"table_{name}_{year}.npz", **r)
            print(f"[tables {year}] {name}: margin {np.abs(r['m'] - y[idx]).mean():.3f} total {np.abs(r['t'] - t[idx]).mean():.3f} "
                  f"({time.monotonic() - t0:.0f}s)", flush=True)


def moved(p, delta):
    """Each PMF row shifted by delta bins (linear between bins, mass kept in the end bins)."""
    p = np.asarray(p, np.float64); n = p.shape[1]; k = np.floor(delta).astype(int); f = delta - k
    out = np.zeros_like(p); rows = np.arange(len(p))[:, None]; j = np.arange(n)[None]
    for step, w in ((k, 1 - f), (k + 1, f)):
        np.add.at(out, (rows, np.clip(j + step[:, None], 0, n - 1)), p * w[:, None])
    return out


def probe(years, arm="base"):
    f = pd.read_parquet(OUT / "graded.parquet")
    f = f[(f.arm == arm) & (f.member == "ens") & f.fbs_fbs & f.line_m.notna()].join(ratings()[["rating_margin"]], on="game_id")
    week = f.groupby("season").kick.transform(lambda k: (pd.to_datetime(k, utc=True) - pd.to_datetime(k, utc=True).min()).dt.days // 7)
    print(f"\n== own point-in-time ratings against the {arm} network ({len(f):,} FBS-FBS games)")
    print(f"ratings alone: margin error {(f.rating_margin - f.margin).abs().mean():.3f}; network {(f.mm - f.margin).abs().mean():.3f}; line {(f.line_m - f.margin).abs().mean():.3f}")
    for name, sel in {"all": week >= 0, "weeks 1-4": week < 4, "weeks 5+": week >= 4}.items():
        c = f[sel]
        for target, col in (("result", "margin"), ("line", "line_m")):
            x, y = c.rating_margin - c.mm, c[col] - c.mm
            w = float((x * y).sum() / (x * x).sum()); se = float(np.sqrt(((y - w * x) ** 2).mean() / (x * x).sum()))
            print(f"{name:>10}: weight on (rating - network) explaining {target} - network: {w:+.3f} +-{se:.3f}")
    held = []
    for y in years[1:]:
        tr, te = f[f.season < y], f[f.season == y]
        x = tr.rating_margin - tr.mm; w = float((x * (tr.margin - tr.mm)).sum() / (x * x).sum())
        held.append(((te.mm + w * (te.rating_margin - te.mm) - te.margin).abs() - (te.mm - te.margin).abs()))
    if held:
        h = pd.concat(held); print(f"blend fitted on earlier years, scored on the next: {h.mean():+.4f} +-{h.std() / math.sqrt(len(h)):.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["fit", "tables", "grade"])
    p.add_argument("--year", type=int); p.add_argument("--years", type=int, nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--epochs", type=int); p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("accuracy_arms runs on GitHub Actions only")
    if a.mode == "fit":
        run_fit(a.year, a.seeds, a.arms, a.epochs, a.workers)
    elif a.mode == "tables":
        run_tables(a.years)
    else:
        grade(a.years, a.seeds, a.arms); probe(a.years, a.arms[0])
