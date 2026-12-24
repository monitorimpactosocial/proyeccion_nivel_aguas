"""Validación: regresión bayesiana con cuenca (niveles aguas arriba y lluvia) frente al AR actual."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path("docs/data/cuenca")  # ejecutar desde la raíz: python validacion/backtest_cuenca.py docs/data/observaciones.csv
obs = pd.read_csv(sys.argv[1], parse_dates=["fecha"]).set_index("fecha").nivel
idx = pd.date_range("2009-07-01", obs.index.max())
H = obs.reindex(idx)
up = {n: pd.read_csv(HERE / f"nivel_{n}.csv", parse_dates=["fecha"]).set_index("fecha").nivel.reindex(idx).ffill(limit=4)
      for n in ["vallemi", "fuerte_olimpo", "bahia_negra"]}
rain = pd.read_csv(HERE / "lluvia.csv", parse_dates=["fecha"]).set_index("fecha").reindex(idx)

X = pd.DataFrame(index=idx)
X["nivel"] = H
for k in (1, 3, 7):
    X[f"d{k}"] = H - H.shift(k)
for n, s in up.items():
    X[f"{n}_brecha"] = s - H
    X[f"{n}_d7"] = s - s.shift(7)
for n in rain:
    X[f"{n}_7"] = rain[n].rolling(7).sum()
    X[f"{n}_30"] = rain[n].shift(7).rolling(23).sum()
doy = 2 * np.pi * idx.dayofyear / 365.25
X["sen"], X["cos"] = np.sin(doy), np.cos(doy)
LOCAL = rain[["concepcion", "amambay", "vallemi"]].mean(axis=1)


def design(h, future):
    Z = X.copy()
    if future:  # lluvia posterior al corte: en operación proviene del pronóstico meteorológico
        Z["lluvia_futura"] = LOCAL.rolling(min(h, 16)).sum().shift(-min(h, 16))
    return Z


def fit(A, y, lam=10.0):
    mu, sd = A.mean(0), A.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(A)), (A - mu) / sd])
    P = np.eye(Z.shape[1]) * lam
    P[0, 0] = 1e-6
    V = np.linalg.inv(P + Z.T @ Z)
    m = V @ (Z.T @ y)
    a = 2 + len(y) / 2
    b = .01 + .5 * (y @ y - m @ (P + Z.T @ Z) @ m)
    return mu, sd, m, V, b / a


def predict(model, A):
    mu, sd, m, V, s2 = model
    Z = np.column_stack([np.ones(len(A)), (A - mu) / sd])
    return Z @ m, np.sqrt(s2 * (1 + np.einsum("ij,jk,ik->i", Z, V, Z)))


rng = np.random.default_rng(2026)
D = H.diff().to_numpy()
V_H = H.to_numpy()


def ar_median(end, h, draws=400):
    """Réplica del modelo vigente (src/modelo.py)."""
    d = D[max(0, end - 365):end + 1]
    x, y = d[:-1], d[1:]
    ok = np.isfinite(x) & np.isfinite(y)
    A = np.column_stack([np.ones(ok.sum()), x[ok]])
    y = y[ok]
    if len(y) < 30 or not np.isfinite(d[-1]):
        return np.nan
    m0, P0 = np.array([0., .8]), np.diag([1., .1])
    V = np.linalg.inv(P0 + A.T @ A)
    m = V @ (P0 @ m0 + A.T @ y)
    beta = m.copy()
    vel, lev = d[-1], V_H[end]
    for _ in range(h):
        vel = beta[0] + np.clip(beta[1], -.99, .99) * vel
        lev += vel
    return lev


results = {}
for h in (1, 3, 7, 15, 30):
    y_all = H.shift(-h) - H
    rows = []
    for name, future in (("cuenca", False), ("cuenca_lluvia_futura", True)):
        Z = design(h, future)
        ok = Z.notna().all(axis=1) & y_all.notna()
        preds = []
        for year in range(2015, 2027):
            test = ok & (idx.year == year)
            train = ok & (idx < pd.Timestamp(f"{year}-01-01") - pd.Timedelta(days=h))
            if not test.sum() or train.sum() < 700:
                continue
            mean, sd = predict(fit(Z[train].to_numpy(), y_all[train].to_numpy()), Z[test].to_numpy())
            preds.append(pd.DataFrame({"mean": mean, "sd": sd, "y": y_all[test]}, index=idx[test]))
        rows.append((name, pd.concat(preds)))
    base = rows[0][1].index.intersection(rows[1][1].index)
    base = base[::3].union(base[base >= "2026-10-01"])
    ar = pd.Series([ar_median(idx.get_loc(t), h) for t in base], index=base)
    base = ar.dropna().index
    y = y_all[base]
    high = base[(H[base] >= 5).to_numpy()]
    event = base[base >= "2026-10-01"]
    res = {}
    for label, sel in (("todo", base), ("rio_alto_5m", high), ("crecida_2026", event)):
        r = {"n": len(sel), "persistencia": float(y[sel].abs().mean()), "ar_actual": float((ar[sel] - H[sel] - y[sel]).abs().mean())}
        for name, p in rows:
            mix = (p.loc[sel, "mean"] + ar[sel] - H[sel]) / 2
            r["mezcla_" + name] = float((mix - y[sel]).abs().mean())
        res[label] = r
    e = y[high] - (rows[0][1].loc[high, "mean"] + ar[high] - H[high]) / 2
    res["error_q"] = [float(e.quantile(.1)), float(e.quantile(.9))]
    z = (rows[0][1].y - rows[0][1]["mean"]) / rows[0][1].sd
    res["z"] = [float(q) for q in np.quantile(z, [.025, .1, .5, .9, .975])]
    results[h] = res
    print(h, json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in res.items() if k not in ("z", "error_q")}), flush=True)
(HERE / "validacion_mezcla.json").write_text(json.dumps(results, indent=1))
