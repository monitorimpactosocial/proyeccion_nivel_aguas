"""Pronóstico comparativo de 15 días con niveles aguas arriba y lluvia.

Promedia el autorregresivo vigente (pronostico.json) con una regresión bayesiana
directa por horizonte. No reemplaza al pronóstico principal: en la validación
mejora en aguas altas en general, pero no en la crecida de 2026.
"""
import json
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path("docs/data")
DIR = ROOT / "cuenca"
DMH = "https://www.meteorologia.gov.py/nivel-rio/vermas_convencional.php"
ESTACIONES = {"vallemi": "2000086088", "fuerte_olimpo": "2000086010", "bahia_negra": "2000086033"}
PUNTOS = {"concepcion": (-23.40, -57.43), "amambay": (-22.55, -55.90), "vallemi": (-22.16, -57.95),
          "miranda": (-20.45, -56.40), "bahia_negra": (-20.23, -58.17), "corumba": (-19.00, -57.65),
          "caceres": (-16.07, -57.68)}
CERCANOS = ["concepcion", "amambay", "vallemi"]


def niveles(nombre, codigo):
    path = DIR / f"nivel_{nombre}.csv"
    serie = pd.read_csv(path, index_col="fecha").nivel.to_dict()
    for page in (1, 2, 3):
        r = requests.get(DMH, params={"code": codigo, "page": page}, timeout=40)
        r.raise_for_status()
        for tr in BeautifulSoup(r.content, "html.parser").select("tr"):
            c = [td.get_text(strip=True) for td in tr.select("td")]
            if len(c) > 1 and re.fullmatch(r"\d{2}-\d{2}-\d{4}", c[0]):
                m = re.fullmatch(r"(-?\d+(?:[.,]\d+)?)\s*m", c[1])
                if m:
                    serie[datetime.strptime(c[0], "%d-%m-%Y").date().isoformat()] = float(m.group(1).replace(",", "."))
        time.sleep(1)
    s = pd.Series(serie, name="nivel").sort_index()
    s.rename_axis("fecha").to_csv(path)
    s.index = pd.to_datetime(s.index)
    return s


def lluvias():
    """Historia guardada más los últimos 30 días y 16 de pronóstico (Open-Meteo)."""
    hist = pd.read_csv(DIR / "lluvia.csv", index_col="fecha", parse_dates=["fecha"])
    params = dict(latitude=",".join(str(p[0]) for p in PUNTOS.values()),
                  longitude=",".join(str(p[1]) for p in PUNTOS.values()),
                  daily="precipitation_sum", past_days=30, forecast_days=16, timezone="America/Asuncion")
    for intento in range(4):
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=120)
            r.raise_for_status()
            break
        except requests.RequestException:
            if intento == 3:
                raise
            time.sleep(30 * (intento + 1))
    nuevo = {}
    for nombre, punto in zip(PUNTOS, r.json()):
        d = punto["daily"]
        nuevo[nombre] = pd.Series(d["precipitation_sum"], index=pd.to_datetime(d["time"]))
    nuevo = pd.DataFrame(nuevo)
    hoy = pd.Timestamp(date.today())
    total = nuevo.combine_first(hist).sort_index()
    total[total.index < hoy].rename_axis("fecha").to_csv(DIR / "lluvia.csv")
    return total


def main():
    base = json.loads((ROOT / "pronostico.json").read_text(encoding="utf-8"))
    validacion = json.loads((DIR / "validacion.json").read_text())["horizontes"]
    corte = pd.Timestamp(base["fecha_corte"])
    obs = pd.read_csv(ROOT / "observaciones.csv", index_col="fecha", parse_dates=["fecha"]).nivel
    lluvia = lluvias()
    idx = pd.date_range("2009-07-01", corte + timedelta(days=15))
    H = obs.reindex(idx)
    lluvia = lluvia.reindex(idx)
    X = pd.DataFrame(index=idx)
    X["nivel"] = H
    for k in (1, 3, 7):
        X[f"d{k}"] = H - H.shift(k)
    for nombre, codigo in ESTACIONES.items():
        s = niveles(nombre, codigo).reindex(idx).ffill(limit=4)
        X[f"{nombre}_brecha"] = s - H
        X[f"{nombre}_d7"] = s - s.shift(7)
    for n in lluvia:
        X[f"{n}_7"] = lluvia[n].rolling(7).sum()
        X[f"{n}_30"] = lluvia[n].shift(7).rolling(23).sum()
    doy = 2 * np.pi * idx.dayofyear / 365.25
    X["sen"], X["cos"] = np.sin(doy), np.cos(doy)
    cerca = lluvia[CERCANOS].mean(axis=1)

    hs = sorted(int(h) for h in validacion if int(h) <= 15)
    q10 = [validacion[str(h)]["error_q"][0] for h in hs]
    q90 = [validacion[str(h)]["error_q"][1] for h in hs]
    salida = []
    for h in range(1, 16):
        Z = X.copy()
        Z["lluvia_futura"] = cerca.rolling(h).sum().shift(-h)
        y = H.shift(-h) - H
        ok = Z.notna().all(axis=1) & y.notna() & (idx + pd.Timedelta(days=h) <= corte)
        A, t = Z[ok].to_numpy(), y[ok].to_numpy()
        x = Z.loc[corte].to_numpy()
        if not np.isfinite(x).all():
            raise ValueError("Faltan datos recientes de la cuenca")
        mu, sd = A.mean(0), A.std(0) + 1e-9
        M = np.column_stack([np.ones(len(A)), (A - mu) / sd])
        P = np.eye(M.shape[1]) * 10.0
        P[0, 0] = 1e-6
        coef = np.linalg.solve(P + M.T @ M, M.T @ t)
        cuenca = H[corte] + float(np.r_[1, (x - mu) / sd] @ coef)
        ar = base["pronosticos"][h - 1]["mediana"]
        mediana = (cuenca + ar) / 2
        salida.append(dict(fecha=str((corte + timedelta(days=h)).date()), mediana=mediana,
                           q10=mediana + float(np.interp(h, hs, q10)), q90=mediana + float(np.interp(h, hs, q90))))
    (ROOT / "pronostico_cuenca.json").write_text(json.dumps(
        dict(fecha_corte=base["fecha_corte"], pronosticos=salida), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
