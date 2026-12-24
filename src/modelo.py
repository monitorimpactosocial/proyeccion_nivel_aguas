import csv, json
from datetime import date, timedelta
from pathlib import Path
import numpy as np

ROOT = Path("docs/data")
with (ROOT / "observaciones.csv").open() as f:
    rows = [(date.fromisoformat(r["fecha"]), float(r["nivel"])) for r in csv.DictReader(f)]
rows.sort()
H = np.array([r[1] for r in rows])
D = np.array([H[i]-H[i-1] if (rows[i][0]-rows[i-1][0]).days==1 else np.nan for i in range(1,len(rows))])
rng = np.random.default_rng(2026)

def predict(end, horizon=30, draws=5000):
    d = D[max(0,end-365):end]
    x, y = d[:-1], d[1:]
    ok = np.isfinite(x)&np.isfinite(y)
    X = np.column_stack([np.ones(ok.sum()), x[ok]])
    y = y[ok]
    if len(y)<30 or not np.isfinite(d[-1]):
        raise ValueError("Datos consecutivos insuficientes")
    m0 = np.array([0., .8])
    P0 = np.diag([1., .1])
    P = P0 + X.T@X
    V = np.linalg.inv(P)
    m = V@(P0@m0+X.T@y)
    a = 2+len(y)/2
    b = .01+.5*(np.sum((y-X@m)**2)+(m-m0)@P0@(m-m0))
    var = b/rng.gamma(a,1,size=draws)
    beta = m + (rng.normal(size=(draws,2))@np.linalg.cholesky(V).T)*np.sqrt(var[:,None])
    # Condition posterior on stationary AR coefficient.
    bad = np.abs(beta[:,1])>=1
    while bad.any():
        v = b/rng.gamma(a,1,size=bad.sum())
        beta[bad] = m+(rng.normal(size=(bad.sum(),2))@np.linalg.cholesky(V).T)*np.sqrt(v[:,None])
        var[bad] = v
        bad = np.abs(beta[:,1])>=1
    level = np.full(draws,H[end])
    velocity = np.full(draws,d[-1])
    paths=[]
    for _ in range(horizon):
        velocity=beta[:,0]+beta[:,1]*velocity+rng.normal(size=draws)*np.sqrt(var)
        level=level+velocity
        paths.append(level.copy())
    return np.array(paths)

p = predict(len(H)-1)
forecast=[]
for i,v in enumerate(p):
    q=np.quantile(v,[.025,.1,.5,.9,.975])
    forecast.append(dict(fecha=str(rows[-1][0]+timedelta(days=i+1)),q025=q[0],q10=q[1],mediana=q[2],q90=q[3],q975=q[4],prob_crecimiento=float(np.mean(v>H[-1]))))
metrics={}
for h in [1,3,7,15,30]:
    errors=[]; baseline=[]; coverage=[]
    for end in range(max(61,len(H)-120),len(H)-h):
        if (rows[end+h][0]-rows[end][0]).days!=h: continue
        try: v=predict(end,h,500)[-1]
        except ValueError: continue
        errors.append(abs(np.median(v)-H[end+h]))
        baseline.append(abs(H[end]-H[end+h]))
        coverage.append(np.quantile(v,.025)<=H[end+h]<=np.quantile(v,.975))
    if errors: metrics[str(h)]=dict(n=len(errors),mae=float(np.mean(errors)),mae_persistencia=float(np.mean(baseline)),cobertura95=float(np.mean(coverage)))
result=dict(modelo="AR(1) bayesiano de incrementos, ventana móvil 365 días",fecha_corte=str(rows[-1][0]),nivel=float(H[-1]),pronosticos=forecast,validacion=metrics)
(ROOT/"pronostico.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))

archive = ROOT / "archivo"
archive.mkdir(exist_ok=True)
from datetime import datetime, timezone
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
(archive / f"{result['fecha_corte']}_{stamp}.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
