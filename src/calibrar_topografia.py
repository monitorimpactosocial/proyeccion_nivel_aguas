from mapa_concepcion import *
# Calibración exploratoria de umbral topográfico conectado al cauce.
# No publicar escenarios si no hay suficiente evidencia de calibración.
import csv
from scipy import ndimage as ndi
from rasterio.merge import merge
from rasterio.warp import reproject
with (OUT/"observaciones.csv").open() as fp:
    stages={r["fecha"]:float(r["nivel"]) for r in csv.DictReader(fp)}
stage=stages.get(recent.datetime.date().isoformat())
if stage is not None and (bv&rv).mean()>=.60:
    dem=np.full((800,800),np.nan,dtype="float32")
    tile="Copernicus_DSM_COG_10_S24_00_W058_00_DEM"
    with rasterio.open(f"https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif") as src:
        reproject(rasterio.band(src,1),dem,src_transform=src.transform,src_crs=src.crs,src_nodata=src.nodata,dst_transform=grid,dst_crs="EPSG:4326",dst_nodata=np.nan,resampling=Resampling.bilinear)
    labels,_=ndi.label(bw)
    counts=np.bincount(labels.ravel()); counts[0]=0
    if counts.max()>100:
        channel=labels==counts.argmax()
        _,ix=ndi.distance_transform_edt(~channel,return_indices=True)
        hand=ndi.minimum_filter(dem,size=3)-dem[tuple(ix)]
        threshold=np.full(hand.shape,np.inf)
        threshold[channel]=0
        for h in np.arange(.1,20.1,.1):
            lab,_=ndi.label((hand<=h)|channel)
            connected=np.isin(lab,np.unique(lab[channel]))
            threshold[connected&~np.isfinite(threshold)]=h
        valid=bv&rv&~ndi.binary_dilation(channel,iterations=2)&np.isfinite(dem)
        scores=[]
        for h in np.arange(.1,15,.1):
            sim=(threshold<=h)&valid
            obs=rw&valid
            denom=sim.sum()+obs.sum()
            if denom: scores.append((2*(sim&obs).sum()/denom,h))
        if scores:
            f1,h=max(scores)
            result={"estado":"calibracion_exploratoria_no_validada","f1":float(f1),"s0":float(stage-h),"nivel_observado":stage,"fecha":recent.datetime.date().isoformat(),"advertencia":"Ajuste en una sola escena; no utilizar para decisiones de evacuación."}
            (OUT/"calibracion.json").write_text(json.dumps(result))
