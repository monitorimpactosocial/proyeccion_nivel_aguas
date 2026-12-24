"""Mapa experimental de agua detectada y edificaciones intersectadas, no órdenes de evacuación."""
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling
from rasterio.features import shapes
from pystac_client import Client
import pyarrow.dataset as ds
import pyarrow.compute as pc
import pyarrow.fs as fs
import shapely
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

BBOX=(-57.50,-23.48,-57.35,-23.33)
OUT=Path("docs/data")
catalog=Client.open("https://earth-search.aws.element84.com/v1")
grid=from_bounds(*BBOX, 800, 800)
def scene(period):
    items=list(catalog.search(collections=["sentinel-2-l2a"],bbox=BBOX,datetime=period,query={"eo:cloud_cover":{"lt":85}},max_items=100).items())
    for item in sorted(items,key=lambda i:i.datetime,reverse=True):
        def band(key,method):
            arr=np.full((800,800),np.nan,dtype="float32")
            with rasterio.open(item.assets[key].href) as src:
                reproject(rasterio.band(src,1),arr,src_transform=src.transform,src_crs=src.crs,src_nodata=src.nodata,dst_transform=grid,dst_crs="EPSG:4326",dst_nodata=np.nan,resampling=method)
            return arr
        g=band("green",Resampling.bilinear)
        s=band("swir16",Resampling.bilinear)
        c=band("scl",Resampling.nearest)
        valid=np.isin(c,[4,5,6,7])&np.isfinite(g)&np.isfinite(s)&((g+s)>0)
        if valid.mean()<.45: continue
        return item,valid,valid&((g-s)/(g+s+1e-6)>0)
    raise RuntimeError("No hay escena con cobertura válida suficiente")
base,bv,bw=scene("2021-10-01/2021-10-31")
from datetime import date,timedelta
today=date.today()
recent,rv,rw=scene(f"{today-timedelta(days=60)}/{today}")
flood=bv&rv&rw&~bw
unknown=~(bv&rv)
unknown_polys=[shape(g) for g,v in shapes(unknown.astype("uint8"),mask=unknown,transform=grid) if v==1]
polys=[shape(g) for g,v in shapes(flood.astype("uint8"),mask=flood,transform=grid) if v==1]
water=unary_union(polys)
fsys=fs.S3FileSystem(anonymous=True,region="us-west-2")
dataset=ds.dataset("overturemaps-us-west-2/release/2026-11-18.0/theme=buildings/type=building/",filesystem=fsys,format="parquet")
w,s,e,n=BBOX
flt=(pc.field("bbox","xmin")<e)&(pc.field("bbox","xmax")>w)&(pc.field("bbox","ymin")<n)&(pc.field("bbox","ymax")>s)
table=dataset.to_table(columns=["id","geometry"],filter=flt)
features=[]
for row in table.to_pylist():
    geom=shapely.make_valid(shapely.from_wkb(row["geometry"]))
    if not geom.is_empty and geom.intersects(water):
        features.append({"type":"Feature","geometry":mapping(geom),"properties":{"id":row["id"],"estado":"Intersección con agua nueva detectada; requiere inspección"}})
result={"type":"FeatureCollection","features":features,"metadata":{"escena":recent.id,"fecha":recent.datetime.isoformat(),"referencia":base.id,"cobertura_valida":float((bv&rv).mean()),"edificaciones_inventario":len(table),"bbox":BBOX,"metodo":"MNDWI > 0, comparación con referencia; no confirma inundación interior ni ocupación"}}
OUT.mkdir(exist_ok=True,parents=True)
(OUT/"sin_datos.geojson").write_text(json.dumps({"type":"FeatureCollection","features":[{"type":"Feature","geometry":mapping(unary_union(unknown_polys)),"properties":{}}]}))
(OUT/"exposicion.geojson").write_text(json.dumps(result,allow_nan=False))
(OUT/"agua_nueva.geojson").write_text(json.dumps({"type":"FeatureCollection","features":[{"type":"Feature","geometry":mapping(water),"properties":{}}]},allow_nan=False))
