// HidroPredict PY: ejecutar en Earth Engine Code Editor, proyecto rapy-415107.
// Detección exploratoria, no constituye una orden de evacuación.
var aoi = ee.Geometry.Rectangle([-57.50,-23.48,-57.35,-23.33]);
var inicio = '2026-12-10', fin = '2026-12-25';
Map.centerObject(aoi,13);
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(aoi).filterDate(inicio,fin).map(function(i){
  var scl=i.select('SCL');
  var valid=scl.eq(4).or(scl.eq(5)).or(scl.eq(6)).or(scl.eq(7));
  var g=i.select('B3'), s=i.select('B11');
  return g.subtract(s).divide(g.add(s)).rename('mndwi').updateMask(valid).copyProperties(i,['system:time_start']);
});
var optical=s2.median().clip(aoi);
var permanent=ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0).gte(90);
var water=optical.gt(0).and(permanent.not()).rename('agua');
var sar=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(aoi).filterDate(inicio,fin).filter(ee.Filter.eq('instrumentMode','IW')).filter(ee.Filter.listContains('transmitterReceiverPolarisation','VV')).select('VV');
var dem=ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(aoi).select('DEM').mosaic().clip(aoi);
var buildings=ee.FeatureCollection('GOOGLE/Research/open-buildings/v3/polygons').filterBounds(aoi).filter(ee.Filter.gte('confidence',0.65));
var sampled=water.reduceRegions({collection:buildings,reducer:ee.Reducer.mean(),scale:20,tileScale:4});
var candidates=sampled.filter(ee.Filter.notNull(['mean'])).filter(ee.Filter.gt('mean',0)).map(function(f){return f.set('estado','candidato_inspeccion_optica').set('inicio',inicio).set('fin_exclusivo',fin);});
Map.addLayer(dem,{min:50,max:120,palette:['blue','green','brown']},'Elevacion',false);
Map.addLayer(optical.mask().not().selfMask(),{palette:['gray']},'Sin observacion optica');
Map.addLayer(water.selfMask(),{palette:['00aaff']},'Agua no permanente detectada');
Map.addLayer(buildings.style({color:'888888',fillColor:'00000000',width:1}),{},'Inventario de edificaciones',false);
Map.addLayer(candidates.style({color:'ff5500',fillColor:'ff550066'}),{},'Candidatas a inspeccion');
print('Escenas opticas',s2.size());
print('Escenas radar disponibles',sar.size());
print('Inventario Google Open Buildings',buildings.size());
print('Candidatas a inspeccion',candidates.size());
Export.table.toDrive({collection:candidates,description:'concepcion_exposicion_gee',folder:'HidroPredict',fileFormat:'GeoJSON'});
Export.image.toDrive({image:dem,description:'concepcion_dem_gee',folder:'HidroPredict',region:aoi,scale:30,maxPixels:1e8});
Export.image.toDrive({image:water.unmask(255).toByte(),description:'concepcion_agua_gee',folder:'HidroPredict',region:aoi,scale:20,maxPixels:1e8});
// 255 = sin observacion. La composicion representa un periodo, no una fecha puntual.
// Radar disponible para una segunda etapa: comparar orbitas relativas y pases equivalentes.
