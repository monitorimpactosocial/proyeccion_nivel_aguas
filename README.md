# HidroPredict PY
Predicción probabilística experimental del nivel del río Paraguay en Concepción.

Versión inicial. No es un sistema oficial de alerta. Los pronósticos requieren datos observados verificados y validación retrospectiva.

La interfaz está en `docs/index.html`. El formato de entrada es CSV con columnas `fecha,nivel`, fecha ISO y altura en metros. No se incluyen observaciones ficticias.

Para publicar: Settings → Pages → Deploy from a branch → main → /docs.


## Cómo estima las personas afectadas

1. `src/actualizar.py` descarga la altura diaria publicada por la DMH y `src/modelo.py` ajusta un modelo autorregresivo bayesiano de los incrementos diarios (30 días).
2. La página ajusta una regresión bayesiana de logit(afectados / población urbana) sobre la altura del río con los registros de `docs/data/afectados_reportados.csv`.
3. La composición por edad y sexo proviene del censo 2022 y las proyecciones del INE.

Es una estimación experimental con pocos registros, no un dato oficial.

## Cómo replicarlo en otro lugar

- Cambiar el código de estación DMH en `src/actualizar.py` y la zona en `src/mapa_concepcion.py` y `src/calibrar_topografia.py`.
- Reemplazar `docs/data/edificaciones_mapa.csv` por el inventario de la nueva zona.
- Reemplazar `docs/data/afectados_reportados.csv` por registros locales de altura y personas afectadas.
- Actualizar en `docs/index.html` la población, la composición por edad y sexo, los grupos prioritarios y el centro del mapa.
- Activar GitHub Actions y GitHub Pages (carpeta `/docs`).
