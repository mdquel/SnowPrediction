# Protocolo de evaluación en la temporada 2025-26 (test independiente)

Fijado el 24-10-2026, **antes de abrir ni calcular nada sobre los valores de
nieve de 2026**. Lo único consultado de esos datos son los nombres de los
ficheros, sus metadatos (rejilla, coordenadas, valor sin dato) y sus huellas
MD5. Una vez comiteado este documento, no se cambia; cualquier desviación se
anota en el apartado 8 con su motivo y su fecha.

## 1. Por qué

El test de 2025 se ha mirado muchas veces mientras se tomaban decisiones
(qué brazo seguir, qué lectura hacer, la combinación exploratoria). La
temporada 2025-26 no ha influido en ninguna decisión, así que es la prueba
independiente de lo que se haya concluido con 2025.

## 2. Datos

- Mapas de HS de los 8 vuelos de la temporada 2025-26: 09-12-2025,
  23-02-2026, 04-03-2026, 12-03-2026, 24-03-2026, 09-04-2026, 07-05-2026 y
  13-05-2026 (envío de Jesús del 23-10-2026). Huellas MD5 en el apartado 9.
- Imágenes del producto de cobertura de nieve de Sentinel-2 de la misma
  temporada (las calcula el IPE-CSIC). Sin ellas no se evalúa.
- Se usan los 8 vuelos. Si dos mapas resultan idénticos (como el 7 y el 14
  de marzo de 2024), se conserva solo uno y se anota.

## 3. Preparación (antes de evaluar, sin mirar métricas)

1. Los mapas de 2026 vienen en otro formato que los de 2021-2025: la rejilla
   del modelo del terreno, EPSG:25830, sin dato = -9999 (-9998 en el
   13-05-2026). El generador de teselas se adapta para tratar ambos valores
   como «sin dato», sin cambiar nada más.
2. Se generan las teselas de 2026 con el mismo generador, los mismos 22
   canales, los canales de satélite v2 (`data/patch_sat_channels.py`) y la
   climatología (`data/patch_clim_channels.py`). Se generan 32 canales: los
   22 originales (0-21), los 8 de satélite v2 (22-29) y los 2 de
   climatología (30-31). Cada modelo elige los suyos con su configuración:
   la red B usa 26 (los originales sin el 5 ni el 14-16, que sustituyen los
   de satélite v2, más los 22-29) y la red con climatología, 28 (los de B
   más el 30 y el 31).
3. **Climatología de 2026: temporadas 2021, 2022 y 2023**, las mismas que la
   de 2025. Los modelos se entrenaron con esa climatología; cambiarla
   introduciría una segunda diferencia. Como análisis aparte, declarado como
   tal, se puede añadir la climatología con 2021-2025.
4. Controles que deben superarse antes de evaluar:
   - las teselas de 2026 reconstruyen el modelo del terreno en su posición
     (como `data/tile_georef.csv` para el resto);
   - el control de `patch_sat_channels.py` para las fechas de 2026;
   - ningún píxel con -9999 o -9998 llega a los objetivos ni a la pérdida;
   - comparación píxel a píxel entre fechas para descartar duplicados.
   Si algún control falla, se corrige la preparación y se repite; los
   controles no miran métricas de los modelos.

## 4. Modelos (congelados: no se reentrena nada)

Mejor época de cada entrenamiento, 3 semillas (7, 42, 123):

| Nombre | Qué es |
|---|---|
| **Combinación (principal)** | Climatología desplazada, por fecha, hasta la media que predice la red B del paso 1 sobre los píxeles volados (`scripts/clim_v1_hybrid.py`) |
| Red con climatología | Bclim del paso 2, tal cual |
| Red con climatología apagada | El mismo Bclim con la climatología a 0 |
| Red B | Brazo B del paso 1 |
| Climatología sola | Sin red |

**Modelo opcional: red de dos cabezas (paso 3).** Todavía no está entrenado
y depende de la valoración (esto lo comento con Hernán). Es la misma ResUNet++ con las mismas
28 entradas que la red con climatología, pero con dos salidas por píxel:
un peso w entre 0 y 1 (cuánto fiarse de la climatología) y una corrección
ΔHS. La predicción es HS = w · climatología + ΔHS, y donde no hay
climatología w vale 0, de modo que todo lo pone ΔHS. Es la versión
aprendida de la combinación explícita. Si se entrena antes de evaluar 2026,
con el mismo protocolo de entrenamiento y 3 semillas, se añade a la tabla
como un modelo más, con las mismas métricas y el criterio 5 del apartado 6.
Si no, no se evalúa en este test.

## 5. Métricas

Las mismas de 2025, con el mismo código:
- R² y SPAEF sobre los píxeles con nieve (HS > 0,01 m) y dato válido;
- dos lecturas: **tal cual** y **con el nivel corregido** por fecha
  (`scripts/clim_v1_level_corrected.py`);
- también con la última época, como lectura secundaria;
- por fecha, para ver si el resultado depende de la época de la temporada.

## 6. Criterios, fijados de antemano

Referencia de ruido: 0,0125 de R² (repetir el mismo entrenamiento).

1. **La combinación supera a la red B tal cual**: diferencia de medias de R²
   mayor que 0,0125 **y** mejora en las 3 semillas.
2. **La combinación supera a la red con climatología tal cual**: mismo
   criterio.
3. **La red con climatología supera a la red B tal cual**: mismo criterio.
4. **La red con la climatología apagada no empeora frente a B** más de
   0,0125 de media.
5. **Solo si se evalúa la red de dos cabezas:** supera a la combinación
   explícita tal cual, con el mismo criterio que el 1.

Cada criterio se informa como cumplido o no cumplido, tal cual sale.

## 7. Qué se publica

Todo lo anterior, se cumplan o no los criterios, con la tabla por semilla y
por fecha. Una sola evaluación: después de verla no se cambia ningún modelo,
dato ni criterio.

## 8. Desviaciones

### Enmienda 1 — 31-10-2026 (antes de abrir los datos de 2026)

Motivo: revisión de Hernán Díaz (correo del 27-10-2026). Se añade antes de
descargar o calcular nada sobre los valores de nieve de 2026.

**8.1. Métricas nuevas.** Se informan para todos los modelos del apartado 4,
con la mejor época y con la última, en 2025 y en 2026. Son descriptivas: los
criterios del apartado 6 no cambian.

1. Correlación de patrón por tesela: coeficiente de Pearson entre la HS
   observada y la predicha, sobre los mismos píxeles que el R² (con nieve,
   HS > 0,01 m, y dato válido). Se calcula en las mismas teselas que el SPAEF
   y se resume con la media sin ponderar y la mediana. No depende del nivel:
   es la medida del dibujo.
2. RMSE y MAE en metros, sobre los mismos píxeles que el R².
3. Métricas a 5 m: dentro de cada tesela, bloques de 5 × 5 píxeles (las
   últimas filas y columnas que no completan un bloque se descartan). El
   valor del bloque es la media de sus píxeles válidos; el bloque cuenta si
   tiene al menos 13 de 25 píxeles válidos. Sobre los bloques con nieve
   (media observada > 0,01 m) se calculan el R², el SPAEF, la correlación de
   patrón, el RMSE y el MAE, igual que a 1 m.

**8.2. Error de nivel.** Para cada modelo y fecha: media predicha menos media
observada sobre los píxeles con nieve de la fecha, en metros. Se informa por
fecha y como media de su valor absoluto.

**8.3. Presentación.** En dos pasos: primero las opciones aplicables, tal
cual; después la lectura con el nivel corregido, como diagnóstico, no como
opción real.

**8.4. Mapa del 13-05-2026.** Jesús Revuelto lo ha sustituido por una versión
corregida (correo del 27-10-2026). La huella del apartado 9 queda como
registro de la versión anterior; la nueva se añade aquí al descargarla,
consultando solo su MD5 y sus metadatos.

Descarga del 31-10-2026 (carpeta MapasOK, enlace de Jesús): llegan de nuevo
los 8 mapas de 2025-26. Solo se calculan las huellas MD5 y se leen los
metadatos; no se abre ningún valor de nieve.
- Los 7 mapas del 09-12-2025 al 07-05-2026 tienen la misma huella que en el
  apartado 9: no han cambiado.
- SD_20260513.tif, versión corregida:
  `b0a13a553262dfd939254856468abdb6`. La anterior era
  `2b27f78f066c855d8503e8e68391da18`.
- Metadatos de los 8: 3696 × 3257 píxeles, 1 m, EPSG:25830, origen
  (709451,87, 4736455,74), float64, sin dato = -9999. El 13-05-2026 ya no
  usa -9998, así que queda resuelta la pregunta del apartado 10.
- Para la evaluación se usa la versión corregida del 13-05-2026.
- La primera entrega (incluida la versión anterior del 13-05-2026) se ha
  borrado; su huella queda en el apartado 9. Los 8 mapas vigentes están en
  `Articulo 1/Data/izas/LiDAR/SnowDepth_2025_26/` (fuera de git), con un
  LEEME.md y sus huellas, comprobadas de nuevo tras moverlos el 31-10-2026.

**8.5. Mapas de marzo de 2024.** Jesús confirma que los mapas del 7 y el
14 de marzo de 2024 tenían un error y los ha corregido. Están en validación,
así que intervienen en la elección de la mejor época. Si se regeneran sus
teselas y se reentrenan los modelos, se hará antes de abrir los datos de
2026, con el mismo protocolo de entrenamiento, y se declarará aquí.

### Enmienda 2 — 3-11-2026 (antes de abrir los datos de 2026)

Motivo: revisión de Hernán Díaz (correo del 2-11-2026).

**8.6. Métricas a 10 m.** Igual que las de 5 m (8.1.3), con bloques de
10 × 10 píxeles: se descartan las 6 últimas filas y columnas de cada tesela
(256 = 25 × 10 + 6) y el bloque cuenta si tiene al menos 51 de 100 píxeles
válidos. Mismas métricas, descriptivas, en 2025 y en 2026.

**8.7. Mapas de marzo de 2024 (aplica 8.5).** Se regeneran las teselas del
7 y del 14 de marzo de 2024 con los mapas corregidos y se reentrenan, con
las mismas semillas y el mismo protocolo de entrenamiento, la red sin
climatología (B) y la red con climatología; la combinación se recalcula con
la nueva red B. Se informa la tabla antes y después en 2025. Los modelos
reentrenados sustituyen a los anteriores en el apartado 4 y son la
referencia del criterio 5 (red de dos cabezas). La climatología no cambia
(temporadas 2021-2023). Todo se hace antes de abrir los datos de 2026.

### Registro — 3-11-2026: imágenes de cobertura de nieve de 2025-26

**8.8.** Llegan las imágenes del producto de cobertura de nieve de la
temporada 2025-26 (enlace de Jesús Revuelto, 3-11-2026): 118 ficheros de 98
fechas, del 03-12-2025 al 28-06-2026. Solo se han consultado sus metadatos,
sus códigos y la fracción de píxeles observados; ninguna estadística de nieve.
- Mismo formato que las temporadas anteriores: rejilla de 10 m (941 × 1025),
  EPSG:25830, códigos 0 (sin observación), 10 (sin nieve) y 11 (nieve).
- Sin imágenes de octubre ni noviembre, como en todas las temporadas
  anteriores (empiezan el 1 de diciembre). Las ventanas de persistencia del
  vuelo del 09-12-2025 solo contienen tres fechas (3, 5 y 8 de diciembre).
- En 18 fechas hay dos o tres ficheros (sufijos «(1)» y «(2)»), que cubren
  zonas en parte distintas y coinciden en un 93-100 % donde se solapan. Se
  aplica la misma regla que en 2021-2025 (`build_sce_index` y
  `patch_sat_channels.py` solo leen `izas_AAAAMMDD.tif`): se usa el fichero
  sin sufijo. Pendiente de confirmar con Jesús qué son; si cambia la regla,
  se declarará aquí antes de abrir los datos de 2026.
- Huellas MD5 de los 118 ficheros: `analysis/sce_2025_26_md5.txt`.

### Registro — 3-11-2026: regeneración de las teselas de marzo de 2024 (aplica 8.7)

**8.9.** Se escribe antes de reentrenar y antes de ver ningún resultado.

*Mapas usados.* `SD_20240307.tif` (`ae0351e09c721e5c12ccd8d2c70658bc`) y
`SD_20240314.tif` (`ef7916863ee111fa66555b987f82ed68`), en
`Articulo 1/Data/izas/LiDAR/SnowDepth_2024_corregidos/`. Se convierten al
formato de los originales (sin dato -9999 a NaN) y se teselan con el mismo
código del generador (`data/regen_mapas_2024.py`, que importa
`data/generate_dataset_v4_ms_sx200.py`). Ejecutado en Vast.ai.

*Control de reproducción.* Antes de escribir nada se regeneran las 95
teselas del 13-02-2024 desde su mapa original y se comparan con las
existentes. Máscara (HS) idéntica y 14 de los 22 canales idénticos; difieren
por redondeo de float32 los canales derivados del MDE:

| Canales | Qué son | Diferencia máxima |
|---|---|---|
| 1-3, 18-20 | pendiente, northness, eastness (1 m y 5 m) | 1e-5 |
| 17 | MDE a 5 m (2000-2300 m) | 0,00195 m |
| 21 | TPI a 5 m | 0,0015 m |

Se atribuye a versiones distintas de las bibliotecas (instancia: opencv
4.14.0, numpy 2.5.4, GDAL 3.12.2; las originales no constan). Con opencv
5.0.0 el resultado es el mismo. Se acepta una tolerancia de 0,005 y el
control queda superado (0 teselas por encima).

*Resultado.* Teselas del 07-03-2024: 52 → 56; del 14-03-2024: 52 → 82
(antes las dos fechas usaban el mismo mapa). Validación: 431 → 465; total:
4892 → 4926. Entrenamiento (2021-2023) y test (2025) no cambian, ni las
estadísticas de normalización, que salen de entrenamiento. La posición de
las teselas nuevas coincide con el MDE (diferencia 0). Las teselas antiguas
se guardan en `_reemplazadas_mapas2024/` dentro del dataset, y los CSV
anteriores como `dataset_v4_ms_sx200_v1.csv` y `data/tile_georef_v1.csv`.
Resumen: `analysis/regen_mapas_2024.json`.

*Canales añadidos.* sat_v2 y clim_v1 de las 138 teselas nuevas con los
mismos scripts (`patch_sat_channels.py`, `patch_clim_channels.py`); controles
de clim_v1 superados (igualdad con el experimento B, 1e-6; causalidad).
Resúmenes: `analysis/sat_v2_canales_regen2024.json` y
`analysis/clim_v1_canales_regen2024.json`.

*No se actualiza* `dataset_v4_ms_sx200_spatial.csv`: sus filas del 7 y del
14 de marzo de 2024 quedan desfasadas. Ningún modelo del apartado 4 usa el
split espacial; si se repite un experimento espacial, se regenerará antes.

*Reentrenamiento.* `scripts/vast_run_regen2024.sh`: B y la red con
climatología, semillas 7, 42 y 123, mismas configuraciones salvo las
carpetas de salida (`results/regen2024/`). La combinación se recalcula con la
nueva B; la climatología sola se vuelve a evaluar como control (mismas
teselas de test: debe salir igual). Se informan las dos tablas, antes y
después, con la mejor época y con la última. Los modelos nuevos son los del
apartado 4 y la referencia del criterio 5, sea cual sea el resultado.

### Registro — 4-11-2026: resultado del reentrenamiento y respuesta de Jesús

**8.10. Resultado del reentrenamiento (8.9).** Test 2025, R² tal cual, media
de las 3 semillas (7 / 42 / 123). Fuentes:
`results/regen2024/resumen_antes_despues.json` y
`analysis/clim_v1_hibrido_regen2024.json`.

| Modelo | Mejor época, antes | Mejor época, después | Última época, antes | Última época, después |
|---|---|---|---|---|
| Red B | 0,196 | 0,231 (0,291 / 0,161 / 0,241) | 0,134 | 0,149 |
| Red con climatología | 0,257 | 0,259 (0,267 / 0,257 / 0,253) | 0,154 | 0,152 |
| Misma red, climatología apagada | 0,210 | 0,177 (0,191 / 0,243 / 0,099) | 0,143 | 0,143 |
| Combinación (nivel de B) | 0,385 | 0,400 (0,416 / 0,388 / 0,397) | 0,340 | 0,346 |

- La climatología sola sale idéntica (diferencia 0): control superado.
- Las configuraciones no usan planificador de la tasa de aprendizaje ni
  parada temprana; la validación solo elige la mejor época. Las diferencias
  en la última época son, por tanto, ruido de repetición del entrenamiento
  (de 0,000 a 0,015), del orden de la referencia de 0,0125.
- Criterios del apartado 6 aplicados a 2025 con los modelos nuevos (mejor
  época; descriptivo, la evaluación del protocolo es 2026):
  1 cumplido (+0,169, 3 de 3); 2 cumplido (+0,142, 3 de 3); 3 no cumplido
  (+0,028, pero 2 de 3: en la semilla 7 la red B supera a la red con
  climatología); 4 no cumplido (−0,054, sobre todo por la semilla 123).
  Con los modelos anteriores se cumplían los cuatro.
- Criterio 5: la referencia es la combinación con la nueva B, 0,400
  (0,416 / 0,388 / 0,397 por semilla).

**8.11. Respuesta de Jesús Revuelto (correo del 4-11-2026).**
- *Ficheros duplicados de cobertura de nieve (8.8):* son imágenes de teselas
  distintas del satélite del mismo día. Basta con una; la otra solo tendría
  sentido si la primera está muy nublada. Se mantiene la regla en todas las
  temporadas: el fichero sin sufijo. No se combinan para no cambiar los
  canales respecto a los del entrenamiento (en 2025 cambiaría el
  09-05-2025, que entra en la ventana del vuelo de test del 21-05-2025).
  Queda cerrado el pendiente del 8.8.
- *Imágenes de noviembre:* se pueden procesar desde el 1 de noviembre (antes
  no tiene sentido: el manto persistente empieza en diciembre). Pendiente de
  decidir con Hernán Díaz. Si se incorporan, se regenerarán sat_v2 y los
  modelos antes de abrir los datos de 2026, y se declarará aquí.
- *Mapas de marzo de 2024:* los del enlace de Jesús tienen las mismas huellas
  MD5 que los usados en 8.9. La misma carpeta trae los 8 mapas de 2025-26,
  con las huellas del 8.4 (solo se calcularon las huellas).
- *Meteorología:* los huecos de la serie son fallos de sensor. La serie de
  equivalente en agua de la nieve (SWE) empieza en 2024: no se usa, y la
  temporada 2025-26 no se analiza.

### Enmienda 3 — 10-11-2026 (antes de abrir los datos de 2026)

Motivo: respuesta de Hernán Díaz (correo del 10-11-2026).

**8.12. Imágenes de noviembre.** No se incorporan. La evaluación de 2026 se
hace con las imágenes de cobertura de nieve tal como están (desde el 1 de
diciembre), igual que en 2021-2025.

**8.13. Red de dos cabezas (criterio 5).** Diseño fijado antes de programarla
y de entrenarla.

*Salida.* Para cada fecha *d* y píxel *x*:

    HS = máx(0, L(d) + w · (C(x) − C̄(d)) + Δ)

- C(x): climatología del píxel (m). C̄(d): su media en la fecha.
- L(d): nivel de la fecha.
- w y Δ: una pareja de valores por tesela, que da la red. w está acotado a
  [0,5; 1,5] y Δ a [−0,5; +0,5] m.
- Al empezar, w = 1 y Δ = 0, de modo que la salida es exactamente la
  combinación.

*Nivel.* Las medias se calculan sobre todos los píxeles volados de la fecha,
como en la combinación (`scripts/clim_v1_hybrid.py`):
- en entrenamiento y validación, L(d) es la media observada de la fecha,
  calculada sobre su mosaico, sin contar dos veces el solape de las teselas;
- en el test, L(d) es la media de la predicción de la red B de la misma
  semilla.

Así la red solo aprende a corregir el dibujo; el nivel lo pone B.

*Climatología de entrenamiento.* La causal deja la temporada 2021 sin
climatología (958 de las 4241 teselas de entrenamiento), y con C = 0 la red
tendría que dibujar sola, que es la degeneración que se quiere evitar.
- Para las fechas de entrenamiento se usa una climatología sin la temporada
  propia: cada temporada recibe la media de las otras dos de entrenamiento.
  Se guarda en una carpeta nueva, `clim_v2`, sin tocar `clim_v1`.
- En validación y test, la climatología es la misma que en la combinación
  (2021-2023). Control: idéntica bit a bit a `clim_v1`.
- Limitación declarada: en entrenamiento la climatología es de dos
  temporadas, y en validación y test, de tres.

*Entrenamiento.*
- Mismas entradas que la red con climatología (28 canales), sin apagado
  aleatorio de la climatología.
- Misma pérdida, excluyendo los píxeles sin climatología.
- Mismos hiperparámetros: 50 épocas, semillas 7, 42 y 123.
- La mejor época se elige con la validación de 2024.

*Evaluación.*
- Mismas métricas, píxeles y teselas que el resto de modelos, con la mejor
  época y con la última.
- Se guardan w y Δ de cada tesela, para comprobar que no se quedan en los
  límites.
- Criterio 5: superar a la combinación en más de 0,0125 de R² de media y con
  cada una de las tres semillas, comparando cada semilla con la combinación
  de la misma semilla.
- En 2025 es descriptivo; la evaluación del criterio es la de 2026.

*Revisión.* Hernán Díaz revisa el código antes de los entrenamientos.
Cualquier cambio que salga de la revisión se declara aquí antes de entrenar.

**8.14. Implementación de la red de dos cabezas (antes de entrenar).** Detalles
fijados al programarla, con su comprobación en Vast.ai (10-11-2026):

- *Nivel por época.* En el test, la mejor época de la red usa el nivel de la
  mejor época de la red B de la misma semilla, y la última usa el de la
  última. Es lo mismo que hace la combinación en cada lectura.
- *Validación.* La pérdida de validación, que elige la mejor época, también
  excluye los píxeles sin climatología (el 0,3 % de los píxeles válidos de
  2024).
- *Arquitectura.* Codificador y cuello ASPP de ResUNet++ sin cambios. Como la
  red solo da w y Δ por tesela, no tiene decodificador. Cada cabeza es una
  capa oculta seguida de una salida, y el dropout del modelo (0,077) se
  aplica en esas capas ocultas. Los límites se imponen de forma suave, con
  una tangente hiperbólica. Tiene 21.051.826 parámetros.
- *Nivel observado.* Se calcula con los negativos de la HS observada a 0, que
  es como entra la nieve en la pérdida. Corrige `data/patch_clim_v2.py` antes
  de su primer uso.
- *Comprobaciones antes de entrenar.* Todas superadas:
  - `clim_v2`: las 685 teselas de validación y test son idénticas a
    `clim_v1`, ninguna fecha usa su propia temporada y ninguna tesela de
    entrenamiento queda sin climatología;
  - con la tabla de niveles se reproduce exactamente la combinación
    (diferencia 0);
  - sin entrenar, la red da la combinación en las 220 teselas de test, con
    diferencia ≤ 1,4·10⁻⁶ m, y w = 1 y Δ = 0 en todas, para las tres
    semillas;
  - ningún píxel sin climatología entra en la pérdida;
  - la pérdida de validación al arrancar es 0,1933, que es la referencia de
    la curva de entrenamiento;
  - un entrenamiento de prueba de 1 época (semilla 7) recorre todo el
    circuito. Sus resultados se descartan y no se usan para ninguna decisión.
- *Código:*
  - `models/resunetpp_dos_cabezas.py`, `training/dos_cabezas.py`;
  - `scripts/dos_cabezas_niveles.py`, `scripts/generate_dos_cabezas_configs.py`,
    `scripts/dos_cabezas_control_inicio.py`;
  - cambios en `main.py`, `data/dataset.py` y `models/unet.py`, que no afectan
    a los demás modelos.

**8.15. Revisión de Hernán Díaz (correo del 11-11-2026), antes de entrenar.**
Revisó el código y el diseño sin encontrar errores, y pidió cuatro cosas:

1. *Cómo contarlo.* Con un w y un Δ por tesela, dentro de cada tesela el
   dibujo es exactamente el de la climatología. La correlación por tesela de
   la red es, por tanto, siempre la de la climatología (0,656 en 2025). La
   red solo corrige el nivel de cada tesela (Δ) y lo marcado del patrón (w).
   Así se describirá en el artículo: la red no mejora el dibujo, ajusta el
   nivel y el contraste de cada zona.
2. *Techo, antes de gastar GPU.* En 2025, con w y Δ ideales por tesela
   (mínimos cuadrados dentro de los límites y nivel observado de la fecha),
   el R² es 0,733, frente a 0,470 de la combinación con ese mismo nivel:
   **+0,26** de margen como máximo (`scripts/dos_cabezas_techo.py`,
   `analysis/dos_cabezas_techo_2025.json`).
   - Δ solo aporta +0,16 y w solo +0,09.
   - Se usa el nivel sobre todos los píxeles volados, la definición de 8.13.
     Con el nivel calculado en los píxeles con nieve, la combinación da
     0,463.
   - En los valores ideales, un 21–23 % de las teselas tiene w en un límite
     y un 15–16 % tiene Δ en un límite. Los límites no se cambian: decidirlo
     mirando 2025 sería ajustar con datos de test.
   - Es un techo optimista, porque usa la nieve observada de cada tesela, y
     en el test el nivel es el de B.
   - Como el margen es mucho mayor que el umbral de duda que fijó Hernán
     (unas 0,03), se entrena.
3. *Las cabezas reciben L(d) y C̄(d).* El contraste entre zonas depende de
   cuánta nieve hay, así que los dos valores de la fecha se añaden al vector
   que entra en las cabezas. La última capa sigue empezando en cero, y la red
   arranca en la combinación.
4. *Época 0.* El arranque se evalúa en validación y se guarda como mejor
   época antes de entrenar (`training.save_initial`). Una época solo lo
   sustituye si mejora esa pérdida. Si ninguna la mejora, el modelo de la
   "mejor época" es la combinación. Esta opción solo se activa en esta red.

Antes de entrenar se repiten las comprobaciones de 8.14 con el código
modificado.

**8.16. Resultado de dc1 y variante dc2 (12-11-2026, registrado antes de
entrenar dc2).**

*Resultado de dc1 (8.13–8.15) en 2025:*
- Mejor época: R² medio 0,429, frente a 0,400 de la combinación (+0,028;
  3/3 semillas). Cumple el criterio 5, pero el resultado es frágil.
- Las mejores épocas son la 1, la 1 y la 3. En la última, el R² cae a 0,133,
  frente a 0,346 de la combinación.
- La pérdida de entrenamiento baja de 0,19 a 0,10, mientras la de validación
  no baja de 0,187.
- Diagnóstico: con 21 M de parámetros, el DEM identifica el lugar y L/C̄ la
  fecha, de modo que la red memoriza el residuo de cada tesela.

*Variante dc2:* mismo diseño que dc1 (8.13–8.15), con dos cambios:
1. el codificador y el ASPP son los de la red B de la misma semilla (mejor
   época), solo ven los 26 canales de B y quedan congelados; solo se entrenan
   las dos cabezas (unos 130 000 parámetros);
2. las cabezas no reciben L(d) ni C̄(d). Los dos valores se siguen usando en
   la fórmula.

Se mantienen los datos, la pérdida, los hiperparámetros, las 50 épocas, las
semillas, `save_initial` y la elección de época por validación. El arranque
sigue siendo exactamente la combinación. Configs:
`python scripts/generate_dos_cabezas_configs.py --variante dc2`; resultados en
`results/dos_cabezas_v2`.

*Reglas:*
- dc2 se define después de ver 2025, así que su resultado en 2025 es
  descriptivo. No se probarán más variantes.
- Cuál de las dos (dc1 o dc2) se evalúa en 2026 se decide por la pérdida de
  validación 2024: media de las 3 semillas en su mejor época. No se decide
  por 2025.
- El criterio 5 no cambia, y 2026 decide.

Antes de entrenar se repiten las comprobaciones de 8.14 (pruebas del modelo y
control de arranque) con dc2.

**8.17. Resultado de dc2 y red seleccionada para 2026 (12-11-2026).**

- *dc2 en 2025 (descriptivo), R² en la mejor época, dc2 / combinación por
  semilla 7, 42, 123:* 0,442/0,416, 0,407/0,388, 0,421/0,397. Media 0,423
  frente a 0,400 (+0,023; 3/3 semillas). Cumple el criterio 5 en 2025.
- *Última época:* 0,308/0,347, 0,225/0,360, 0,196/0,333. Media 0,243 frente
  a 0,346.
- *SPAEF en la mejor época:* menor que el de la combinación en las 3
  semillas (media 0,399 frente a 0,409).
- *Curvas:* mejores épocas 14, 1 y 1. La pérdida de entrenamiento solo baja
  de 0,15 a 0,137: ya no memoriza, pero la validación oscila (0,184–0,206)
  sin mejorar con las épocas.
- *Selección para 2026 (regla de 8.16):* mejor pérdida de validación 2024,
  media de las 3 semillas. dc1: 0,1890 (0,1915, 0,1882, 0,1872). dc2:
  0,1860 (0,1844, 0,1887, 0,1848). **Se evalúa dc2 en 2026**, con los pesos
  de su mejor época por semilla (`results/dos_cabezas_v2/weights`, copia en
  D:/P5_dos_cabezas_v2).
- *Limitación:* dc2 cambia dos cosas a la vez (codificador congelado y
  cabezas sin L/C̄) y sus efectos no se separaron. No se prueban más
  variantes.

Fuentes: `results/dos_cabezas_v2/*/*_metrics.json`, `*_history.json`,
`results/dos_cabezas/*/*_history.json` y
`analysis/clim_v1_hibrido_regen2024.json` (bloque B_paso1).

**8.18. Regla de causalidad temporal y reentrenamiento de dc2 con clim_v1
(23-11-2026, antes de entrenar y antes de abrir 2026).**

- *Regla.* Ningún dato de entrenamiento, validación o test usa información de
  fechas posteriores. Para una fecha de la temporada t, la climatología o
  cualquier canal derivado de otros vuelos solo usa temporadas anteriores a t.
- *Motivo.* La clim_v2 (8.13) daba a las fechas de entrenamiento una
  climatología con otras temporadas de entrenamiento, también posteriores (por
  ejemplo, 2021 con 2022 y 2023). No afecta a la validación de 2024 ni al test
  de 2025, que son idénticos en las dos versiones, pero no es causal.
- *Cambio.* dc2 se reentrena con la clim_v1 en entrenamiento. Todo lo demás se
  mantiene como en 8.16: codificador de B congelado, cabezas sin L(d) ni C̄(d),
  hiperparámetros, 50 épocas, semillas 7, 42 y 123, `save_initial` y elección
  de época por validación. Los niveles L(d) y C̄(d) se recalculan con la
  clim_v1.
  La versión reentrenada se llama dc3 (configs con `--variante dc3`,
  resultados en `results/dos_cabezas_v3`).
- *Consecuencia.* Las fechas de 2021 no tienen climatología y quedan fuera de
  la pérdida: la red entrena con menos fechas.
- *Red para 2026.* La versión causal sustituye a dc2 como red para 2026, sea
  cual sea su resultado. Se decide ahora, antes de ver nada. dc1 y dc2 quedan
  como registro.
- *Antes de entrenar* se repiten las comprobaciones de 8.14.

### Registro — 11-12-2026: regla de combinación según el nivel (regla E)

Registrado el 11-12-2026, antes de abrir 2026. Comentado con Hernán por correo
el 7-12-2026.

**8.19. Regla E como modelo adicional.** Se añade a la tabla del apartado 4 un
modelo más, la **combinación con regla E**:

HS = máx(0, L + w · (C − C̄)), con w = mín(1, L / C̄)

- C: climatología clim_v1 (media de los vuelos de 2021–2023), la misma que usa
  la combinación.
- L: media de la predicción de la red B en los píxeles volados de cada fecha;
  el mismo nivel que usa la combinación, con las 3 semillas.
- C̄: media de C en esos mismos píxeles.

Multiplica cuando la fecha tiene menos nieve que la climatología y suma cuando
tiene más. No tiene parámetros que ajustar. Se calcula igual que en
`scripts/exploratorio_regla_e_2025.py`.

*Origen.* Pruebas exploratorias 2 a 4 de `analysis/exploratorio_climatologia.md`:
mejora a la combinación en 2022–2023 con el nivel real (0,484 → 0,548), en
2024 con el nivel de B (0,425 → 0,465) y en 2025 con el nivel de B, solo
descriptivo (0,400 → 0,441).

*Métricas.* Las del apartado 5, sin cambios.

*Criterio 6 (nuevo).* La combinación con regla E supera a la combinación tal
cual, con el mismo criterio que el 1: diferencia de medias de R² mayor que
0,0125 **y** mejora en las 3 semillas. Los criterios 1 a 5 no cambian.

### Registro — 13-12-2026: exposición a resultados de 2026 de otro trabajo

**8.20. Exposición a resultados de 2026 de otro trabajo.** El 13-12-2026 recibí
el borrador del artículo de transferencia Davos–Izas (H. Díaz, correo del
13-12-2026), que usa la temporada 2025-26 de Izas como test. Al leerlo he visto,
de ese test:

- la correlación media por tesela de una ResUNet++ con los mismos 26 canales,
  entrenada en Izas (0.819) y transferida desde Davos (0.570), y la de un RF (0.744);
- el rango por fecha del área volada (1.44–6.47 km²), de la HS media (0.53–2.52 m)
  y de la fracción con nieve (59–100 %) de los 8 vuelos de 2026;
- el mapa observado y las predicciones del 12-03-2026 (Fig. 6 del borrador).

No he abierto los mapas de 2026: sus MD5 siguen siendo los de la sección 9.
Ningún modelo, regla ni criterio de este protocolo se ha cambiado después de esta
lectura. Todos se fijaron antes; el último, la regla E (8.19), el 11-12-2026.
Las métricas de ese borrador (correlación por tesela, nivel multiplicativo)
no son las de este protocolo, y no se usan para decidir nada aquí.

*Nota añadida el 27-12-2026.* Las enmiendas 4 (22-12-2026) y 5 (23-12-2026) son
posteriores a esta lectura. Añaden dos referencias descriptivas (un RF, con los
hiperparámetros de ese borrador, y el mejor canal) y una métrica de diagnóstico,
sin criterio asociado. No cambian ningún modelo, regla ni criterio de los
apartados 4 a 6, que siguen siendo los fijados antes del 13-12-2026.

### Enmienda 4 — 22-12-2026 (antes de abrir los datos de 2026)

Motivo: decisiones de redacción de la sección 4 del artículo (22-12-2026).
No cambia ningún modelo, dato ni criterio ya fijado: añade dos referencias y
una métrica descriptivas, y deja constancia de que la red de dos cabezas no se
evalúa.

**8.21. Referencias descriptivas: Random Forest y mejor canal.** Se añaden a
la tabla del apartado 4, sin criterio asociado, con el mismo diseño que el
artículo de transferencia Davos–Izas para que los dos trabajos se puedan
comparar.

- *Random Forest (RF).* Entradas: los mismos 26 canales que la red B.
  Entrenamiento con las teselas de entrenamiento (temporadas 2021–2023),
  con 150 píxeles válidos al azar por tesela (semilla 42). Hiperparámetros,
  los de la Tabla 4 del borrador Davos–Izas (13-12-2026): 300 árboles,
  profundidad máxima 15, log2 de las variables en cada división y una
  muestra mínima por hoja. Lo entrenamos nosotros con nuestro código, una
  sola vez y antes de abrir 2026, y se evalúa con las mismas métricas,
  píxeles y teselas que el resto de modelos.
- *Mejor canal.* Para cada uno de los 26 canales de B se calcula la
  correlación de Pearson con la HS en los píxeles con nieve de entrenamiento
  (2021–2023). Se elige el de mayor valor absoluto, con su signo. La elección
  se hace solo con datos de entrenamiento y queda fijada antes de abrir 2026.
  Como un canal no está en metros, solo se informa la correlación de patrón
  por tesela (8.1.1); no se calculan para él R², SPAEF, RMSE, MAE ni la
  descomposición de 8.22.
- En 2025 los dos son descriptivos, igual que en 2026.

**8.22. Descomposición del error por fecha (Murphy, 1988).** Métrica
descriptiva para todos los modelos del apartado 4, de 8.19 y el RF, con la
mejor época y con la última, tal cual, en 2025 y en 2026. Usa los mismos
píxeles que el R² (con nieve, HS > 0,01 m, y dato válido).

Para cada fecha d, con n_d píxeles, observación o y predicción p:

- b_d = media(p) − media(o), el error de nivel de la fecha;
- σ_d y σ̂_d, desviaciones típicas poblacionales de o y de p en la fecha;
- r_d, correlación de Pearson entre o y p en la fecha.

El error cuadrático de cada fecha se descompone sin resto:

    SSE_d = n_d · [ b_d² + (σ̂_d − r_d·σ_d)² + (1 − r_d²)·σ_d² ]

Sumando sobre las fechas:

- Nivel: N = Σ n_d · b_d²
- Amplitud: A = Σ n_d · (σ̂_d − r_d·σ_d)²
- Patrón: P = Σ n_d · (1 − r_d²)·σ_d²

y, con SST la suma de cuadrados de o respecto a su media global (la misma que
usa el R² acumulado del código de evaluación):

    R² = 1 − (N + A + P) / SST

Se informan N/SST, A/SST y P/SST. Por construcción, el patrón solo mide el
dibujo dentro de cada fecha, y el nivel, cuánta nieve hay en cada fecha.

*Control:* 1 − (N + A + P)/SST reproduce el R² de la tabla de cada modelo con
una diferencia menor que 10⁻⁶. Si no, se corrige el cálculo antes de informar.

**8.23. Red de dos cabezas.** dc3 (8.18) no se entrena antes de abrir 2026.
Según el apartado 4, no se evalúa en este test y el criterio 5 no se informa.
dc1 y dc2 quedan como registro; sus resultados de 2025 (8.16 y 8.17) y el
techo de 8.15 son descriptivos y pueden citarse como tales.

### Enmienda 5 — 23-12-2026 (antes de abrir los datos de 2026)

Motivo: el criterio de elección del mejor canal de 8.21 no usa la misma
métrica con la que se informa. No cambia ningún modelo, dato ni criterio de
los apartados 4 a 6.

**8.24. Elección del mejor canal por tesela.** Sustituye a la elección de
8.21; el resto de 8.21 no cambia.

- *Qué pasó.* Se aplicó el criterio de 8.21 (Pearson con todos los píxeles
  con nieve de entrenamiento juntos; `scripts/mejor_canal.py`, 23-12-2026).
  Eligió `pers_nieve_15d` (r = +0,392), casi empatado con `TPI_1m`
  (r = −0,375). Se vio también su lectura en 2025: correlación por tesela
  media 0,215, mediana 0,190, definida solo en 67 de 220 teselas, porque el
  canal es casi constante dentro de cada tesela.
- *Por qué se cambia.* Con todos los píxeles juntos, la correlación mezcla
  las diferencias entre fechas (cuánta nieve hay) con el reparto dentro de
  cada tesela, que es lo que mide la correlación de patrón por tesela (8.1.1)
  con la que se informa el canal. El criterio se alinea con esa métrica y con
  el artículo Davos–Izas, que compara con la correlación por tesela. El cambio
  se decide por esa incoherencia, no por el valor de 2025; 2025 es el test de
  desarrollo.
- *Nuevo criterio.* En cada tesela de entrenamiento (2021–2023) con al menos
  10 píxeles con nieve se calcula el Pearson entre cada canal y la HS en esos
  píxeles. Si el canal es constante en la tesela, su correlación cuenta como 0
  (no explica nada del reparto). Se elige el canal con mayor valor absoluto
  de la media sobre esas teselas, con su signo.
- *Lectura.* En 2025 y en 2026, la correlación de patrón por tesela (8.1.1)
  del canal elegido: media y mediana en las teselas donde está definida, el
  número de esas teselas, y la media con las teselas de canal constante a 0.
- *Registro.* `analysis/mejor_canal.json` guarda las dos elecciones (la de
  8.21 y la de 8.24) y la lectura de 2025 de las dos.

### Registro — 27-12-2026: combinación con el nivel del RF (descriptivo)

**8.25. Combinación con el nivel del RF.** Para responder a por qué el nivel de
la combinación se toma de la red base aunque el RF de 8.21 tenga más R² en 2025,
se calculan en el test de 2025 la combinación y la combinación con regla E con el
nivel del RF en lugar del de la red base (`scripts/combinacion_nivel_rf_2025.py`,
`analysis/combinacion_nivel_rf_2025.json`; controles superados). Resultado
(tal cual): combinación 0.327 y regla E 0.365 de R², frente a 0.400 y 0.441 con
la red base (media de 3 semillas); el patrón no cambia (0.474 de la SST) y casi
toda la diferencia es de nivel (0.063 → 0.133 de la SST en la combinación).
Es descriptivo: no tiene criterio, no cambia ningún modelo ni criterio, y en
2026 se calcula solo como lectura del mismo tipo.

### Enmienda 6 — 28-12-2026 (antes de abrir los datos de 2026)

Motivo: al revisar el borrador (28-12-2026) se decidió completar el análisis
en cuatro aspectos: la superficie evaluada, la separación entre la fuente del
nivel y la regla de combinación, la amplitud del patrón y la dependencia de cada
resultado de un solo vuelo. Se hicieron solo con datos de desarrollo (2020-21 a
2024-25). Son descriptivos: no tienen criterio, no cambian ningún modelo, dato
ni criterio de los apartados 4 a 6, y en 2026 se calculan solo como lecturas
del mismo tipo, con el código y los valores congelados que se indican.

**8.26. Auditoría de máscaras.** `scripts/auditoria_mascaras_2025.py`,
`analysis/auditoria_mascaras_2025.json` y `.csv` (controles superados). Por
vuelo: superficie válida del mapa, de la reinterpolación al MDE y de las
teselas, superficie excluida y su motivo, superficie con histórico y con nieve,
y medias de HS en el mapa y en las teselas. En el test de 2025 se evalúa el 88 %
de la superficie válida de los mapas; el resto se pierde sobre todo por teselas
con más del 10 % sin MDE y por bordes que no completan una tesela. Más del 99 %
de los píxeles evaluados tiene histórico. La media de la plantilla en la huella
de cada vuelo (M) va de 0,709 a 0,955 m, frente a 0,706 m en el dominio con
histórico; la combinación toma M y el nivel en la misma huella, por lo que su
patrón no depende del dominio y su nivel sí. La inferencia en un dominio fijo
completo no se hace y queda como limitación. *En 2026:* la misma auditoría,
como parte de la evaluación.

**8.27. Matriz fuente del nivel × transformación.**
`scripts/matriz_nivel_transformacion_2025.py`,
`analysis/matriz_nivel_transformacion_2025.json` (controles superados).
Fuentes del nivel B: media histórica (B = M), ridge, ridge solo con el
calendario, RF de 8.21, red base, red con climatología encendida y apagada (3
semillas) y nivel observado (solo diagnóstico). Transformaciones: fija
max(0, C + B − M), proporcional max(0, (B/M)·C), adaptativa (proporcional si
B < M, fija en otro caso; idéntica a la regla E de 8.19) y fija compensada
(max(0, C + a), con a tal que la media sea B). El ridge se ajusta con los 15
vuelos de entrenamiento (2021-2023): un registro por vuelo, etiqueta la HS media
rectificada en las teselas válidas, predictores agregados en la huella
(fracción de nieve entre observados, fracción observada, persistencia media a
30 días, seno y coseno del día del año), estandarizados con entrenamiento,
intercepto y penalización 1; los coeficientes quedan en el JSON y no se
reajustan. *En 2026:* la misma matriz, con esos coeficientes del ridge.

**8.28. Control tipo Crumley y curva de amplitud.**
`scripts/control_crumley_amplitud_2025.py`,
`analysis/control_crumley_amplitud_2025.json`, figura
`analysis/amplitud_vs_BM_2025.png` (controles superados). Control:
max(0, B + B·k·Z), con Z la plantilla estandarizada de los 15 vuelos de
entrenamiento y k = 1,104 (media de σ/μ de esos vuelos), los dos fijos. Curva:
por vuelo y regla, cociente entre la desviación típica predicha y la observada,
RMSE y R² del vuelo frente a B/M. *En 2026:* el mismo control con la misma Z y
el mismo k, y la misma curva.

**8.29. Métricas por vuelo, de extensión y dejando un vuelo fuera.**
`scripts/metricas_por_vuelo_2025.py`, `analysis/metricas_por_vuelo_2025.json` y
`.csv` (controles superados). Por vuelo: R², RMSE, sesgo de la media y cociente
de amplitud; extensión de nieve con umbrales de 0,01, 0,05, 0,10 y 0,20 m (IoU,
tasas de falsos positivos y negativos, fracción nevada predicha y observada);
R² acumulado y comparaciones del apartado 6 sin cada uno de los vuelos. *En
2026:* las mismas métricas. Los criterios del apartado 6 se aplican, como
estaba fijado, con todos los vuelos; la lectura sin cada vuelo solo informa de
su estabilidad.

**8.30. Pruebas unitarias.** `scripts/pruebas_reglas.py` (21 pruebas con mapas
artificiales: casos del plan de la revisión, cocientes no definidos, datos
ausentes, fija compensada e identidad entre implementaciones). Se ejecuta y
debe superarse antes de evaluar 2026.

### Registro — 30-12-2026: alcance en 2026 de lo registrado tras la exposición y análisis de cierre (antes de abrir los datos de 2026)

**8.31. Lecturas de 2026 registradas después de la exposición.** La exposición
a resultados de 2026 de otro trabajo consta en 8.20 (13-12-2026). Todo lo
registrado después de esa fecha (Enmiendas 4, 5 y 6 y registro 8.25) se
calculará en 2026 solo como lectura exploratoria y se presentará así. Las
comparaciones preespecificadas del test siguen siendo las de los apartados 4 a
6 con las Enmiendas 1 a 3, fijadas antes de la exposición. Esta entrada no
cambia ningún modelo, dato ni criterio.

**8.32. Análisis descriptivos de cierre en desarrollo.** Se fijan antes de
calcularlos. No tienen criterio y no cambian ningún modelo, dato ni criterio.

- *Error del nivel.* Para cada vuelo, error absoluto de la estimación del nivel
  B frente a la media observada L (HS rectificada, con ceros, en los píxeles
  válidos), con el mismo peso por vuelo; y media sobre los píxeles con nieve
  (HS observada > 0,01 m) de la diferencia entre el mapa combinado y la HS
  observada. En 2024-25, para la red base (3 semillas), el RF, el ridge, la
  media histórica y el nivel observado. En 2023-24, como lectura exploratoria,
  con los niveles de la red ya guardados en
  `analysis/exploratorio_regla_e_2024.json` y el ridge de 8.27 sin reajustar.
- *Control tipo Crumley con la mediana.* Sensibilidad con k igual a la mediana
  de los 15 coeficientes σ/μ de 8.28, en lugar de su media. No sustituye a
  k = 1,104 y no se elige entre las dos por su R².
- *Bootstrap pareado.* Intervalos al 95 % (percentiles; 1000 réplicas; semilla
  0) de las diferencias de R² acumulado de las comparaciones de 8.29,
  remuestreando teselas con reposición dentro de cada fecha y aplicando las
  mismas teselas a los dos modelos de cada par y a las tres semillas.
- *Cobertura de la climatología.* Número de vuelos de entrenamiento con dato en
  cada píxel de la plantilla.

## 9. Huellas MD5 de los mapas recibidos

```
8963d8affbc13994793267392c683efc  SD_20251209.tif
f435db60c7cd696880a52efeca615442  SD_20260223.tif
96dd53eae1b0da031c249591ec8730cf  SD_20260304.tif
f6519b3a2dd63ca253995c55ac6259c3  SD_20260312.tif
72a766228b9742e171aa289cd002e73b  SD_20260324.tif
8da9287b83761c503631573d4dbbf0cc  SD_20260409.tif
3a6025284ab89a50c2da6e9997296425  SD_20260507.tif
2b27f78f066c855d8503e8e68391da18  SD_20260513.tif
```

## 10. Pendiente de confirmar con Jesús (no cambia el protocolo)

- Con qué dron se volaron los vuelos de 2025-26.
- Si la referencia sin nieve sigue siendo la del 26-06-2021 y el procesado es
  el mismo que en 2021-2025.
- Por qué el 13-05-2026 usa -9998 como valor sin dato.

**Respuesta de Jesús Revuelto (correo del 16-11-2026).** El valor −9998 del
13-05-2026 es un error de exportación; debería ser −9999, como en el resto de
fechas. No se pide un fichero corregido, para que la huella MD5 registrada en
el apartado 9 siga siendo válida. Al leer el mapa del 13-05-2026, el −9998 se
trata como "sin dato", igual que el −9999. Quedan pendientes la referencia sin
nieve, el procesado y el dron (pregunta reformulada el 16-11-2026).
