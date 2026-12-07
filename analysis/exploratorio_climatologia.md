# Pruebas exploratorias de climatología (fuera del protocolo de 2026)

Registrado el 25-11-2026, **antes de calcular nada**. Estas pruebas no cambian
ningún resultado del artículo ni lo registrado en `analysis/protocolo_test_2026.md`
para 2026.

## Pregunta

¿Mejora la combinación si cambiamos cómo se resume la climatología?

## Reglas

- Solo se mide en la **validación de 2024**. Nunca en 2025 ni en 2026.
- Hacia adelante: la climatología de 2024 sale solo de los vuelos de 2021–2023,
  como la clim_v1 (`data/patch_clim_channels.py`).
- Se usa el **nivel observado** de cada fecha, L(d), no el de la red B, para medir
  solo la calidad del dibujo.

## Variantes

Las cuatro se calculan con los 15 vuelos de 2021–2023, sobre la rejilla del DEM,
fecha a fecha (cada vuelo pesa lo mismo), con los mismos píxeles válidos que la
clim_v1 (finitos y > −100).

| Nombre | Climatología | Combinación |
|---|---|---|
| A. Referencia | media de los vuelos (la clim_v1 actual) | sumando: max(0, C − C̄(d) + L(d)) |
| B. Mediana | mediana de los vuelos en cada píxel | sumando |
| C. Control | media de los vuelos | multiplicando: max(0, C · L(d) / C̄(d)) |
| D. Dibujo | media de los vuelos, cada uno dividido antes por su nieve media | multiplicando |

- C̄(d) es la media de la climatología sobre los píxeles volados de la fecha d, y
  L(d) la media de la nieve observada sobre esos mismos píxeles, como en el
  apartado 8.13 del protocolo.
- C sirve para separar efectos: si D mejora a A, C dice si el mérito es del
  dibujo (D frente a C) o de combinar multiplicando (C frente a A).

## Control previo

La variante A tiene que reproducir el C̄(d) de
`analysis/niveles_por_fecha_clim_v2.csv` en las 7 fechas de 2024 (tolerancia
1e-4 m). Si no coincide, se para sin escribir resultados.

## Medidas (en 2024)

- R² y RMSE en los píxeles con nieve (HS > 0,01 m), y sesgo.
- Correlación media por tesela.
- R² por fecha, para ver si una mejora es general o de una sola fecha.

## Qué cuenta como mejora

Se compara B frente a A, y D frente a C. Cuenta como mejora si se cumplen las tres:

- R² al menos **+0,01** mejor;
- correlación por tesela no peor;
- mejor en **al menos 5 de las 7 fechas** de 2024.

## Pendiente para otra tanda

- **Climatología por épocas:** aparcada. La fecha de corte, mirada con la nieve
  media de cada vuelo de 2021–2024 (`analysis/niveles_por_fecha_clim_v2.csv`), es
  poco fiable con tan pocos vuelos, y 2024 tuvo el pico tarde.
- **Ponderar los vuelos por nivel de nieve parecido al del día:** sin fechas de
  corte y sin mirar al futuro (el nivel del día lo daría la red B).

## Resultados

### Resultados (25-11-2026)

Ficheros: `analysis/exploratorio_climatologia.json` (cifras) y
`analysis/exploratorio_climatologia.log` (salida del script). Ejecutado en una
instancia Vast.ai (RTX 5070 Ti, sin usar la GPU) con las máscaras del pendrive,
que ya tienen corregido marzo de 2024; se excluyeron las de 2025.

**Control previo superado:** la variante A reproduce C̄(d) y L(d) de
`analysis/niveles_por_fecha_clim_v2.csv` en las 7 fechas de 2024.

| | Climatología | Combinación | R² | RMSE (m) | Sesgo (m) | Correlación por tesela |
|---|---|---|---|---|---|---|
| A | media | sumando | 0,679 | 0,460 | +0,020 | 0,663 |
| B | mediana | sumando | 0,637 | 0,489 | +0,032 | 0,651 |
| C | media | multiplicando | 0,561 | 0,538 | −0,021 | 0,663 |
| D | dibujo | multiplicando | 0,425 | 0,616 | −0,019 | 0,677 |

La correlación por tesela se calculó en las 465 teselas de validación.

**Según el criterio registrado, ninguna variante mejora:**

- B frente a A: R² −0,042, correlación −0,011, mejor en 2 de 7 fechas.
- D frente a C: R² −0,136, correlación +0,014, mejor en 3 de 7 fechas.
- Informativo, C frente a A (multiplicar frente a sumar): R² −0,118.

**Conclusión.** La climatología actual (media de los vuelos, combinación
sumando) es la mejor de las cuatro en 2024. La mediana es peor en casi todas
las fechas. La del dibujo tiene la correlación más alta (el dibujo en "veces"
se parece algo más al real), pero pierde al aplicarse multiplicando.

### Observación posterior: sumar o multiplicar según la nieve del día

Vista **al mirar los resultados**; no es una prueba registrada.

R² por fecha de 2024, con la climatología media (A sumando, C multiplicando):

| Fecha | Nieve media L(d) | A (sumando) | C (multiplicando) | Mejor |
|---|---|---|---|---|
| 25-01-2024 | 0,16 m | −0,760 | +0,446 | multiplicar |
| 13-02-2024 | 0,60 m | −0,276 | +0,015 | multiplicar |
| 07-03-2024 | 1,33 m | +0,712 | +0,228 | sumar |
| 14-03-2024 | 1,55 m | +0,570 | +0,264 | sumar |
| 05-04-2024 | 1,52 m | +0,659 | +0,209 | sumar |
| 08-05-2024 | 0,64 m | +0,425 | +0,433 | igual |
| 05-06-2024 | 0,16 m | +0,073 | +0,172 | multiplicar |

R² por fecha de las cuatro variantes:

| Fecha | A | B | C | D |
|---|---|---|---|---|
| 25-01-2024 | −0,760 | −1,335 | +0,446 | +0,518 |
| 13-02-2024 | −0,276 | −0,745 | +0,015 | −0,237 |
| 07-03-2024 | +0,712 | +0,675 | +0,228 | −0,152 |
| 14-03-2024 | +0,570 | +0,590 | +0,264 | +0,056 |
| 05-04-2024 | +0,659 | +0,660 | +0,209 | −0,316 |
| 08-05-2024 | +0,425 | +0,358 | +0,433 | +0,475 |
| 05-06-2024 | +0,073 | −0,207 | +0,172 | +0,232 |

**Qué se ve.** Sumar es claramente mejor en las fechas de mucha nieve (más de
1,3 m de media) y multiplicar en las de poca (0,16 m). Con un nivel intermedio
(0,64 m) dan lo mismo. El R² total favorece a sumar porque las fechas de mucha
nieve tienen más píxeles con nieve y más variación, y pesan más.

**Explicación física probable.**

- Con poca nieve, sumar resta lo mismo en todas partes: la climatología de un
  año medio (unos 0,7 m) baja en bloque hasta 0,16 m y casi todo el mapa queda a
  cero. Solo sobreviven los hoyos, y el dibujo se pierde. Multiplicar lo escala
  (×0,2) y conserva el dibujo.
- Con mucha nieve, multiplicar exagera el contraste (×2): los hoyos se disparan
  y las crestas apenas suben. En la realidad las crestas también ganan algo de
  nieve, y eso se parece más a sumar.

**Por qué no es una prueba.** La idea salió al mirar 2024, que es también donde
se midió, y son solo 7 fechas de un año. Para comprobarla habría que:

1. registrar antes una regla concreta, por ejemplo multiplicar por debajo de un
   nivel y sumar por encima, o una mezcla de las dos que dependa de L(d), con su
   umbral fijado de antemano;
2. elegir el umbral sin usar 2024 (con los años de entrenamiento);
3. medirla en años distintos de 2024 sin repetir el uso del test de 2025, por
   ejemplo con validación cruzada dentro de 2021–2023 o con 2026 si se registra
   antes de abrirlo.

**Por qué interesa.** El paso de la climatología al día ya no sería una suma
fija, sino que dependería de cuánta nieve hay. Encaja con lo que intentaba
aprender la red de dos cabezas con w (el contraste según el nivel), pero con
una regla física sencilla y sin entrenar nada.

## Prueba 2: combinación según el nivel de nieve

Registrado el 26-11-2026, **antes de calcular**. Sale de la observación
posterior de la prueba 1 (sumar con mucha nieve, multiplicar con poca).

**Regla E, sin parámetros.** Sumar y multiplicar son la misma fórmula con un
contraste w distinto: HS = max(0, L(d) + w · (C − C̄(d))), con w = 1 al sumar y
w = L(d)/C̄(d) al multiplicar. La regla E usa

    w = mín(1, L(d) / C̄(d))

es decir, multiplica si hay menos nieve que la media de la climatología y suma
si hay más. No hay ningún umbral que ajustar y no da saltos (en L = C̄ las dos
coinciden). Climatología: media de los vuelos; nivel observado de cada fecha.

**Dónde se mide** (script `scripts/exploratorio_combinacion_nivel.py`, una sola
ejecución):

- **Comprobación (la que cuenta):** temporadas 2022 y 2023, que no se han mirado
  para esta idea, con climatología causal como la clim_v1 (2022 con los vuelos
  de 2021; 2023 con los de 2021–2022). La regla no se entrena, así que usar
  estas fechas es legítimo.
- **Techo (no cuenta):** validación 2024, de donde salió la idea. Solo dice
  cuánto podría dar como máximo.

**Controles:** en 2024, A y C reproducen el R² de la prueba 1; en cada fecha, E
coincide con A si L ≥ C̄ y con C si L < C̄.

**Criterio:** la idea merece seguir si en 2022–2023 E mejora el R² de A en al
menos 2 de cada 3 fechas con L < C̄ y el R² total de 2022–2023 no baja.

**Limitación conocida:** E solo cambia algo en las fechas con menos nieve que
la media, y en 2022–2023 son pocas. El resultado será orientativo; la decisión
sería 2026, registrada antes de abrirlo y hablada con Hernán.

### Resultados de la prueba 2 (calculado el 27-11-2026)

Script `scripts/exploratorio_combinacion_nivel.py`; resultados en
`analysis/exploratorio_combinacion_nivel.json` y `.log`. Los tres controles se
superan (nada posterior al 30-09-2024; en 2024, A y C reproducen la prueba 1;
en cada fecha E coincide con A o con C según toque).

**Comprobación 2022–2023 (la que cuenta)**, píxeles con nieve:

| Regla | R² | RMSE (m) | Sesgo (m) |
|---|---|---|---|
| A, sumar | 0,484 | 0,501 | +0,029 |
| C, multiplicar | −0,152 | 0,748 | +0,009 |
| **E, según el nivel** | **0,548** | **0,468** | **−0,005** |

R² por fecha (L y C̄ en m):

| Fecha | L | C̄ | ¿Poca nieve? | A | C | E |
|---|---|---|---|---|---|---|
| 16-12-2021 | 1,114 | 0,484 | no | +0,252 | −2,207 | +0,252 |
| 12-01-2022 | 0,933 | 0,503 | no | +0,414 | −0,596 | +0,414 |
| 28-01-2022 | 1,024 | 0,592 | no | +0,468 | −0,312 | +0,468 |
| 18-02-2022 | 0,905 | 0,470 | no | +0,432 | −0,664 | +0,432 |
| 17-04-2022 | 0,648 | 0,493 | no | +0,600 | +0,498 | +0,600 |
| 16-05-2022 | 0,246 | 0,697 | sí | +0,416 | +0,529 | +0,529 |
| 01-12-2022 | 0,237 | 0,795 | sí | −2,993 | +0,164 | +0,164 |
| 13-02-2023 | 0,879 | 0,768 | no | +0,525 | +0,388 | +0,525 |
| 16-03-2023 | 0,499 | 0,790 | sí | +0,553 | +0,675 | +0,675 |
| 28-03-2023 | 0,364 | 0,773 | sí | +0,313 | +0,563 | +0,563 |

**Criterio: se cumple.** E mejora a A en las 4 fechas con poca nieve (4/4) y el
R² total sube +0,064. Además, en las 10 fechas la regla acierta: multiplicar
gana cuando L < C̄ y sumar gana (o empata) cuando L ≥ C̄.

**Techo 2024 (no cuenta):** E 0,721 (RMSE 0,429; sesgo −0,024) frente a A 0,679
y C 0,561.

**Cautelas.**
- Se usa el nivel observado de cada fecha; en test el nivel vendrá de la red B,
  con error. Falta ver si la regla aguanta con ese nivel (prueba 3).
- Solo hay 4 fechas con poca nieve en la comprobación; es orientativo.
- Para que cuente en el artículo hay que registrarla en el protocolo antes de
  abrir 2026, y hablarlo antes con Hernán.

## Prueba 3: regla E en 2025 con el nivel de la red B (descriptiva)

Registrado el 29-11-2026, **antes de calcular**. 2025 ya se ha mirado, así que
esta prueba solo describe; no decide nada (lo decisivo será 2026).

**Pregunta.** ¿La regla E sigue mejorando a sumar cuando el nivel L(d) no es el
observado sino el que da la red B (con error)?

**Datos.** Predicciones de B en 2025, semillas 7, 42 y 123
(`results/regen2024/sat_v2/resunetpp_sat2_B_s{semilla}`), y climatología clim_v1
de 2021–2023 (`results/regen2024/clim_v1/climatologia_sola`). Nada de 2026.

**Cálculo por fecha.** L_B(d) = media de max(0, predicción B) en los píxeles
válidos de la fecha; C̄(d) = media de la climatología en esos mismos píxeles. Se
aplican A (sumar) y E (w = mín(1, L_B/C̄)), sin cambiar nada de la regla.

**Qué se mira** (por semilla y en media): R² y RMSE totales en píxeles con
nieve, R² por fecha, y si la elección sumar/multiplicar con L_B coincide con la
que daría el nivel observado.

**Control.** A con L_B debe reproducir el resultado de la combinación que ya
tenemos en 2025; si no, se para y se revisa antes de interpretar nada.

### Resultados de la prueba 3 (calculado el 29-11-2026)

Script `scripts/exploratorio_regla_e_2025.py`; resultados en
`analysis/exploratorio_regla_e_2025.json` y `.log`. **Control superado:** A
reproduce el R² de la combinación ya calculada (0,416 / 0,388 / 0,397).

**Total 2025, píxeles con nieve** (media de las 3 semillas):

| Regla | R² | RMSE (m) | Sesgo (m) |
|---|---|---|---|
| A, sumar | 0,400 | 0,564 | −0,122 |
| **E, según el nivel** | **0,441** | **0,544** | −0,130 |

Por semilla, R² A → E: s7 0,416 → 0,457; s42 0,388 → 0,429; s123 0,397 → 0,437.
E mejora en las tres, siempre en torno a +0,04.

**Por fecha (s7; las otras semillas igual):**

| Fecha | L_B | L observado | C̄ | Regla con L_B | ¿Igual que con L obs.? | A | E |
|---|---|---|---|---|---|---|---|
| 17-03-2025 | 1,103 | 1,260 | 0,766 | suma | sí | +0,402 | +0,402 |
| 27-03-2025 | 1,059 | 1,160 | 0,709 | suma | sí | +0,426 | +0,426 |
| 01-04-2025 | 1,236 | 1,442 | 0,810 | suma | sí | +0,375 | +0,375 |
| 24-04-2025 | 1,001 | 0,989 | 0,778 | suma | sí | +0,381 | +0,381 |
| 21-05-2025 | 0,556 | 0,342 | 0,955 | multiplica | sí | −0,749 | +0,093 |

**Lectura.**
- Con el nivel de la red, la regla elige igual que con el nivel observado en
  las 5 fechas y las 3 semillas.
- Toda la mejora viene de una sola fecha, el 21-05-2025 (poca nieve): R² de
  −0,75 a +0,09 de media. En las otras cuatro E es idéntica a A.
- En esa fecha B sobreestima el nivel (0,56 frente a 0,34), así que E acierta
  el lado pero no arregla el nivel; el R² sigue bajo.
- El sesgo negativo total (−0,12) es de B (subestima los días de mucha nieve)
  y E no lo toca.

**Cautela.** Una sola fecha de poca nieve; 2025 ya se había mirado. Es
coherente con la prueba 2, pero no es una prueba independiente.

## Prueba 4: regla E en validación 2024 con el nivel de la red B

Registrado el 29-11-2026, **antes de calcular**. Es la comprobación que tocaba
hacer en 2024 (las pruebas exploratorias van en validación). Sigue siendo
exploratoria: B eligió su mejor época mirando 2024, así que su nivel en 2024
será algo mejor de lo normal.

**Predicciones de B en 2024.** No estaban guardadas. Se obtienen pasando los
pesos de la mejor época (`results/regen2024/weights/resunetpp_sat2_B_s{7,42,123}.pth`)
por las teselas de validación 2024, con la misma configuración que el
entrenamiento (26 canales, sat_v2, normalización v3). Solo inferencia, en CPU.

**Cálculo.** Igual que la prueba 2 en 2024 (climatología media de los vuelos de
2021–2023, mosaicos por fecha, píxeles con nieve), pero con el nivel
L_B(d) = media de max(0, predicción de B) sobre el mosaico de la fecha, en vez
del nivel observado. Se comparan A (sumar) y E (w = mín(1, L_B/C̄)), sin cambiar
la regla. Por semilla y en media: R², RMSE, sesgo, R² por fecha y si la elección
sumar/multiplicar con L_B coincide con la del nivel observado.

**Controles** (si falla alguno, se para sin interpretar nada):
1. Las entradas y máscaras coinciden en md5 con el manifiesto de regen2024.
2. La pérdida de validación recalculada con las predicciones reproduce
   `best_val_loss` del historial de cada semilla (tolerancia 1e-3).
3. Con el nivel observado, A, C y E reproducen el techo 2024 de la prueba 2
   (0,679 / 0,561 / 0,721).

### Resultados de la prueba 4 (calculado el 29-11-2026)

Scripts `scripts/predicciones_b_val2024.py` (inferencia de B en CPU) y
`scripts/exploratorio_regla_e_2024.py`; resultados en
`analysis/exploratorio_regla_e_2024.json` y los `.log`. Predicciones de B en
2024 en `results/regen2024/sat_v2/resunetpp_sat2_B_s*/..._val2024_predictions.npz`.

**Controles superados.**
1. Las 1395 entradas y máscaras de validación y las 4241 máscaras de 2021–2023
   coinciden en md5 con el manifiesto.
2. La pérdida de validación recalculada reproduce el historial: 0,40832 frente
   a 0,40835 (s7), 0,42372 frente a 0,42378 (s42), 0,40801 frente a 0,40803 (s123).
3. Con el nivel observado sale exactamente el techo de la prueba 2 (0,679 / 0,561 / 0,721).

**Total 2024, píxeles con nieve:**

| Nivel | Regla | R² | RMSE (m) | Sesgo (m) |
|---|---|---|---|---|
| Observado (techo) | A, sumar | 0,679 | 0,460 | +0,020 |
| Observado (techo) | E | 0,721 | 0,429 | −0,024 |
| Red B (media 3 semillas) | A, sumar | 0,425 | 0,616 | −0,169 |
| Red B (media 3 semillas) | **E** | **0,465** | **0,594** | −0,199 |

Por semilla, R² A → E: s7 0,432 → 0,467; s42 0,412 → 0,457; s123 0,431 → 0,471.

**Por fecha** (R² con el nivel de B, media de semillas; L en m):

| Fecha | L obs. | L_B (media) | C̄ | Regla (obs. / B) | A | E |
|---|---|---|---|---|---|---|
| 25-01-2024 | 0,163 | 0,572 | 0,691 | multiplica / multiplica | −3,652 | −2,709 |
| 13-02-2024 | 0,602 | 0,258 | 0,676 | multiplica / multiplica | −0,759 | −0,573 |
| 07-03-2024 | 1,325 | 0,861 | 0,730 | suma / suma | +0,261 | +0,261 |
| 14-03-2024 | 1,553 | 1,015 | 0,742 | suma / suma | +0,167 | +0,167 |
| 05-04-2024 | 1,516 | 1,138 | 0,744 | suma / suma | +0,468 | +0,468 |
| 08-05-2024 | 0,641 | 0,794 | 0,845 | multiplica / multiplica | +0,387 | +0,401 |
| 05-06-2024 | 0,164 | 0,300 | 0,897 | multiplica / multiplica | −0,163 | +0,414 |

**Lectura.**
- Con el nivel de la red, E mejora a sumar en las tres semillas (+0,040 de
  media), lo mismo que en 2025 (+0,041).
- La elección sumar/multiplicar con el nivel de B coincide con la del nivel
  observado en las 7 fechas y las 3 semillas. E mejora o empata en todas.
- El límite es el nivel. B falla mucho en enero y febrero: 0,57 m cuando hay
  0,16 m, y 0,26 m cuando hay 0,60 m. Ahí el R² es negativo con cualquier regla.
  También se queda corta en los días de mucha nieve, de ahí el sesgo de −0,17
  a −0,20 m.
- Distancia al techo: con el nivel observado E da 0,721; con el de B, 0,465.
  Casi todo lo que falta es el nivel, no el patrón.

**Cautelas.** Exploratoria: B eligió su mejor época con 2024, así que su nivel
aquí es, si acaso, algo optimista. Junto con la prueba 2 (2022–2023,
independiente) y la 3 (2025, descriptiva), las tres apuntan en la misma
dirección. La decisión sigue siendo 2026, con la regla registrada antes y
hablada con Hernán.

## Prueba 5: nivel a partir del telenivómetro de la CHE (validación 2024)

Registrado el 30-11-2026, **antes de calcular**. Exploratoria.

**Pregunta.** ¿El telenivómetro da un nivel del día mejor que el de la red B?
¿Cuánto mejora el mapa al usarlo con la regla E?

**Datos.** Espesor medio diario del telenivómetro CHE N002 (columna MEDIA, en
cm; `Articulo 1/Data/izas/LiDAR/Meteo/2026-11-30_jesus`), en cada fecha de
vuelo. Nivel observado L de cada vuelo (media del mosaico), con la misma
definición que en las pruebas 2 y 4. No se lee nada posterior al 30-09-2024.

**Calibración (solo 2021–2023).** Con las 13 fechas de vuelo que tienen dato
de la estación (faltan el 16-03-2023 y el 28-03-2023):
- Principal: recta L = a·S + b, con el resultado limitado a ≥ 0.
- Secundaria: proporcional, L = a·S.

Los coeficientes se fijan con 2021–2023 y no se tocan después.

**Evaluación en 2024 (7 fechas).**
1. Nivel: error medio absoluto y sesgo del nivel de la estación, frente al
   nivel de la red B (media de las 3 semillas, de la prueba 4).
2. Mapa: sumar (A) y regla E con el nivel de la estación; mismas métricas y
   misma climatología que la prueba 4.

**Criterio para seguir por esta vía:** el nivel de la estación tiene menos
error que el de B en 2024 **y** el R² de E con ese nivel supera al de E con el
nivel de B (0,465).

**Controles.** Con el nivel observado se reproduce el techo de 2024
(0,679 / 0,721). Ninguna fecha usada es posterior al 30-09-2024.

### Resultados de la prueba 5 (calculado el 30-11-2026)

Script `scripts/exploratorio_nivel_estacion.py`; resultados en
`analysis/exploratorio_nivel_estacion.json` y `.log`. **Control superado**
(con el nivel observado sale el techo de 2024).

**Calibración (13 fechas de 2021–2023):** recta L = 0,437·S − 0,047;
proporcional L = 0,415·S. Es decir, la nieve media de la zona volada es
algo menos de la mitad de lo que marca la estación.

**Error del nivel en 2024 (7 fechas):**

| Nivel | Error medio absoluto (m) | Sesgo (m) |
|---|---|---|
| Estación, recta (principal) | 0,289 | −0,289 |
| Estación, proporcional | 0,277 | −0,277 |
| Red B (media de semillas) | 0,346 | −0,147 |

**Mapa 2024, píxeles con nieve (R²):**

| Nivel | Sumar (A) | Regla E |
|---|---|---|
| Observado (techo) | 0,679 | 0,721 |
| **Estación, recta** | 0,508 | **0,534** |
| Estación, proporcional | 0,505 | 0,541 |
| Red B (prueba 4) | 0,425 | 0,465 |

**Criterio: se cumple.** El nivel de la estación tiene menos error que el de B
(0,289 frente a 0,346 m) y E con ese nivel da 0,534, frente a 0,465.

**Por fecha** (nivel en m; R² de E):

| Fecha | Estación S | L obs. | L estación | L red B | E estación | E red B |
|---|---|---|---|---|---|---|
| 25-01-2024 | 0,39 | 0,163 | 0,121 | 0,572 | +0,310 | −2,709 |
| 13-02-2024 | 0,84 | 0,602 | 0,319 | 0,258 | −0,208 | −0,573 |
| 07-03-2024 | 2,09 | 1,325 | 0,866 | 0,861 | +0,274 | +0,261 |
| 14-03-2024 | 2,48 | 1,553 | 1,037 | 1,015 | +0,199 | +0,167 |
| 05-04-2024 | 2,42 | 1,516 | 1,011 | 1,138 | +0,322 | +0,468 |
| 08-05-2024 | 1,46 | 0,641 | 0,590 | 0,794 | +0,408 | +0,401 |
| 05-06-2024 | 0,02 | 0,164 | 0,000 | 0,300 | −0,539 | +0,414 |

**Lectura.**
- La estación acierta donde la red falla más: el 25-01-2024 da 0,12 m
  (real 0,16) cuando la red da 0,57; el R² de E pasa de −2,7 a +0,3.
- Pero se queda corta en **todas** las fechas (sesgo = error medio). Con la
  relación de 2021–2023, en 2024 subestima en torno a 0,5 m los días de mucha
  nieve. Es el cambio entre años que ya se veía (ver correo a Jesús sobre el
  sensor).
- Falla cuando la estación ya no tiene nieve: el 05-06-2024 marca 2 cm, el
  nivel sale 0 y la regla E multiplica por cero (R² −0,54). Ahí la red da
  mejor nivel (+0,41).
- Los errores de la estación y de la red son distintos y en parte
  complementarios: la red falla a principio de temporada y la estación al
  final y por defecto. Eso sugiere probar una combinación de los dos niveles
  (posible prueba 6, a registrar antes de calcular).

**Cautelas.** 13 fechas para calibrar y 7 para evaluar. Falta saber por qué
cambia la relación de la estación entre años (pregunta enviada a Jesús).

## Prueba 6: combinar el nivel de la estación y el de la red B

Registrado el 30-11-2026, **antes de calcular**. Exploratoria.

**Pregunta.** La red falla a principio de temporada y la estación se queda
corta y marca cero al final. ¿Juntar los dos niveles mejora a cada uno por
separado?

**Niveles** (sin parámetros nuevos; L_est es el nivel de la estación con la
recta de la prueba 5, calibrada con 2021–2023, y L_B el de la red B de cada
semilla):
- Principal, media: L = (L_est + L_B) / 2.
- Secundaria, reserva: L = L_est, salvo que la estación marque menos de 5 cm;
  entonces L = L_B.

No se calibran pesos: la red B se entrenó con 2021–2023 y allí acierta de más.

**Evaluación.**
- 2024 (7 fechas): igual que las pruebas 4 y 5. **Cautela:** estas dos
  combinaciones se han pensado después de ver cómo fallan los niveles en 2024,
  así que el resultado en 2024 es optimista.
- 2025 (5 fechas), descriptivo, como la prueba 3 (predicciones de B en test y
  climatología clim_v1). Estas fechas no se han usado para diseñar nada. Se lee
  la estación hasta el 30-09-2025; nada de la temporada 2025-26.

Por semilla y en media: error del nivel (MAE, sesgo) y R² con sumar (A) y
regla E, comparados con el nivel de la estación sola y el de la red sola.

**Criterio:** la combinación principal merece seguir si, con la regla E, su R²
supera al de la estación sola y al de la red sola **en 2024 y en 2025**.

**Controles.** En 2024, la estación sola y la red sola reproducen las pruebas
5 y 4; en 2025, la red sola reproduce la prueba 3 (tolerancia 1e-4).

### Resultados de la prueba 6 (calculado el 30-11-2026)

Script `scripts/exploratorio_nivel_combinado.py`; resultados en
`analysis/exploratorio_nivel_combinado.json` y `.log`. **Controles superados**
(estación sola y red sola reproducen las pruebas 5, 4 y 3).

**R² con la regla E** (media de 3 semillas; entre paréntesis, error medio
absoluto del nivel en m):

| Nivel | 2024 (validación) | 2025 (descriptivo) |
|---|---|---|
| Estación sola | 0,534 (0,29) | **−0,145 (0,55)** |
| Red B sola | 0,465 (0,35) | **0,441 (0,15)** |
| Media de los dos (principal) | 0,536 (0,29) | 0,250 (0,31) |
| Estación con reserva | 0,549 (0,29) | −0,097 (0,53) |

**Criterio: no se cumple.** La media supera a las dos por separado en 2024,
pero no en 2025.

**Lectura.**
- En 2025 la estación con la recta de 2021–2023 se hunde: subestima el nivel
  en 0,55 m de media (por ejemplo, el 01-04-2025 da 0,63 m cuando hay 1,44) y
  el R² cae a −0,14. La red B, en cambio, acierta bien el nivel en 2025.
- La causa es la que ya se veía: la relación entre la estación y la media de
  la zona volada cambia de año en año (la estación marca unas 2,3 veces la
  media en 2021–2023, 1,6 en 2024 y 1,2 en 2025). Calibrar con los primeros
  años y aplicar a los siguientes no funciona mientras no se entienda ese
  cambio.
- **Esto rebaja la prueba 5:** su resultado positivo en 2024 no se sostiene en
  2025. Con un solo año de evaluación no basta.
- La regla E no está en cuestión: con cualquier nivel elige bien; el problema
  es el nivel que se le da.

**Qué queda abierto.** Saber por qué cambia la relación de la estación (sensor
movido o recalibrado, cambio del entorno, o variabilidad real de la
distribución de la nieve). Pregunta enviada a Jesús el 30-11-2026. Hasta
entonces, el nivel de la red B es el más fiable de los dos.

## Prueba 7: nivel a partir de sondeos simulados (validación 2024)

Registrado el 7-12-2026, **antes de calcular**. Exploratoria.

**Pregunta.** ¿Cuántos sondeos de campo del mismo día hacen falta para que el
mapa con la regla E se acerque al techo (0,721 con el nivel real)? ¿Mejora
medir también el contraste, como Pflug y Lundquist (2020)?

**Sondeos simulados.** En cada fecha de 2024 se toman N píxeles al azar entre
los píxeles volados del mapa real (N = 5, 10, 25 y 100). Para cada N se repite
el sorteo 100 veces (semilla fija) y se informa la mediana y el rango 10–90 %.

**Dos versiones:**
- a. Solo nivel: L = media de max(0, valor) en los N puntos; mapa con la
  regla E, sin cambiarla.
- b. Nivel y contraste (Pflug): recta por mínimos cuadrados entre el valor de
  los N puntos y la climatología en esos puntos; HS = máx(0, a + b·C).

**Climatología y métricas:** las de las pruebas 4 y 5 (clim_v1 de 2021–2023,
mosaicos por fecha, R² y RMSE en píxeles con nieve). Los píxeles sorteados se
quedan en la evaluación (con 100 puntos, menos del 0,01 % de cada mapa).

**Referencias:** regla E con el nivel de la red B, 0,465; con el nivel real,
0,721.

**Qué se mira:** con cuántos puntos la versión a alcanza R² ≥ 0,70, y si la b
supera a la a con el mismo número de puntos. Descriptiva: no cambia nada del
protocolo.

**Control:** con todos los píxeles volados, la versión a reproduce el techo de
la prueba 2 (0,721).

### Resultados de la prueba 7 (calculado el 7-12-2026)

Script `scripts/exploratorio_sondeos_simulados.py`; resultados en
`analysis/exploratorio_sondeos_simulados.json` y `.log`. **Control superado:**
con todos los píxeles, la versión a da 0,721244 (exacto 0,721245, prueba 2
0,721245).

**R² 2024 en píxeles con nieve** (mediana de 100 sorteos; entre corchetes,
rango 10–90 %; RMSE mediano en m):

| Sondeos por fecha | a. Solo nivel + regla E | b. Recta de Pflug | b mejor que a |
|---|---|---|---|
| 5 | 0,612 [0,456–0,687]; 0,51 m | 0,583 [0,339–0,691]; 0,52 m | 46/100 |
| 10 | 0,655 [0,581–0,697]; 0,48 m | 0,683 [0,584–0,714]; 0,46 m | 72/100 |
| 25 | **0,700** [0,676–0,715]; 0,44 m | 0,728 [0,701–0,740]; 0,42 m | 89/100 |
| 100 | 0,715 [0,704–0,720]; 0,43 m | 0,746 [0,735–0,750]; 0,41 m | 100/100 |
| Todos los píxeles | 0,721 | 0,754 | — |

Referencia: regla E con el nivel de la red B, 0,465.

**Lectura.**
- **Con solo 5 sondeos por fecha el mapa ya mejora mucho al de la red:**
  mediana 0,61 frente a 0,465, aunque con mucha variación según dónde caigan.
- **Con 25 sondeos se alcanza el techo práctico:** la versión a llega a 0,70
  (el umbral registrado), con poca variación (0,68–0,72).
- **Medir el contraste ayuda a partir de 10 puntos:** con 25 la recta de
  Pflug da 0,73 y con todos los píxeles 0,754, por encima del techo de la
  regla E (0,721). Es decir, la regla E acierta el lado (sumar/multiplicar)
  pero no el contraste óptimo; con 5 puntos la recta es inestable y es peor.

**Cautelas.** Sondeos perfectos (sin error de medida ni de posición) y
repartidos al azar por toda la zona volada; en el campo los puntos suelen ir
agrupados por accesibilidad, lo que Pflug y Lundquist (2020) señalan como
peor. Solo 2024 y exploratoria.
