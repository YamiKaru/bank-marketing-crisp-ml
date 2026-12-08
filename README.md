# ¿A quién llamar?

Modelo de Machine Learning desarrollado con la metodología **CRISP-ML(Q)** y publicado como
sitio web, para el proyecto final de **Tecnologías Emergentes I** (Unidad 4: Fundamentos de
Machine Learning).

**Sitio publicado:** <https://yamikaru.github.io/bank-marketing-crisp-ml/>

---

## El problema

Un banco prepara una campaña telefónica para colocar depósitos a plazo, pero no tiene capacidad
para llamar a toda su cartera. La decisión que apoya el modelo es **a qué clientes llamar
primero** con el presupuesto de llamadas disponible.

El modelo ordena la cartera por probabilidad de contratación y traduce esa probabilidad en una
acción concreta: incluir al cliente en la lista de llamadas, dejarlo en reserva, o descartarlo
para que la llamada se destine a otro.

## Resultado

| | |
|---|---|
| Métrica principal | Cobertura de aceptaciones llamando solo al 20 % de la cartera |
| Valor obtenido | **60,78 %** (sobre 6.782 llamadas nunca usadas para entrenar) |
| Criterio de éxito | ≥ 50 % — **se cumple** |
| Comparación | Llamar al azar capturaría el 20 %: el modelo rinde **3,04 veces más** |
| ROC-AUC | 0,7906 |

De cada 100 llamadas de la lista del modelo, unas 36 terminan en contratación, frente a unas 12
llamando al azar.

## Datos

**Bank Marketing**, UCI Machine Learning Repository (id 222).
45.211 llamadas reales de campañas de un banco portugués entre mayo de 2008 y noviembre de 2010.
16 variables de entrada, sin valores faltantes ni filas duplicadas. Licencia CC BY 4.0.

> S. Moro, R. Laureano y P. Cortez (2011). *Using Data Mining for Bank Direct Marketing: An
> Application of the CRISP-DM Methodology.* ESM'2011, pp. 117–121.

Dos decisiones de preparación que conviene destacar:

- **Se excluyó `duration`** (duración de la llamada). Es la variable más predictiva del archivo,
  pero solo se conoce cuando la llamada ya terminó, y la decisión se toma antes de llamar.
  Incluirla habría producido métricas excelentes e inútiles.
- **Se midió la deriva temporal**: la tasa de aceptación pasa del 5,05 % en 2008 al 51,60 % en
  2010. Por eso la partición es aleatoria estratificada y no temporal, y por eso la fase 6 vigila
  precisamente ese cambio.

## Arquitectura

El entrenamiento ocurre en Python, **antes** de publicar. El sitio no tiene servidor: descarga el
modelo exportado y calcula la predicción en el navegador.

```
ml/train.py   →   docs/model.json   →   docs/modelo.js   →   predicción en el navegador
 (Python)          (120 árboles)         (JavaScript)
      │                                        ▲
      └──────────── ml/verify.mjs ─────────────┘
          comprueba que ambos dan lo mismo
```

`ml/verify.mjs` compara las predicciones de JavaScript contra las de scikit-learn en las 6.782
filas de prueba. La diferencia máxima medida es **9,7 × 10⁻¹⁴**.

## Estructura del proyecto

```
docs/                     el sitio publicado (GitHub Pages sirve esta carpeta)
  index.html              las 7 secciones del sitio
  estilos.css
  app.js                  pinta las cifras y los gráficos leyendo report.json
  modelo.js               recorre los árboles y promedia: la predicción
  model.json              el bosque entrenado exportado (1,58 MB)
  report.json             todas las métricas, generado por train.py
  verificacion.json       resultado de la comprobación Python ↔ JavaScript
  filas.json              huella de cada fila y su partición (se descarga solo al pegar una fila)
  datos/                  el dataset original, descargable desde el sitio
ml/
  train.py                fases 1 a 4 de CRISP-ML(Q), de principio a fin
  verify.mjs              control de calidad de la fase 5
  model.joblib            el bosque entrenado, para recuperarlo desde Python
  prueba_X.csv            matriz de prueba, referencia para la verificación
  prueba_p.csv            probabilidades de Python, referencia para la verificación
  prueba_lineas.json      300 filas crudas del CSV con su probabilidad, para probar el pegado
  exploracion/            scripts usados para explorar los datos y comparar configuraciones
requirements.txt
```

Ninguna cifra del sitio está escrita a mano: `app.js` las lee de `report.json`, que genera
`train.py`. Si el modelo cambia, el sitio cambia con él.

## Probar el modelo con cualquier fila del archivo

La sección «Probar el modelo» del sitio tiene una caja donde se pega una fila entera de
`bank-full.csv` y el formulario se rellena solo, sin traducir valores a mano. Acepta filas
separadas por punto y coma, por tabuladores (al copiar desde Excel) o por comas, con o sin la
última columna.

Además de la predicción, el sitio dice:

- **Si el modelo usó esa fila para entrenar.** Identifica cada fila por una huella FNV-1a de 32
  bits de sus 16 columnas de entrada (45.211 huellas, ninguna repetida) y la busca en el índice
  de particiones. Acertar en una fila de entrenamiento es más fácil y no demuestra nada; el sitio
  lo advierte en lugar de ocultarlo.
- **Qué ocurrió en realidad**, si la fila trae la columna `y`, con el error de la estimación.

Las columnas `duration` (excluida por fuga de información) e `y` (el resultado) se leen pero no
entran al modelo: por eso el formulario tiene 15 campos y el archivo 17 columnas.

## Reproducir el proyecto

Requisitos: Python 3.11 o superior y Node.js 18 o superior.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe ml\train.py
node ml\verify.mjs
```

`train.py` fija `random_state = 42`, así que produce exactamente el mismo modelo y las mismas
métricas en cada ejecución. Imprime las seis fases por pantalla y reescribe `docs/model.json`,
`docs/report.json` y `ml/model.joblib`.

Para ver el sitio en local hace falta un servidor (el navegador no deja que una página abierta
con `file://` descargue `model.json`):

```powershell
python -m http.server 8099 --directory docs
```

Y abrir <http://localhost:8099>.

## Las seis fases de CRISP-ML(Q)

Cada fase tiene su sección en el sitio y su control de calidad.

| Fase | Sección del sitio | Control de calidad |
|---|---|---|
| 1. Comprensión del negocio y los datos | Problema y datos | 45.211 filas, 0 faltantes, 0 duplicados; todas las entradas se conocen antes de llamar |
| 2. Preparación de los datos | Preparación | Sin faltantes, sin filas compartidas entre particiones, `y` y `duration` fuera de las entradas |
| 3. Modelado | Modelo | `random_state = 42`, mismas particiones en las tres configuraciones, umbral fijado solo con validación |
| 4. Evaluación | Evaluación | Evaluado con datos no usados para entrenar ni para elegir parámetros |
| 5. Despliegue | Probar el modelo | Python y JavaScript coinciden con una diferencia máxima de 9,7 × 10⁻¹⁴, en las 6.782 filas de prueba y en 300 filas pegadas tal cual desde el CSV |
| 6. Monitoreo y mantenimiento | Monitoreo | Indicador, umbral, duración de la alerta y acción, todos definidos |

Las comprobaciones de las fases 1 a 4 están escritas como asertos dentro de `ml/train.py`: si
alguna fallara, el entrenamiento se detendría en lugar de producir un modelo silenciosamente
incorrecto.

## Aviso

Trabajo académico. El modelo se entrenó con campañas de 2008 a 2010 de un solo banco y **no está
validado para uso real**. Las recomendaciones del sitio son una demostración, no una política
comercial.
