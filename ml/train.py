# -*- coding: utf-8 -*-
"""
Proyecto final - Tecnologias Emergentes I
Modelo de Machine Learning con CRISP-ML(Q)

Dataset: Bank Marketing (Moro, Laureano y Cortez, 2011) - UCI ML Repository
Decision que se apoya: a que clientes llamar en una campania de deposito a plazo.

Ejecuta las fases 1 a 4 de CRISP-ML(Q), guarda el modelo entrenado (model.joblib),
lo exporta a JSON para el navegador (docs/model.json) y escribe todas las metricas
y datos de los graficos en docs/report.json.
"""
import json, hashlib, platform, sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score,
                             average_precision_score, roc_curve)
from sklearn.model_selection import train_test_split
import joblib

SEMILLA = 42
RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "docs" / "datos" / "bank-full.csv"   # unica copia del dataset, servida por el sitio
DOCS = RAIZ / "docs"
ML = RAIZ / "ml"
DOCS.mkdir(parents=True, exist_ok=True)

PRESUPUESTO = 0.20   # solo se puede llamar al 20% de la lista
META_COBERTURA = 0.50  # la lista debe capturar >= 50% de las aceptaciones
LIMITE_MB = 2.0        # el modelo debe pesar menos de esto para cargar en el navegador

def titulo(t):
    print("\n" + "=" * 78); print(t); print("=" * 78)

# =============================================================================
# FASE 1 - COMPRENSION DEL NEGOCIO Y DE LOS DATOS
# =============================================================================
titulo("FASE 1 - COMPRENSION DEL NEGOCIO Y DE LOS DATOS")

bruto = CSV.read_bytes()
huella = hashlib.sha256(bruto).hexdigest()
df = pd.read_csv(CSV, sep=";")

n_filas, n_cols = df.shape
faltantes = int(df.isna().sum().sum())
duplicados = int(df.duplicated().sum())
tasa_global = float((df.y == "yes").mean())

print(f"archivo              : {CSV.name}  ({len(bruto):,} bytes)")
print(f"sha256               : {huella}")
print(f"filas x columnas     : {n_filas} x {n_cols}")
print(f"valores faltantes    : {faltantes}")
print(f"filas duplicadas     : {duplicados}")
print(f"tasa de aceptacion   : {tasa_global*100:.2f} %  "
      f"({int((df.y=='yes').sum())} si / {int((df.y=='no').sum())} no)")

# Reconstruccion de la fecha: la documentacion de UCI indica que bank-full.csv
# esta ordenado por fecha, de mayo de 2008 a noviembre de 2010. El archivo trae
# dia y mes pero no anio; se recupera avanzando un anio en cada paso a enero.
MESES = {m: i for i, m in enumerate(
    ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"], 1)}
mes_num = df.month.map(MESES).to_numpy()
anios = np.empty(n_filas, dtype=int); a = 2008
for k in range(n_filas):
    if k > 0 and mes_num[k] != mes_num[k-1] and mes_num[k] == 1:
        a += 1
    anios[k] = a
fecha = pd.to_datetime(dict(year=anios, month=mes_num, day=df.day))
assert fecha.is_monotonic_increasing, "la reconstruccion de fechas no es cronologica"
print(f"periodo cubierto     : {fecha.min().date()} a {fecha.max().date()} "
      f"(orden cronologico verificado)")

# Deriva temporal: la tasa de aceptacion cambia mucho entre anios.
deriva = (pd.DataFrame({"anio": anios, "y": df.y})
          .groupby("anio").agg(filas=("y", "size"),
                               tasa=("y", lambda s: float((s == "yes").mean()))))
print("\nderiva de la tasa de aceptacion por anio:")
for an, fil, ta in deriva.reset_index().itertuples(index=False):
    print(f"  {an}: {fil:6d} filas   {ta*100:5.2f} %")

deriva_mensual = (pd.DataFrame({"p": [f"{x:%Y-%m}" for x in fecha], "y": df.y})
                  .groupby("p").agg(filas=("y", "size"),
                                    tasa=("y", lambda s: float((s == "yes").mean())))
                  .reset_index())

# Diccionario de variables (fuente: bank-names.txt del repositorio UCI)
DICCIONARIO = [
 ("age","Edad del cliente en anios","Numerica","Entrada"),
 ("job","Tipo de trabajo (12 categorias)","Categorica","Entrada"),
 ("marital","Estado civil: casado, soltero o divorciado","Categorica","Entrada"),
 ("education","Nivel de estudios: primario, secundario, terciario o desconocido","Categorica","Entrada"),
 ("default","Tiene un credito en mora","Binaria","Entrada"),
 ("balance","Saldo medio anual de la cuenta, en euros","Numerica","Entrada"),
 ("housing","Tiene un prestamo hipotecario","Binaria","Entrada"),
 ("loan","Tiene un prestamo personal","Binaria","Entrada"),
 ("contact","Medio del ultimo contacto: movil, fijo o desconocido","Categorica","Entrada"),
 ("day","Dia del mes del ultimo contacto","Numerica","Entrada"),
 ("month","Mes del ultimo contacto","Categorica","Entrada"),
 ("duration","Duracion en segundos de la ultima llamada","Numerica","Excluida (fuga de informacion)"),
 ("campaign","Numero de contactos hechos a este cliente en esta campania","Numerica","Entrada"),
 ("pdays","Dias transcurridos desde el ultimo contacto de una campania anterior (-1 = nunca)","Numerica","Entrada"),
 ("previous","Numero de contactos hechos antes de esta campania","Numerica","Entrada"),
 ("poutcome","Resultado de la campania anterior: exito, fracaso, otro o desconocido","Categorica","Entrada"),
 ("y","El cliente contrato el deposito a plazo","Binaria","Objetivo"),
]
print(f"\nvariables: 16 de entrada + 1 objetivo; 1 excluida por fuga (duration)")
print("Control de calidad fase 1: los datos describen al cliente y su historial de")
print("contacto antes de la llamada, que es justo lo que se conoce al decidir a quien llamar.")

# =============================================================================
# FASE 2 - PREPARACION DE LOS DATOS
# =============================================================================
titulo("FASE 2 - PREPARACION DE LOS DATOS")

NUMERICAS = ["age", "balance", "day", "campaign", "pdays", "previous"]
BINARIAS  = ["default", "housing", "loan"]
NOMINALES = {
    "job": ["admin.","blue-collar","entrepreneur","housemaid","management","retired",
            "self-employed","services","student","technician","unemployed","unknown"],
    "marital": ["divorced","married","single"],
    "education": ["primary","secondary","tertiary","unknown"],
    "contact": ["cellular","telephone","unknown"],
    "month": ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"],
    "poutcome": ["failure","other","success","unknown"],
}
EXCLUIDAS = ["duration"]

for c, cats in NOMINALES.items():
    faltan = set(df[c].unique()) - set(cats)
    assert not faltan, f"categoria no prevista en {c}: {faltan}"

def construir_matriz(d: pd.DataFrame):
    """Convierte el DataFrame crudo en la matriz numerica que recibe el modelo."""
    cols, nombres = [], []
    for c in NUMERICAS:
        cols.append(d[c].to_numpy(dtype=float)); nombres.append(c)
    for c in BINARIAS:
        cols.append((d[c].to_numpy() == "yes").astype(float)); nombres.append(f"{c}=yes")
    # variable derivada: separa "nunca contactado" (pdays = -1) del resto
    cols.append((d["pdays"].to_numpy() != -1).astype(float)); nombres.append("contactado_antes")
    for c, cats in NOMINALES.items():
        for cat in cats:
            cols.append((d[c].to_numpy() == cat).astype(float)); nombres.append(f"{c}={cat}")
    return np.column_stack(cols), nombres

X, NOMBRES = construir_matriz(df)
yv = (df.y.to_numpy() == "yes").astype(int)

print(f"transformaciones aplicadas -> matriz de {X.shape[0]} x {X.shape[1]}")
print(f"  1. se excluyo 'duration' (solo se conoce al terminar la llamada: fuga)")
print(f"  2. {len(NUMERICAS)} variables numericas se mantuvieron en su escala original")
print(f"  3. {len(BINARIAS)} variables binarias se codificaron como 0/1")
print(f"  4. se derivo 'contactado_antes' a partir de pdays = -1")
print(f"  5. {len(NOMINALES)} variables categoricas se codificaron one-hot -> "
      f"{sum(len(v) for v in NOMINALES.values())} columnas")
print(f"  6. 'y' se codifico como 1 = si contrato, 0 = no contrato")

assert not np.isnan(X).any(), "quedaron valores faltantes en la matriz"
assert "y" not in NOMBRES and not any(n.startswith("duration") for n in NOMBRES)

# Particion estratificada 70 / 15 / 15 con semilla fija.
# Se eligio particion aleatoria estratificada y no temporal porque la tasa de
# aceptacion se multiplica por diez entre 2008 y 2010: un corte temporal dejaria
# el entrenamiento al 5,8 % y la prueba al 39,3 %, descalibrando las
# probabilidades que muestra el sitio. La deriva medida se traslada a la fase 6.
X_tr, X_tmp, y_tr, y_tmp, i_tr, i_tmp = train_test_split(
    X, yv, np.arange(n_filas), test_size=0.30, random_state=SEMILLA, stratify=yv)
X_va, X_te, y_va, y_te, i_va, i_te = train_test_split(
    X_tmp, y_tmp, i_tmp, test_size=0.50, random_state=SEMILLA, stratify=y_tmp)

particiones = []
for nom, yy in [("Entrenamiento", y_tr), ("Validacion", y_va), ("Prueba", y_te)]:
    particiones.append({"nombre": nom, "filas": int(len(yy)),
                        "porcentaje": round(len(yy) / n_filas * 100, 1),
                        "aceptaciones": int(yy.sum()),
                        "tasa": round(float(yy.mean()) * 100, 2)})
    print(f"  {nom:14s} {len(yy):6d} filas ({len(yy)/n_filas*100:4.1f} %)  "
          f"aceptaciones={int(yy.sum()):5d}  tasa={yy.mean()*100:5.2f} %")

assert len(set(i_tr) & set(i_va)) == 0 and len(set(i_tr) & set(i_te)) == 0 \
       and len(set(i_va) & set(i_te)) == 0, "las particiones comparten filas"
print("Control de calidad fase 2: sin faltantes, sin filas compartidas entre")
print("particiones, y ni 'y' ni 'duration' aparecen entre las entradas.")

# =============================================================================
# FASE 3 - MODELADO
# =============================================================================
titulo("FASE 3 - MODELADO")

def exportar_arbol(est):
    t = est.tree_
    val = t.value[:, 0, :]
    tot = val.sum(axis=1); tot[tot == 0] = 1.0
    p1 = (val[:, 1] / tot)
    hoja = t.children_left == -1
    return {
        "f": [int(x) if not hoja[i] else -1 for i, x in enumerate(t.feature)],
        "t": [float(x) if not hoja[i] else 0.0 for i, x in enumerate(t.threshold)],
        "l": [int(x) for x in t.children_left],
        "r": [int(x) for x in t.children_right],
        "p": [round(float(p1[i]), 12) if hoja[i] else 0.0 for i in range(t.node_count)],
    }

def peso_en_navegador(m):
    """Bytes que ocuparia el bosque exportado a JSON (requisito de despliegue)."""
    arb = [exportar_arbol(e) for e in m.estimators_]
    return len(json.dumps({"arboles": arb}, separators=(",", ":")).encode("utf-8"))

def cobertura_con_presupuesto(y_real, prob, presupuesto=PRESUPUESTO):
    """Proporcion de aceptaciones capturadas al llamar al mejor 'presupuesto' de la lista."""
    k = max(1, int(round(len(prob) * presupuesto)))
    orden = np.argsort(-prob, kind="stable")[:k]
    return float(y_real[orden].sum() / max(1, y_real.sum())), k, orden

CONFIGS = [
    {"nombre": "Bosque compacto",  "n_estimators": 120, "max_depth": 8,  "min_samples_leaf": 30},
    {"nombre": "Bosque intermedio","n_estimators": 120, "max_depth": 16, "min_samples_leaf": 20},
    {"nombre": "Bosque profundo",  "n_estimators": 150, "max_depth": 20, "min_samples_leaf": 5},
]
comparacion = []
print(f"requisito de despliegue: el modelo exportado debe pesar menos de {LIMITE_MB} MB\n")
for cfg in CONFIGS:
    m = RandomForestClassifier(
        n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"], random_state=SEMILLA, n_jobs=-1)
    m.fit(X_tr, y_tr)
    p = m.predict_proba(X_va)[:, 1]
    cob_v, _, _ = cobertura_con_presupuesto(y_va, p)
    auc_v = float(roc_auc_score(y_va, p))
    nodos = int(sum(t.tree_.node_count for t in m.estimators_))
    mb = peso_en_navegador(m) / 1024 / 1024
    cabe = mb < LIMITE_MB
    comparacion.append({**cfg, "cobertura_val": round(cob_v * 100, 2),
                        "auc_val": round(auc_v, 4), "nodos": nodos,
                        "mb": round(mb, 2), "cumple_limite": cabe, "_m": m})
    print(f"  {cfg['nombre']:18s} prof={str(cfg['max_depth']):>4s}  hoja>={cfg['min_samples_leaf']:3d}  "
          f"nodos={nodos:>7,}  {mb:5.2f} MB {'(cabe)  ' if cabe else '(excede)'}  "
          f"cobertura@20%={cob_v*100:5.2f} %  AUC={auc_v:.4f}")

aptas = [c for c in comparacion if c["cumple_limite"]]
assert aptas, "ninguna configuracion cumple el limite de tamanio"
elegida = max(aptas, key=lambda c: (c["cobertura_val"], c["auc_val"]))
modelo = elegida.pop("_m")
for c in comparacion:
    c.pop("_m", None)
    c["elegida"] = (c["nombre"] == elegida["nombre"])
print(f"\nconfiguracion elegida: {elegida['nombre']} "
      f"(mayor cobertura en validacion: {elegida['cobertura_val']} %)")
print(f"semilla aleatoria fijada en {SEMILLA}")
print("Control de calidad fase 3: las tres configuraciones usaron exactamente las")
print("mismas particiones y random_state=42, asi que la comparacion es reproducible.")

importancias = sorted(
    [{"variable": n, "importancia": round(float(v) * 100, 2)}
     for n, v in zip(NOMBRES, modelo.feature_importances_)],
    key=lambda d: -d["importancia"])

# Umbral operativo: el que corresponde a llamar al 20 % de la lista, fijado en
# validacion para no usar el conjunto de prueba al tomar esta decision.
p_va = modelo.predict_proba(X_va)[:, 1]
umbral = float(np.quantile(p_va, 1 - PRESUPUESTO))
umbral_medio = float(np.quantile(p_va, 1 - 0.50))
print(f"umbral operativo (del 20 % superior en validacion): {umbral:.4f}")
print(f"umbral de prioridad media (50 % en validacion):      {umbral_medio:.4f}")

# =============================================================================
# FASE 4 - EVALUACION
# =============================================================================
titulo("FASE 4 - EVALUACION (conjunto de prueba, nunca usado antes)")

p_te = modelo.predict_proba(X_te)[:, 1]
cob, k_llamadas, orden_te = cobertura_con_presupuesto(y_te, p_te)
auc = float(roc_auc_score(y_te, p_te))
ap  = float(average_precision_score(y_te, p_te))
pred = (p_te >= umbral).astype(int)
mc = confusion_matrix(y_te, pred, labels=[0, 1])
tn, fp, fn, tp = (int(v) for v in mc.ravel())

# Error de la probabilidad: equivalente al error absoluto de un modelo de
# regresion, pero medido sobre la probabilidad. Para un solo cliente no indica
# acierto ni fallo; cobra sentido promediado sobre todas las filas de prueba.
mae_prob = float(np.abs(y_te - p_te).mean())
brier = float(((y_te - p_te) ** 2).mean())

tasa_prueba = float(y_te.mean())
cobertura_azar = PRESUPUESTO
mejora = cob / cobertura_azar
precision_lista = float(y_te[orden_te].mean())

print(f"METRICA PRINCIPAL  cobertura de aceptaciones con el 20 % de llamadas: {cob*100:.2f} %")
print(f"                   (llamar al azar capturaria {cobertura_azar*100:.0f} % -> mejora de {mejora:.2f} veces)")
print(f"CRITERIO DE EXITO  cobertura >= {META_COBERTURA*100:.0f} %  ->  "
      f"{'SE CUMPLE' if cob >= META_COBERTURA else 'NO SE CUMPLE'}")
print(f"\nROC-AUC                      : {auc:.4f}")
print(f"Precision media (PR-AUC)     : {ap:.4f}")
print(f"Exactitud en el umbral       : {accuracy_score(y_te, pred):.4f}")
print(f"Precision en el umbral       : {precision_score(y_te, pred, zero_division=0):.4f}")
print(f"Sensibilidad en el umbral    : {recall_score(y_te, pred, zero_division=0):.4f}")
print(f"F1 en el umbral              : {f1_score(y_te, pred, zero_division=0):.4f}")
print(f"Error medio de la probabilidad: {mae_prob*100:.2f} puntos")
print(f"Puntuacion de Brier          : {brier:.4f}")
print(f"\nmatriz de confusion (umbral {umbral:.4f}):")
print(f"                      predice NO   predice SI")
print(f"  real NO contrata    {tn:10d}   {fp:10d}")
print(f"  real SI contrata    {fn:10d}   {tp:10d}")
print(f"\nde las {k_llamadas} llamadas de la lista, {int(y_te[orden_te].sum())} aceptan "
      f"-> {precision_lista*100:.1f} % de acierto, frente al {tasa_prueba*100:.1f} % de llamar al azar")

# Curva de ganancia acumulada (grafico de la fase 4, junto a la matriz de confusion)
orden_full = np.argsort(-p_te, kind="stable")
ganancia_acum = np.cumsum(y_te[orden_full]) / max(1, y_te.sum())
puntos = np.linspace(0, 1, 51)
curva_ganancia = [{"x": round(float(q), 4),
                   "y": round(float(0 if q == 0 else ganancia_acum[min(len(ganancia_acum)-1,
                        max(0, int(round(q*len(ganancia_acum)))-1))]), 4)} for q in puntos]
# Grafico de calibracion: equivalente, para un modelo de clasificacion, al
# grafico de predicho contra observado de un modelo de regresion. Se ordenan
# las filas de prueba por probabilidad estimada y se parten en diez grupos del
# mismo tamanio; en cada grupo se compara la probabilidad media que dio el
# modelo con la proporcion que realmente contrato.
N_GRUPOS = 10
grupos = np.array_split(np.argsort(p_te, kind="stable"), N_GRUPOS)
calibracion, ece = [], 0.0
for gi, g in enumerate(grupos, 1):
    est, obs = float(p_te[g].mean()), float(y_te[g].mean())
    ece += len(g) / len(y_te) * abs(obs - est)
    calibracion.append({
        "grupo": gi, "n": int(len(g)),
        "estimado": round(est * 100, 2), "observado": round(obs * 100, 2),
        "desde": round(float(p_te[g].min()) * 100, 2),
        "hasta": round(float(p_te[g].max()) * 100, 2),
        "aceptaciones": int(y_te[g].sum()),
    })
print("\ncalibracion por decil de probabilidad estimada:")
print(f"  {'grupo':>5} {'filas':>6} {'rango estimado':>18} {'estimado':>9} {'observado':>10}")
for c in calibracion:
    print(f"  {c['grupo']:>5} {c['n']:>6} {c['desde']:>8.2f} a {c['hasta']:>6.2f} % "
          f"{c['estimado']:>8.2f} % {c['observado']:>9.2f} %")
print(f"error de calibracion medio (ECE): {ece*100:.2f} puntos")

fpr, tpr, _ = roc_curve(y_te, p_te)
idx = np.linspace(0, len(fpr) - 1, 60).astype(int)
curva_roc = [{"x": round(float(fpr[i]), 4), "y": round(float(tpr[i]), 4)} for i in idx]

print("Control de calidad fase 4: el conjunto de prueba no se uso para elegir la")
print("configuracion ni el umbral; ambos se fijaron solo con validacion.")

# =============================================================================
# FASE 5 - DESPLIEGUE: exportar el modelo para el navegador
# =============================================================================
titulo("FASE 5 - DESPLIEGUE (exportacion del modelo)")

joblib.dump({"modelo": modelo, "nombres": NOMBRES, "umbral": umbral,
             "umbral_medio": umbral_medio, "semilla": SEMILLA}, ML / "model.joblib")
print(f"modelo Python guardado: {(ML/'model.joblib').stat().st_size/1024:.0f} KB")

modelo_js = {
    "tipo": "RandomForestClassifier",
    "biblioteca": f"scikit-learn {sklearn.__version__}",
    "n_arboles": len(modelo.estimators_),
    "semilla": SEMILLA,
    "nombres": NOMBRES,
    "numericas": NUMERICAS,
    "binarias": BINARIAS,
    "nominales": NOMINALES,
    "umbral": umbral,
    "umbral_medio": umbral_medio,
    "arboles": [exportar_arbol(e) for e in modelo.estimators_],
}
(DOCS / "model.json").write_text(json.dumps(modelo_js, separators=(",", ":")), encoding="utf-8")
tam = (DOCS / "model.json").stat().st_size
print(f"modelo para el navegador: docs/model.json  ({tam/1024/1024:.2f} MB, "
      f"{len(modelo.estimators_)} arboles)")

# Casos de prueba precargados: filas reales del conjunto de prueba que producen
# las tres recomendaciones distintas.
def banda(p):
    if p >= umbral: return "alta"
    if p >= umbral_medio: return "media"
    return "baja"

casos, usadas = [], set()
for objetivo, etiqueta in [("alta", "Prioridad alta"), ("media", "Prioridad media"), ("baja", "No llamar")]:
    candidatos = [j for j in range(len(i_te)) if banda(p_te[j]) == objetivo and j not in usadas]
    if objetivo == "alta":
        candidatos.sort(key=lambda j: -p_te[j])
    elif objetivo == "baja":
        candidatos.sort(key=lambda j: p_te[j])
    else:
        candidatos.sort(key=lambda j: abs(p_te[j] - (umbral + umbral_medio) / 2))
    # se prefiere un caso cuyo resultado real coincida con la recomendacion
    pref = [j for j in candidatos[:400] if (y_te[j] == 1) == (objetivo == "alta")] or candidatos
    j = pref[0]; usadas.add(j)
    fila = df.iloc[int(i_te[j])]
    casos.append({
        "etiqueta": etiqueta, "banda": objetivo,
        "probabilidad": round(float(p_te[j]), 12),
        "real": "si" if y_te[j] == 1 else "no",
        "fila_csv": int(i_te[j]) + 2,
        "fecha": f"{fecha.iloc[int(i_te[j])]:%Y-%m-%d}",
        "valores": {c: (int(fila[c]) if c in NUMERICAS else str(fila[c]))
                    for c in NUMERICAS + BINARIAS + list(NOMINALES)},
    })
    print(f"  caso {etiqueta:16s} p={p_te[j]*100:5.1f} %  resultado real={casos[-1]['real']:3s}  "
          f"(fila {casos[-1]['fila_csv']} del CSV)")

# Indice de particiones: permite que el sitio diga, para una fila pegada en el
# formulario, si el modelo la uso para entrenar o si estaba reservada. Se guarda
# una huella FNV-1a de 32 bits de las 16 columnas de entrada, no los datos.
def huella_fila(campos):
    texto = "|".join(c.strip().strip(chr(34)).strip().lower() for c in campos[:16])
    h = 0x811C9DC5
    for b in texto.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h

lineas = CSV.read_text(encoding="utf-8").splitlines()[1:]
assert len(lineas) == n_filas, "el archivo no tiene las filas esperadas"
huellas = [huella_fila(l.split(";")) for l in lineas]
vistas, repetidas = set(), set()
for h in huellas:
    (repetidas if h in vistas else vistas).add(h)
print(f"huellas de fila: {len(vistas)} distintas de {n_filas}, {len(repetidas)} repetidas")

indice = {
    "algoritmo": "FNV-1a de 32 bits sobre las 16 columnas de entrada, en minusculas y sin comillas",
    "entrenamiento": sorted({huellas[i] for i in i_tr}),
    "validacion": sorted({huellas[i] for i in i_va}),
    "prueba": sorted({huellas[i] for i in i_te}),
    "ambiguas": sorted(repetidas),
}
(DOCS / "filas.json").write_text(json.dumps(indice, separators=(",", ":")), encoding="utf-8")
print(f"indice de particiones: docs/filas.json "
      f"({(DOCS/'filas.json').stat().st_size/1024:.0f} KB)")

# Muestra de lineas crudas del archivo con su probabilidad, para que
# ml/verify.mjs compruebe tambien el analisis de una fila pegada en el formulario.
rng = np.random.default_rng(SEMILLA)
muestra = [int(v) for v in rng.choice(n_filas, size=300, replace=False)]
p_muestra = modelo.predict_proba(X[muestra])[:, 1]
parts = {}
for k in i_tr: parts[int(k)] = "entrenamiento"
for k in i_va: parts[int(k)] = "validacion"
for k in i_te: parts[int(k)] = "prueba"
(ML / "prueba_lineas.json").write_text(json.dumps([
    {"linea": lineas[idx], "p": float(pr), "fila_csv": idx + 2, "particion": parts[idx]}
    for idx, pr in zip(muestra, p_muestra)
], ensure_ascii=False), encoding="utf-8")
print(f"muestra de lineas crudas: ml/prueba_lineas.json ({len(muestra)} filas)")

np.savetxt(ML / "prueba_X.csv", X_te, delimiter=",", fmt="%.10g")
np.savetxt(ML / "prueba_p.csv", p_te, delimiter=",", fmt="%.17g")
print(f"referencia para verificar JavaScript: ml/prueba_X.csv y ml/prueba_p.csv "
      f"({len(p_te)} filas)")

# =============================================================================
# FASE 6 + informe
# =============================================================================
titulo("INFORME")

informe = {
    "proyecto": "A que clientes llamar en una campania de deposito a plazo",
    "generado_con": {
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__,
    },
    "fase1": {
        "decision": "A que clientes del banco llamar en la proxima campania de deposito a plazo.",
        "criterio_exito": {
            "texto": ("Con un presupuesto que solo permite llamar al 20 % de los clientes, "
                      "la lista ordenada por el modelo debe capturar al menos el 50 % de las "
                      "aceptaciones; llamar al azar capturaria cerca del 20 %."),
            "presupuesto": PRESUPUESTO, "meta_cobertura": META_COBERTURA,
            "limite_mb": LIMITE_MB,
        },
        "datos": {
            "nombre": "Bank Marketing (bank-full.csv)",
            "fuente": "UCI Machine Learning Repository, id 222",
            "url": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
            "cita": ("S. Moro, R. Laureano y P. Cortez (2011). Using Data Mining for Bank Direct "
                     "Marketing: An Application of the CRISP-DM Methodology. ESM'2011, pp. 117-121."),
            "licencia": "CC BY 4.0",
            "filas": n_filas, "columnas": n_cols, "entradas_modelo": X.shape[1],
            "faltantes": faltantes, "duplicados": duplicados,
            "bytes": len(bruto), "sha256": huella,
            "tasa_aceptacion": round(tasa_global * 100, 2),
            "aceptaciones": int((df.y == "yes").sum()),
            "rechazos": int((df.y == "no").sum()),
            "periodo": {"desde": f"{fecha.min():%Y-%m-%d}", "hasta": f"{fecha.max():%Y-%m-%d}"},
        },
        "diccionario": [{"variable": v, "descripcion": d, "tipo": t, "uso": u}
                        for v, d, t, u in DICCIONARIO],
        "deriva_anual": [{"anio": int(a_), "filas": int(f_), "tasa": round(float(t_) * 100, 2)}
                         for a_, f_, t_ in deriva.reset_index().itertuples(index=False)],
        "deriva_mensual": [{"periodo": r.p, "filas": int(r.filas), "tasa": round(float(r.tasa) * 100, 2)}
                           for r in deriva_mensual.itertuples(index=False)],
    },
    "fase2": {
        "excluidas": EXCLUIDAS, "numericas": NUMERICAS, "binarias": BINARIAS,
        "nominales": {k: len(v) for k, v in NOMINALES.items()},
        "n_entradas": X.shape[1], "particiones": particiones, "semilla": SEMILLA,
    },
    "fase3": {
        "algoritmo": "RandomForestClassifier (bosque aleatorio de clasificacion)",
        "configuraciones": comparacion, "elegida": elegida["nombre"],
        "limite_mb": LIMITE_MB,
        "parametros": {"n_estimators": elegida["n_estimators"], "max_depth": elegida["max_depth"],
                       "min_samples_leaf": elegida["min_samples_leaf"], "random_state": SEMILLA},
        "importancias": importancias[:12],
        "umbral": round(umbral, 6), "umbral_medio": round(umbral_medio, 6),
    },
    "fase4": {
        "metrica_principal": {"nombre": "Cobertura de aceptaciones con el 20 % de llamadas",
                              "valor": round(cob * 100, 2), "unidad": "%"},
        "cobertura_azar": round(cobertura_azar * 100, 2),
        "mejora_veces": round(mejora, 2),
        "cumple_criterio": bool(cob >= META_COBERTURA),
        "auc": round(auc, 4), "pr_auc": round(ap, 4),
        "exactitud": round(float(accuracy_score(y_te, pred)), 4),
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "sensibilidad": round(float(recall_score(y_te, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
        "mae_probabilidad": round(mae_prob * 100, 2),
        "brier": round(brier, 4),
        "matriz_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "filas_prueba": int(len(y_te)), "aceptaciones_prueba": int(y_te.sum()),
        "llamadas_presupuesto": int(k_llamadas),
        "aceptaciones_capturadas": int(y_te[orden_te].sum()),
        "precision_lista": round(precision_lista * 100, 2),
        "tasa_base_prueba": round(tasa_prueba * 100, 2),
        "curva_ganancia": curva_ganancia, "curva_roc": curva_roc,
        "calibracion": calibracion, "ece": round(ece * 100, 2),
        "n_grupos_calibracion": N_GRUPOS,
    },
    "fase5": {"modelo_json_mb": round(tam / 1024 / 1024, 2),
              "n_arboles": len(modelo.estimators_), "casos": casos},
    "fase6": {
        "umbral_reentrenamiento": round(META_COBERTURA * 100, 2),
        "deriva_observada": {"min": round(float(deriva.tasa.min()) * 100, 2),
                             "max": round(float(deriva.tasa.max()) * 100, 2)},
    },
}
(DOCS / "report.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"informe escrito: docs/report.json ({(DOCS/'report.json').stat().st_size/1024:.0f} KB)")
print("\nLISTO.")
