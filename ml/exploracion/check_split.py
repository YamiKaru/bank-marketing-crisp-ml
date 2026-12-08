import pandas as pd, numpy as np
DATA = r"C:/Users/frenc/Desktop/Evaluacion_Final/data/bank/bank-full.csv"
df = pd.read_csv(DATA, sep=";")
MES = {m:i for i,m in enumerate(["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"],1)}
mi = df.month.map(MES).to_numpy()
anio = np.empty(len(df), dtype=int); y = 2008
for k in range(len(df)):
    if k > 0 and mi[k] != mi[k-1] and mi[k] == 1: y += 1
    anio[k] = y
df["anio"] = anio
df["periodo"] = df.anio.astype(str) + "-" + pd.Series(mi, index=df.index).astype(str).str.zfill(2)
df["t"] = pd.to_datetime(dict(year=df.anio, month=mi, day=df.day), errors="coerce")
print("fechas invalidas:", int(df.t.isna().sum()))
print("rango:", df.t.min().date(), "->", df.t.max().date())
print("monotona por fecha:", bool(df.t.is_monotonic_increasing))
g = df.groupby("anio").agg(filas=("y","size"), tasa_si=("y", lambda s:(s=="yes").mean()*100)).round(2)
print("\n--- por anio ---\n", g.to_string())
n = len(df); i_tr, i_va = int(n*0.70), int(n*0.85)
for nom, sl in [("ENTRENAMIENTO", slice(0,i_tr)), ("VALIDACION", slice(i_tr,i_va)), ("PRUEBA", slice(i_va,n))]:
    p = df.iloc[sl]
    print(f"{nom:14s} {len(p):6d} filas  {p.t.min().date()} -> {p.t.max().date()}  tasa_si={round((p.y=='yes').mean()*100,2)}%  si={int((p.y=='yes').sum())}")
print("\n--- por periodo (ultimos 14) ---")
print(df.groupby("periodo").agg(filas=("y","size"), tasa_si=("y", lambda s:round((s=="yes").mean()*100,1))).tail(14).to_string())
