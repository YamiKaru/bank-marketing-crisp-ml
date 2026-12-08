import pandas as pd, numpy as np
DATA = r"C:/Users/frenc/Desktop/Evaluacion_Final/data/bank/bank-full.csv"
df = pd.read_csv(DATA, sep=";")
print("shape:", df.shape)
print("faltantes totales:", int(df.isna().sum().sum()))
print("duplicados:", int(df.duplicated().sum()))
print("\ntasa de 'yes':", round((df.y=="yes").mean()*100, 2), "%")
print("conteo y:\n", df.y.value_counts())
print("\ndtypes:\n", df.dtypes)
print("\n--- secuencia de meses (primeras transiciones) ---")
orden = {m:i for i,m in enumerate(["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"],1)}
mi = df.month.map(orden).to_numpy()
cambios = np.flatnonzero(np.diff(mi) != 0)
seq = [(0, df.month.iloc[0])] + [(int(c+1), df.month.iloc[c+1]) for c in cambios]
print(len(seq), "bloques de mes:", [s[1] for s in seq])
print("filas de inicio de cada bloque:", [s[0] for s in seq])
print("\n--- rangos numericos ---")
print(df[["age","balance","day","campaign","pdays","previous"]].describe().round(2).to_string())
print("\n--- pdays == -1 ---", int((df.pdays==-1).sum()), "de", len(df))
for c in ["job","marital","education","default","housing","loan","contact","poutcome"]:
    print(f"\n{c} ({df[c].nunique()}):", sorted(df[c].unique().tolist()))
