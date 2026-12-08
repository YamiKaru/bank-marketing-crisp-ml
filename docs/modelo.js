/* Predictor del bosque aleatorio en el navegador.
   Reproduce RandomForestClassifier.predict_proba de scikit-learn: recorre cada
   arbol y promedia la proporcion de la clase 1 guardada en la hoja alcanzada.
   El mismo archivo lo usa ml/verify.mjs para comprobar la equivalencia con Python. */

/** Orden exacto de las columnas con que se entreno el modelo. */
export function nombresEsperados(spec) {
  const n = [];
  for (const c of spec.numericas) n.push(c);
  for (const c of spec.binarias) n.push(`${c}=yes`);
  n.push("contactado_antes");
  for (const [c, cats] of Object.entries(spec.nominales))
    for (const cat of cats) n.push(`${c}=${cat}`);
  return n;
}

/** Convierte los valores del formulario en el vector numerico de entrada. */
export function construirVector(spec, valores) {
  const x = [];
  for (const c of spec.numericas) {
    const v = Number(valores[c]);
    if (!Number.isFinite(v)) throw new Error(`valor no numerico en "${c}"`);
    x.push(v);
  }
  for (const c of spec.binarias) x.push(valores[c] === "yes" ? 1 : 0);
  x.push(Number(valores.pdays) !== -1 ? 1 : 0);
  for (const [c, cats] of Object.entries(spec.nominales)) {
    if (!cats.includes(valores[c])) throw new Error(`categoria desconocida en "${c}": ${valores[c]}`);
    for (const cat of cats) x.push(valores[c] === cat ? 1 : 0);
  }
  return x;
}

/** Probabilidad que da un solo arbol. */
function probArbol(a, x) {
  let i = 0;
  while (a.f[i] !== -1) i = x[a.f[i]] <= a.t[i] ? a.l[i] : a.r[i];
  return a.p[i];
}

/** Probabilidad de que el cliente contrate el deposito, entre 0 y 1. */
export function predecirProb(modelo, x) {
  let s = 0;
  for (const a of modelo.arboles) s += probArbol(a, x);
  return s / modelo.arboles.length;
}

/* -------------------------------------------------------------------------
   Lectura de una fila cruda del archivo bank-full.csv

   Orden de las columnas del archivo:
   age;job;marital;education;default;balance;housing;loan;contact;day;month;
   duration;campaign;pdays;previous;poutcome;y
   La columna 12 (duration) se lee pero no se usa: quedo excluida del modelo
   por fuga de informacion. La 17 (y) es el resultado real, si viene incluida.
   ---------------------------------------------------------------------- */
export const COLUMNAS_CSV = [
  "age", "job", "marital", "education", "default", "balance", "housing", "loan",
  "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome", "y",
];

const CAMPOS_FORMULARIO = COLUMNAS_CSV.filter((c) => c !== "duration" && c !== "y");

/** Huella FNV-1a de 32 bits de las 16 columnas de entrada; la misma que calcula train.py. */
export function huellaFila(campos) {
  const texto = campos.slice(0, 16).map((c) => limpiar(c).toLowerCase()).join("|");
  let h = 0x811C9DC5;
  for (const b of new TextEncoder().encode(texto)) {
    h ^= b;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function limpiar(c) {
  return String(c ?? "").trim().replace(/^"(.*)"$/s, "$1").trim();
}

/**
 * Lee una linea de bank-full.csv y devuelve los valores del formulario.
 * Acepta la fila con o sin la ultima columna (y), y con o sin comillas.
 * Lanza un error con un mensaje en castellano si la linea no es valida.
 */
export function parsearFilaCsv(modelo, linea) {
  const bruto = String(linea).replace(/\r/g, "").trim();
  if (!bruto) throw new Error("No hay nada que leer: pegue una fila del archivo.");

  // El archivo usa punto y coma, pero al copiar una fila desde Excel o desde una
  // hoja de calculo llegan tabuladores, y a veces comas. Se acepta cualquiera.
  const sep = bruto.includes(";") ? ";" : bruto.includes("\t") ? "\t" : ",";
  const campos = bruto.split(sep).map(limpiar);
  if (campos[0].toLowerCase() === "age") {
    throw new Error("Eso es la fila de encabezados del archivo, no un registro. " +
                    "Pegue cualquiera de las filas siguientes.");
  }
  if (campos.length < 16) {
    throw new Error(`La fila tiene ${campos.length} columnas y el archivo usa 17, ` +
                    `separadas por punto y coma. ¿Copió la fila entera?`);
  }
  if (campos.length > 17) {
    throw new Error(`La fila tiene ${campos.length} columnas y el archivo usa 17. ` +
                    `Parece que pegó más de una fila.`);
  }

  const valores = {};
  for (const campo of CAMPOS_FORMULARIO) {
    const v = campos[COLUMNAS_CSV.indexOf(campo)];
    if (modelo.numericas.includes(campo)) {
      const n = Number(v);
      if (!Number.isFinite(n)) throw new Error(`La columna "${campo}" no es un número: "${v}".`);
      valores[campo] = n;
    } else if (modelo.binarias.includes(campo)) {
      if (v !== "yes" && v !== "no") throw new Error(`La columna "${campo}" debe ser yes o no: "${v}".`);
      valores[campo] = v;
    } else {
      const cats = modelo.nominales[campo];
      if (!cats || !cats.includes(v)) {
        throw new Error(`El valor "${v}" no es una categoría válida de "${campo}".`);
      }
      valores[campo] = v;
    }
  }

  const yBruto = campos.length === 17 ? campos[16] : null;
  if (yBruto !== null && yBruto !== "yes" && yBruto !== "no") {
    throw new Error(`La última columna debe ser yes o no: "${yBruto}".`);
  }

  return {
    valores,
    real: yBruto === null ? null : (yBruto === "yes" ? "si" : "no"),
    duration: Number(campos[11]),
    huella: huellaFila(campos),
  };
}

/** Traduce la probabilidad en la accion concreta que se recomienda. */
export function recomendar(modelo, p) {
  if (p >= modelo.umbral)
    return {
      banda: "alta", etiqueta: "Prioridad alta",
      accion: "Incluir en la lista de llamadas de esta campaña",
      detalle: "Asignar la llamada a un asesor con disponibilidad en los próximos días y ofrecer " +
               "el depósito a plazo como producto principal de la conversación.",
    };
  if (p >= modelo.umbral_medio)
    return {
      banda: "media", etiqueta: "Prioridad media",
      accion: "Llamar solo si queda capacidad en la campaña",
      detalle: "Mantener en lista de reserva. Conviene contactarlo antes por un canal más barato, " +
               "como correo electrónico, y reservar la llamada para los clientes de prioridad alta.",
    };
  return {
    banda: "baja", etiqueta: "No llamar en esta campaña",
    accion: "Destinar la llamada a otro cliente de la lista",
    detalle: "La probabilidad está por debajo del umbral de prioridad media. Gastar una llamada en " +
             "este cliente restaría presupuesto a otro con más opciones de contratar.",
  };
}
