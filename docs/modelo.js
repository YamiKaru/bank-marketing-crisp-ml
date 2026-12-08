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
