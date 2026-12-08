/* Control de calidad de la fase 5.
   Comprueba que el predictor JavaScript del sitio produce las mismas
   probabilidades que scikit-learn sobre las 6.782 filas del conjunto de prueba,
   y que la codificacion del formulario reproduce los casos precargados.
   Uso:  node ml/verify.mjs                                                  */
import { readFileSync, writeFileSync } from "node:fs";
import { predecirProb, construirVector, nombresEsperados } from "../docs/modelo.js";

const RAIZ = new URL("../", import.meta.url);
const leer = (r) => readFileSync(new URL(r, RAIZ), "utf8");
const modelo = JSON.parse(leer("docs/model.json"));
const informe = JSON.parse(leer("docs/report.json"));

console.log("Verificacion Python <-> JavaScript");
console.log("=".repeat(70));

// --- 1. el orden de las columnas coincide con el del entrenamiento -----------
const esperados = nombresEsperados(modelo);
const iguales = esperados.length === modelo.nombres.length &&
  esperados.every((n, i) => n === modelo.nombres[i]);
console.log(`columnas: ${modelo.nombres.length} esperadas, orden ${iguales ? "coincide" : "NO COINCIDE"}`);
if (!iguales) {
  const i = esperados.findIndex((n, k) => n !== modelo.nombres[k]);
  console.error(`  primera diferencia en la posicion ${i}: JS="${esperados[i]}" Python="${modelo.nombres[i]}"`);
  process.exit(1);
}

// --- 2. las 6.782 filas de prueba -------------------------------------------
const filas = leer("ml/prueba_X.csv").trim().split(/\r?\n/).map((l) => l.split(",").map(Number));
const refs  = leer("ml/prueba_p.csv").trim().split(/\r?\n/).map(Number);
if (filas.length !== refs.length) { console.error("los archivos de referencia no coinciden"); process.exit(1); }

let maxDif = 0, peor = -1;
const t0 = performance.now();
for (let i = 0; i < filas.length; i++) {
  const d = Math.abs(predecirProb(modelo, filas[i]) - refs[i]);
  if (d > maxDif) { maxDif = d; peor = i; }
}
const ms = performance.now() - t0;
console.log(`filas comparadas: ${filas.length}`);
console.log(`diferencia maxima: ${maxDif.toExponential(3)} (fila ${peor})`);
console.log(`tiempo: ${ms.toFixed(0)} ms en total, ${(ms / filas.length).toFixed(3)} ms por prediccion`);

// --- 3. los casos precargados, partiendo de los valores del formulario ------
console.log("-".repeat(70));
let maxDifCasos = 0;
for (const c of informe.fase5.casos) {
  const p = predecirProb(modelo, construirVector(modelo, c.valores));
  const d = Math.abs(p - c.probabilidad);
  maxDifCasos = Math.max(maxDifCasos, d);
  console.log(`  ${c.etiqueta.padEnd(28)} Python=${(c.probabilidad * 100).toFixed(4)} %  ` +
              `JavaScript=${(p * 100).toFixed(4)} %  diferencia=${d.toExponential(2)}`);
}

// --- 4. los tres casos dan recomendaciones distintas ------------------------
const bandas = new Set(informe.fase5.casos.map((c) => c.banda));
console.log(`bandas distintas en los casos precargados: ${bandas.size} de 3`);

const TOL = 1e-9;
const ok = maxDif < TOL && maxDifCasos < TOL && bandas.size === 3;
console.log("=".repeat(70));
console.log(ok ? `RESULTADO: equivalencia verificada (diferencia maxima < ${TOL})`
               : "RESULTADO: FALLO");
writeFileSync(new URL("docs/verificacion.json", RAIZ), JSON.stringify({
  fecha: new Date().toISOString().slice(0, 10),
  node: process.version,
  filas_comparadas: filas.length,
  diferencia_maxima: maxDif,
  diferencia_maxima_casos: maxDifCasos,
  tolerancia: TOL,
  ms_por_prediccion: Number((ms / filas.length).toFixed(4)),
  bandas_distintas: bandas.size,
  resultado: ok ? "equivalencia verificada" : "fallo",
}, null, 1), "utf8");
process.exit(ok ? 0 : 1);
