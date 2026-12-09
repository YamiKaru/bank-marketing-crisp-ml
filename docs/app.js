/* =========================================================================
   ¿A quién llamar? — lógica del sitio
   Proyecto final de Tecnologías Emergentes I · CRISP-ML(Q)

   Todas las cifras se leen de report.json, el informe que genera ml/train.py.
   La predicción la calcula modelo.js, el mismo archivo que verifica ml/verify.mjs.
   ====================================================================== */

import { construirVector, predecirProb, recomendar, parsearFilaCsv } from "./modelo.js";

/* -------------------------------------------------------------------------
   EQUIPO — editar aquí los nombres de los integrantes
   ---------------------------------------------------------------------- */
const EQUIPO = ["Joseph Nicolas Luna Hidalgo"];

/* ----------------------------------------------------------- utilidades -- */
const $  = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

const nf = (d = 0) => new Intl.NumberFormat("es-ES", { minimumFractionDigits: d, maximumFractionDigits: d });
const num   = (v, d = 0) => nf(d).format(v);
const pct   = (v, d = 1) => nf(d).format(v) + " %";
const NBSP  = " ";

const MESES_LARGO = ["enero","febrero","marzo","abril","mayo","junio","julio",
                     "agosto","septiembre","octubre","noviembre","diciembre"];

function fechaLarga(iso) {
  const [a, m, d] = String(iso).split("-").map(Number);
  return `${d} de ${MESES_LARGO[m - 1]} de ${a}`;
}

/** Lee un valor anidado de un objeto: ruta("fase4.auc") */
function ruta(obj, camino) {
  return camino.split(".").reduce((o, k) => (o == null ? o : o[k]), obj);
}

function formatear(valor, fmt) {
  switch (fmt) {
    case "pct1":
    case "pct1raw":  return pct(valor, 1);
    case "pct0raw":  return pct(valor, 0);
    case "pct0":     return pct(valor * 100, 0);
    case "pct1frac": return pct(valor * 100, 1);
    case "veces":    return num(valor, 2) + NBSP + "×";
    case "puntos":   return num(valor, 2) + NBSP + "pts";
    case "miles":    return num(valor, 0);
    case "dec4":     return num(valor, 4);
    case "dec3":     return num(valor, 3);
    case "largo":    return num(valor.length, 0);
    case "fecha":    return fechaLarga(valor);
    default:
      if (typeof valor === "number") {
        return Number.isInteger(valor) ? num(valor, 0) : num(valor, 2);
      }
      return String(valor);
  }
}

/* --------------------------------------------- etiquetas de categorías -- */
const ETIQUETAS = {
  job: {
    "admin.": "Administrativo", "blue-collar": "Obrero", entrepreneur: "Empresario",
    housemaid: "Empleada del hogar", management: "Directivo", retired: "Jubilado",
    "self-employed": "Autónomo", services: "Servicios", student: "Estudiante",
    technician: "Técnico", unemployed: "Desempleado", unknown: "Desconocido",
  },
  marital: { divorced: "Divorciado o viudo", married: "Casado", single: "Soltero" },
  education: { primary: "Primaria", secondary: "Secundaria", tertiary: "Superior", unknown: "Desconocido" },
  contact: { cellular: "Teléfono móvil", telephone: "Teléfono fijo", unknown: "Desconocido" },
  month: {
    jan: "Enero", feb: "Febrero", mar: "Marzo", apr: "Abril", may: "Mayo", jun: "Junio",
    jul: "Julio", aug: "Agosto", sep: "Septiembre", oct: "Octubre", nov: "Noviembre", dec: "Diciembre",
  },
  poutcome: {
    failure: "Fracasó (no contrató)", other: "Otro resultado",
    success: "Tuvo éxito (sí contrató)", unknown: "Sin campaña anterior",
  },
  default: { no: "No", yes: "Sí" },
  housing: { no: "No", yes: "Sí" },
  loan: { no: "No", yes: "Sí" },
};

const NOMBRES_BASE = {
  age: "Edad", balance: "Saldo medio anual", day: "Día del mes",
  campaign: "Llamadas en esta campaña", pdays: "Días desde el último contacto",
  previous: "Contactos anteriores", contactado_antes: "Fue contactado antes",
  "default=yes": "Tiene crédito en mora", "housing=yes": "Tiene hipoteca",
  "loan=yes": "Tiene préstamo personal",
};
const PREFIJOS = {
  job: "Profesión", marital: "Estado civil", education: "Estudios",
  contact: "Medio de contacto", month: "Mes", poutcome: "Campaña anterior",
};

/** Traduce el nombre interno de una columna a una etiqueta legible. */
function etiquetaVariable(nombre) {
  if (NOMBRES_BASE[nombre]) return NOMBRES_BASE[nombre];
  const i = nombre.indexOf("=");
  if (i > 0) {
    const base = nombre.slice(0, i), cat = nombre.slice(i + 1);
    const pre = PREFIJOS[base] || base;
    const val = (ETIQUETAS[base] && ETIQUETAS[base][cat]) || cat;
    return `${pre}: ${val}`;
  }
  return nombre;
}

/* ------------------------------------------------------- valores medios -- */
const VALORES_MEDIOS = {
  age: 39, job: "management", marital: "married", education: "secondary", balance: 448,
  default: "no", housing: "yes", loan: "no",
  contact: "cellular", month: "may", day: 16, campaign: 2,
  poutcome: "unknown", pdays: -1, previous: 0,
};

/* ====================================================================== */
/*  ARRANQUE                                                              */
/* ====================================================================== */
let INFORME = null, MODELO = null, VERIFICACION = null;

inicializarNavegacion();

(async function arrancar() {
  // El informe es ligero: se carga primero para pintar todo el sitio.
  try {
    INFORME = await (await fetch("report.json", { cache: "no-cache" })).json();
  } catch (e) {
    console.error("No se pudo cargar report.json", e);
    fallo("No se pudo cargar el informe de métricas (report.json).");
    return;
  }
  rellenarValores();
  pintarEquipo();
  pintarDiccionario();
  pintarParticiones();
  pintarConfiguraciones();
  pintarParametros();
  pintarVersiones();
  pintarImportancias();
  pintarMatriz();
  pintarGanancia();
  pintarCalibracion();
  pintarDeriva();
  pintarConclusiones();
  prepararFormulario();

  try {
    VERIFICACION = await (await fetch("verificacion.json", { cache: "no-cache" })).json();
  } catch { /* la verificación es opcional para que el sitio funcione */ }
  pintarControlFase5();

  // El modelo es el archivo grande: se carga al final y habilita el formulario.
  const texto = $("#cargando-texto");
  try {
    const mb = INFORME.fase5.modelo_json_mb;
    texto.textContent = `Cargando el modelo entrenado (${num(mb, 2)}${NBSP}MB)…`;
    MODELO = await (await fetch("model.json", { cache: "force-cache" })).json();
  } catch (e) {
    console.error("No se pudo cargar model.json", e);
    fallo("No se pudo cargar el modelo (model.json). Recargue la página para volver a intentarlo.");
    return;
  }
  $("#cargando").hidden = true;
  $("#experimento").hidden = false;
  pintarCasos();
  pintarMedidor();
  prepararArbol();
})();

function fallo(mensaje) {
  const c = $("#cargando");
  if (!c) return;
  c.classList.add("error");
  c.hidden = false;
  $("#cargando-texto").textContent = mensaje;
}

/* ====================================================================== */
/*  RELLENO DE CIFRAS                                                     */
/* ====================================================================== */
function rellenarValores() {
  $$("[data-val]").forEach((el) => {
    const v = ruta(INFORME, el.dataset.val);
    if (v === undefined || v === null) { console.warn("sin dato:", el.dataset.val); return; }
    el.textContent = formatear(v, el.dataset.fmt);
  });
  $$("[data-href]").forEach((el) => {
    const v = ruta(INFORME, el.dataset.href);
    if (v) el.href = v;
  });
  const onehot = Object.values(INFORME.fase2.nominales).reduce((a, b) => a + b, 0);
  $("#n-onehot").textContent = num(onehot, 0);
}

function pintarEquipo() {
  const lista = $("#equipo-lista"), pie = $("#pie-equipo");
  if (EQUIPO.length) {
    lista.innerHTML = EQUIPO.map((n) => `<li>${n}</li>`).join("");
    pie.textContent = "Equipo: " + EQUIPO.join(" · ");
  } else {
    lista.innerHTML = '<li class="pendiente">Añadir los nombres en EQUIPO, al inicio de app.js</li>';
    pie.textContent = "";
  }
}

/* ====================================================================== */
/*  TABLAS                                                                */
/* ====================================================================== */
function pintarDiccionario() {
  const cuerpo = $("#tabla-diccionario tbody");
  cuerpo.innerHTML = INFORME.fase1.diccionario.map((d) => {
    const excluida = d.uso.startsWith("Excluida");
    const objetivo = d.uso === "Objetivo";
    const clase = excluida ? "insignia-ex" : objetivo ? "insignia-no" : "insignia-si";
    const uso = excluida ? "Excluida" : objetivo ? "Objetivo" : "Entrada";
    const extra = excluida ? " (fuga de información)" : "";
    return `<tr${excluida ? ' class="fila-excluida"' : ""}>
      <td><code>${d.variable}</code></td>
      <td>${d.descripcion}</td>
      <td>${d.tipo}</td>
      <td><span class="insignia ${clase}">${uso}</span>${extra}</td>
    </tr>`;
  }).join("");
}

function pintarParticiones() {
  const cuerpo = $("#tabla-particiones tbody");
  cuerpo.innerHTML = INFORME.fase2.particiones.map((p) => `<tr>
      <td><strong>${p.nombre === "Validacion" ? "Validación" : p.nombre}</strong></td>
      <td class="num">${num(p.filas)}</td>
      <td class="num">${pct(p.porcentaje, 0)}</td>
      <td class="num">${num(p.aceptaciones)}</td>
      <td class="num">${pct(p.tasa, 2)}</td>
    </tr>`).join("");
}

function pintarConfiguraciones() {
  const cuerpo = $("#tabla-configs tbody");
  cuerpo.innerHTML = INFORME.fase3.configuraciones.map((c) => {
    const clases = [];
    if (c.elegida) clases.push("fila-elegida");
    if (!c.cumple_limite) clases.push("fila-excluida");
    const marca = c.elegida
      ? ' <span class="insignia insignia-si">Elegida</span>'
      : !c.cumple_limite ? ' <span class="insignia insignia-no">Excede el límite</span>' : "";
    return `<tr${clases.length ? ` class="${clases.join(" ")}"` : ""}>
      <td><strong>${c.nombre}</strong>${marca}</td>
      <td class="num">${num(c.n_estimators)}</td>
      <td class="num">${c.max_depth === null ? "Sin límite" : num(c.max_depth)}</td>
      <td class="num">${num(c.min_samples_leaf)}</td>
      <td class="num">${num(c.nodos)}</td>
      <td class="num">${num(c.mb, 2)}${NBSP}MB</td>
      <td class="num">${pct(c.cobertura_val, 2)}</td>
      <td class="num">${num(c.auc_val, 4)}</td>
    </tr>`;
  }).join("");

  const f3 = INFORME.fase3;
  const elegida = f3.configuraciones.find((c) => c.elegida);
  const fuera = f3.configuraciones.filter((c) => !c.cumple_limite);
  let texto = `Se eligió <strong>${elegida.nombre}</strong>: la mejor cobertura en validación ` +
              `(${pct(elegida.cobertura_val, 2)}) entre las configuraciones que caben en el límite de ` +
              `${num(f3.limite_mb, 0)}${NBSP}MB.`;
  if (fuera.length) {
    const c = fuera[0];
    texto += ` El <strong>${c.nombre}</strong> obtuvo una cobertura algo mayor ` +
             `(${pct(c.cobertura_val, 2)}), pero su archivo pesa ${num(c.mb, 2)}${NBSP}MB: ` +
             `más de tres veces el elegido, por una ganancia de apenas ` +
             `${num(c.cobertura_val - elegida.cobertura_val, 2)} puntos. Se descartó para que la ` +
             `página cargue rápido, que era un requisito fijado en la fase 1.`;
  }
  $("#nota-configs").innerHTML = texto;
}

function pintarParametros() {
  const p = INFORME.fase3.parametros;
  const filas = [
    ["Algoritmo", "RandomForestClassifier"],
    ["Cantidad de árboles", `n_estimators = ${p.n_estimators}`],
    ["Profundidad máxima", `max_depth = ${p.max_depth === null ? "None" : p.max_depth}`],
    ["Mínimo de registros por hoja", `min_samples_leaf = ${p.min_samples_leaf}`],
    ["Semilla aleatoria", `random_state = ${p.random_state}`],
    ["Umbral de prioridad alta", num(INFORME.fase3.umbral, 4)],
    ["Umbral de prioridad media", num(INFORME.fase3.umbral_medio, 4)],
  ];
  $("#parametros").innerHTML = filas.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
}

function pintarVersiones() {
  const g = INFORME.generado_con;
  const filas = [
    ["Python", g.python], ["scikit-learn", g.scikit_learn], ["pandas", g.pandas],
    ["numpy", g.numpy], ["joblib", g.joblib],
  ];
  if (VERIFICACION && VERIFICACION.node) filas.push(["Node.js (verificación)", VERIFICACION.node]);
  $("#versiones").innerHTML = filas.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
}

/* ====================================================================== */
/*  GRÁFICOS                                                              */
/* ====================================================================== */
function pintarImportancias() {
  const imps = INFORME.fase3.importancias;
  const max = Math.max(...imps.map((i) => i.importancia));
  $("#gr-importancias").innerHTML = `<div class="barras">` + imps.map((i) => `
    <div class="barra-fila">
      <div class="barra-nombre">${etiquetaVariable(i.variable)}</div>
      <div class="barra-pista"><div class="barra-valor-barra" style="width:${(i.importancia / max * 100).toFixed(1)}%"></div></div>
      <div class="barra-cifra">${pct(i.importancia, 1)}</div>
    </div>`).join("") + `</div>`;
}

function pintarMatriz() {
  const m = INFORME.fase4.matriz_confusion;
  const f4 = INFORME.fase4;
  const total = m.tn + m.fp + m.fn + m.tp;
  const p = (v) => pct(v / total * 100, 1);
  $("#gr-matriz").innerHTML = `
    <div class="matriz">
      <div class="matriz-esquina"></div>
      <div class="matriz-ct">El modelo dice<br>NO llamar</div>
      <div class="matriz-ct">El modelo dice<br>LLAMAR</div>

      <div class="matriz-rt">En realidad<br>NO contrató</div>
      <div class="matriz-celda mc-acierto">
        <b>${num(m.tn)}</b>
        <span>Acierto: llamada ahorrada<br>${p(m.tn)} del total</span>
      </div>
      <div class="matriz-celda mc-fallo">
        <b>${num(m.fp)}</b>
        <span>Llamada gastada sin resultado<br>${p(m.fp)} del total</span>
      </div>

      <div class="matriz-rt">En realidad<br>SÍ contrató</div>
      <div class="matriz-celda mc-fallo">
        <b>${num(m.fn)}</b>
        <span>Oportunidad perdida<br>${p(m.fn)} del total</span>
      </div>
      <div class="matriz-celda mc-acierto">
        <b>${num(m.tp)}</b>
        <span>Acierto: contratación conseguida<br>${p(m.tp)} del total</span>
      </div>
    </div>
    <p class="matriz-leyenda">
      Umbral aplicado: ${num(INFORME.fase3.umbral, 4)}, el que corresponde a llamar al
      ${pct(INFORME.fase1.criterio_exito.presupuesto * 100, 0)} de la lista.
    </p>`;
  $("#pie-matriz").innerHTML =
    `Las ${num(total)} llamadas del conjunto de prueba, repartidas según lo que el modelo ` +
    `recomendaba y lo que ocurrió en realidad. De las ${num(m.tp + m.fp)} llamadas que el modelo ` +
    `priorizaría, ${num(m.tp)} terminan en contratación (${pct(m.tp / (m.tp + m.fp) * 100, 1)}), ` +
    `frente al ${pct(f4.tasa_base_prueba, 1)} que daría llamar al azar.`;
}

/** Marco común para los gráficos SVG. */
function marco({ w, h, ml, mr, mt, mb }) {
  return {
    w, h, ml, mr, mt, mb,
    iw: w - ml - mr, ih: h - mt - mb,
    x: (t) => ml + t * (w - ml - mr),
    y: (t) => mt + (1 - t) * (h - mt - mb),
  };
}

function pintarGanancia() {
  const f4 = INFORME.fase4;
  const pres = INFORME.fase1.criterio_exito.presupuesto;
  const meta = INFORME.fase1.criterio_exito.meta_cobertura;
  const g = marco({ w: 460, h: 390, ml: 52, mr: 16, mt: 16, mb: 54 });

  const pts = f4.curva_ganancia.map((d) => `${g.x(d.x).toFixed(1)},${g.y(d.y).toFixed(1)}`).join(" ");
  const area = `${g.x(0)},${g.y(0)} ${pts} ${g.x(1)},${g.y(0)}`;

  const rejilla = [0, .25, .5, .75, 1].map((t) => `
    <line class="eje-rejilla" x1="${g.x(0)}" y1="${g.y(t)}" x2="${g.x(1)}" y2="${g.y(t)}"/>
    <text class="eje-texto" x="${g.ml - 9}" y="${g.y(t) + 4}" text-anchor="end">${pct(t * 100, 0)}</text>`).join("");
  const ejeX = [0, .25, .5, .75, 1].map((t) => `
    <text class="eje-texto" x="${g.x(t)}" y="${g.y(0) + 19}" text-anchor="middle">${pct(t * 100, 0)}</text>`).join("");

  const cob = f4.metrica_principal.valor / 100;
  $("#gr-ganancia").innerHTML = `
  <svg viewBox="0 0 ${g.w} ${g.h}" role="img"
       aria-label="Curva de ganancia acumulada: con el 20 % de la cartera el modelo captura el ${pct(cob * 100, 1)} de las aceptaciones.">
    ${rejilla}${ejeX}
    <polygon class="area-modelo" points="${area}"/>
    <line class="eje-linea" x1="${g.x(0)}" y1="${g.y(0)}" x2="${g.x(1)}" y2="${g.y(0)}"/>
    <line class="eje-linea" x1="${g.x(0)}" y1="${g.y(0)}" x2="${g.x(0)}" y2="${g.y(1)}"/>
    <line class="serie serie-azar" x1="${g.x(0)}" y1="${g.y(0)}" x2="${g.x(1)}" y2="${g.y(1)}"/>
    <polyline class="serie serie-modelo" points="${pts}"/>
    <line class="marca-linea" x1="${g.x(pres)}" y1="${g.y(0)}" x2="${g.x(pres)}" y2="${g.y(cob)}"/>
    <line class="marca-linea" x1="${g.x(0)}" y1="${g.y(cob)}" x2="${g.x(pres)}" y2="${g.y(cob)}"/>
    <circle class="marca-punto" cx="${g.x(pres)}" cy="${g.y(cob)}" r="5.5"/>
    <text class="marca-texto" x="${g.x(pres) + 13}" y="${g.y(cob) + 17}">${pct(cob * 100, 1)}</text>
    <text class="marca-texto" x="${g.x(pres) + 7}" y="${g.y(0) - 9}">presupuesto ${pct(pres * 100, 0)}</text>
    <text class="eje-titulo" x="${g.x(.5)}" y="${g.h - 6}" text-anchor="middle">Proporción de la cartera llamada, de mayor a menor probabilidad</text>
    <text class="eje-titulo" x="0" y="0" text-anchor="middle"
          transform="translate(13,${g.mt + g.ih / 2}) rotate(-90)">Aceptaciones capturadas</text>
    <text class="eje-texto" x="${g.x(.56)}" y="${g.y(.46)}" transform="rotate(-27 ${g.x(.56)} ${g.y(.46)})">llamar al azar</text>
    <line class="eje-rejilla" x1="${g.x(0)}" y1="${g.y(meta)}" x2="${g.x(1)}" y2="${g.y(meta)}" stroke="#a93c2c"/>
    <text class="eje-texto" x="${g.x(1)}" y="${g.y(meta) - 7}" text-anchor="end" fill="#a93c2c">meta: ${pct(meta * 100, 0)}</text>
  </svg>`;
}

function pintarCalibracion() {
  const f4 = INFORME.fase4;
  const cal = f4.calibracion;
  const tope = Math.max(...cal.map((c) => Math.max(c.estimado, c.observado)));
  const maxEje = Math.min(100, Math.ceil(tope / 10) * 10);
  const g = marco({ w: 460, h: 390, ml: 52, mr: 18, mt: 18, mb: 54 });
  const X = (v) => g.x(v / maxEje);
  const Y = (v) => g.y(v / maxEje);

  const ticks = [];
  for (let v = 0; v <= maxEje; v += 10) ticks.push(v);

  const rejilla = ticks.map((v) => `
    <line class="eje-rejilla" x1="${g.x(0)}" y1="${Y(v)}" x2="${g.x(1)}" y2="${Y(v)}"/>
    <text class="eje-texto" x="${g.ml - 9}" y="${Y(v) + 4}" text-anchor="end">${pct(v, 0)}</text>
    <text class="eje-texto" x="${X(v)}" y="${g.y(0) + 19}" text-anchor="middle">${pct(v, 0)}</text>`).join("");

  const linea = cal.map((c) => `${X(c.estimado).toFixed(1)},${Y(c.observado).toFixed(1)}`).join(" ");
  const puntos = cal.map((c) => `
    <circle class="marca-punto" cx="${X(c.estimado).toFixed(1)}" cy="${Y(c.observado).toFixed(1)}" r="5.5">
      <title>Grupo ${c.grupo}: ${num(c.n)} clientes, el modelo estimó ${pct(c.estimado, 2)} y contrató el ${pct(c.observado, 2)}</title>
    </circle>`).join("");

  const ultimo = cal[cal.length - 1];

  $("#gr-calibracion").innerHTML = `
  <svg viewBox="0 0 ${g.w} ${g.h}" role="img"
       aria-label="Gráfico de calibración: en los ${cal.length} grupos, la probabilidad estimada por el modelo sigue de cerca la proporción de clientes que realmente contrató; el error de calibración medio es de ${num(f4.ece, 2)} puntos.">
    ${rejilla}
    <line class="eje-linea" x1="${g.x(0)}" y1="${g.y(0)}" x2="${g.x(1)}" y2="${g.y(0)}"/>
    <line class="eje-linea" x1="${g.x(0)}" y1="${g.y(0)}" x2="${g.x(0)}" y2="${g.y(1)}"/>
    <line class="serie serie-diagonal" x1="${X(0)}" y1="${Y(0)}" x2="${X(maxEje)}" y2="${Y(maxEje)}"/>
    <text class="eje-texto" text-anchor="middle" x="${X(maxEje * .80)}" y="${Y(maxEje * .56)}"
          transform="rotate(-45 ${X(maxEje * .80)} ${Y(maxEje * .56)})">coincidencia exacta</text>
    <polyline class="serie serie-modelo" points="${linea}" stroke-width="1.8" opacity=".55"/>
    ${puntos}
    <text class="eje-titulo" x="${g.x(.5)}" y="${g.h - 6}" text-anchor="middle">Probabilidad estimada por el modelo</text>
    <text class="eje-titulo" x="0" y="0" text-anchor="middle"
          transform="translate(13,${g.mt + g.ih / 2}) rotate(-90)">Proporción que realmente contrató</text>
  </svg>`;

  $("#pie-calibracion").innerHTML =
    `Las ${num(f4.filas_prueba)} llamadas de prueba, ordenadas por la probabilidad que les dio el ` +
    `modelo y repartidas en ${cal.length} grupos del mismo tamaño (unos ${num(cal[0].n)} clientes ` +
    `cada uno). Cada punto compara la probabilidad media del grupo con la proporción que ` +
    `efectivamente contrató. La diagonal indica coincidencia exacta.`;

  $("#calibracion-lectura").innerHTML =
    `El <strong>error de calibración medio es de ${num(f4.ece, 2)} puntos</strong>: las ` +
    `probabilidades que muestra el formulario se corresponden de cerca con la realidad. ` +
    `El grupo más alto es el interesante para el banco: el modelo le estimó ` +
    `${pct(ultimo.estimado, 2)} y contrató el <strong>${pct(ultimo.observado, 2)}</strong>. ` +
    `Es decir, el modelo se queda corto justo donde se actúa, y la lista de llamadas rinde algo ` +
    `más de lo que promete.`;
}

function pintarDeriva() {
  const d = INFORME.fase1.deriva_mensual;
  const g = marco({ w: 880, h: 250, ml: 46, mr: 14, mt: 14, mb: 46 });
  const maxY = 60;
  const X = (i) => g.x(d.length < 2 ? .5 : i / (d.length - 1));
  const Y = (v) => g.y(Math.min(1, v / maxY));

  const pts = d.map((p, i) => `${X(i).toFixed(1)},${Y(p.tasa).toFixed(1)}`).join(" ");
  const area = `${X(0)},${g.y(0)} ${pts} ${X(d.length - 1)},${g.y(0)}`;

  const rejilla = [0, 20, 40, 60].map((v) => `
    <line class="eje-rejilla" x1="${g.x(0)}" y1="${Y(v)}" x2="${g.x(1)}" y2="${Y(v)}"/>
    <text class="eje-texto" x="${g.ml - 9}" y="${Y(v) + 4}" text-anchor="end">${pct(v, 0)}</text>`).join("");

  // una marca por cada mes de enero y en el primer punto
  const marcas = d.map((p, i) => ({ p, i }))
    .filter(({ p, i }) => i === 0 || p.periodo.endsWith("-01"))
    .map(({ p, i }) => `
      <line class="eje-linea" x1="${X(i)}" y1="${g.y(0)}" x2="${X(i)}" y2="${g.y(0) + 5}"/>
      <text class="eje-texto" x="${X(i)}" y="${g.y(0) + 19}" text-anchor="middle">${p.periodo.slice(0, 4)}</text>`).join("");

  const anios = INFORME.fase1.deriva_anual;

  $("#gr-deriva").innerHTML = `
  <svg viewBox="0 0 ${g.w} ${g.h}" role="img"
       aria-label="La tasa de aceptación sube del ${pct(anios[0].tasa, 1)} en 2008 al ${pct(anios[anios.length - 1].tasa, 1)} en 2010.">
    ${rejilla}
    <polygon points="${area}" fill="#b5790f" opacity=".1"/>
    <line class="eje-linea" x1="${g.x(0)}" y1="${g.y(0)}" x2="${g.x(1)}" y2="${g.y(0)}"/>
    <line class="eje-linea" x1="${g.x(0)}" y1="${g.y(0)}" x2="${g.x(0)}" y2="${g.y(1)}"/>
    <polyline class="serie serie-deriva" points="${pts}"/>
    ${d.map((p, i) => `<circle cx="${X(i).toFixed(1)}" cy="${Y(p.tasa).toFixed(1)}" r="2.6" fill="#b5790f"/>`).join("")}
    ${marcas}
    <text class="eje-titulo" x="0" y="0" text-anchor="middle"
          transform="translate(12,${g.mt + g.ih / 2}) rotate(-90)">Tasa de aceptación</text>
    <text class="eje-titulo" x="${g.x(.5)}" y="${g.h - 6}" text-anchor="middle">Mes de la campaña, de mayo de 2008 a noviembre de 2010</text>
  </svg>
  <div class="resumen-anual">` + anios.map((a) => `
    <div class="ra-celda">
      <b>${pct(a.tasa, 1)}</b>
      <span>media de ${a.anio} · ${num(a.filas)} llamadas</span>
    </div>`).join("") + `</div>`;
}

/* ====================================================================== */
/*  CONCLUSIONES DE LA FASE 4                                             */
/* ====================================================================== */
function pintarConclusiones() {
  const f4 = INFORME.fase4, f1 = INFORME.fase1;
  const meta = f1.criterio_exito.meta_cobertura * 100;
  const cumple = f4.cumple_criterio;

  const bm = $("#bc-modelo"), ba = $("#bc-azar");
  requestAnimationFrame(() => {
    bm.style.width = f4.metrica_principal.valor + "%";
    ba.style.width = f4.cobertura_azar + "%";
  });

  const fallo = $("#veredicto-fallo");
  fallo.classList.toggle("no-cumple", !cumple);
  fallo.innerHTML = cumple
    ? `Se cumple el criterio de éxito: ${pct(f4.metrica_principal.valor, 1)} de cobertura frente a la meta del ${pct(meta, 0)}.`
    : `No se cumple el criterio de éxito: ${pct(f4.metrica_principal.valor, 1)} de cobertura frente a la meta del ${pct(meta, 0)}.`;

  $("#conclusion-criterio").innerHTML =
    `Sobre las ${num(f4.filas_prueba)} llamadas reservadas, el modelo ordenó la cartera y las ` +
    `${num(f4.llamadas_presupuesto)} primeras (el ${pct(f1.criterio_exito.presupuesto * 100, 0)} del ` +
    `presupuesto) contenían <strong>${num(f4.aceptaciones_capturadas)} de las ` +
    `${num(f4.aceptaciones_prueba)} aceptaciones</strong>, es decir el ` +
    `${pct(f4.metrica_principal.valor, 1)}. La meta fijada antes de entrenar era el ${pct(meta, 0)}, ` +
    `así que <strong>el criterio ${cumple ? "se cumple" : "no se cumple"}</strong>.`;

  $("#conclusion-negocio").innerHTML =
    `Traducido al trabajo del equipo comercial: de cada 100 llamadas de la lista del modelo, cerca de ` +
    `<strong>${num(f4.precision_lista, 0)}</strong> terminan en contratación, frente a unas ` +
    `<strong>${num(f4.tasa_base_prueba, 0)}</strong> llamando al azar. El mismo presupuesto rinde ` +
    `${num(f4.mejora_veces, 2)} veces más.`;
}

function pintarControlFase5() {
  const el = $("#cc-fase5-texto");
  if (!VERIFICACION) {
    el.innerHTML =
      `La predicción de esta página se calcula con <code>modelo.js</code>, el mismo archivo que ` +
      `usa el verificador <code>ml/verify.mjs</code>. (No se pudo cargar ` +
      `<code>verificacion.json</code> para mostrar el resultado de la última comprobación.)`;
    return;
  }
  const v = VERIFICACION;
  el.innerHTML =
    `Se compararon las predicciones de JavaScript y de Python sobre las ` +
    `<strong>${num(v.filas_comparadas)} filas</strong> del conjunto de prueba: la diferencia máxima ` +
    `fue de <strong>${v.diferencia_maxima.toExponential(1).replace(".", ",")}</strong>, muy por debajo ` +
    `de la tolerancia de ${v.tolerancia.toExponential(0)}. También se verificó que los ` +
    `<strong>${v.bandas_distintas} casos precargados</strong> producen recomendaciones distintas y que, ` +
    `partiendo de los valores del formulario, se reproduce la probabilidad calculada en el ` +
    `entrenamiento. ` +
    (v.filas_crudas_comparadas
      ? `Se comprobó además la cadena completa de la caja de pegado: ` +
        `<strong>${num(v.filas_crudas_comparadas)} filas tomadas tal cual del CSV</strong> se leyeron, ` +
        `se codificaron y se predijeron con una diferencia máxima de ` +
        `${v.diferencia_maxima_crudas.toExponential(1).replace(".", ",")}; ` +
        (v.particiones_identificadas_mal === 0
          ? `en todas se identificó correctamente si el modelo las había usado para entrenar. `
          : `en ${num(v.particiones_identificadas_mal)} no se identificó bien la partición. `)
      : "") +
    `Cada predicción tarda ${num(v.ms_por_prediccion, 3)}${NBSP}ms en el navegador.`;
}

/* ====================================================================== */
/*  FORMULARIO Y PREDICCIÓN                                               */
/* ====================================================================== */
let CASO_ACTIVO = null;

/* --- indice de particiones: se descarga solo al pegar la primera fila --- */
let INDICE = null, INDICE_EN_CURSO = null;
function cargarIndice() {
  if (INDICE) return Promise.resolve(INDICE);
  if (!INDICE_EN_CURSO) {
    INDICE_EN_CURSO = fetch("filas.json", { cache: "force-cache" })
      .then((r) => { if (!r.ok) throw new Error("filas.json"); return r.json(); })
      .then((j) => (INDICE = {
        prueba: new Set(j.prueba),
        validacion: new Set(j.validacion),
        entrenamiento: new Set(j.entrenamiento),
      }));
  }
  return INDICE_EN_CURSO;
}

const MENSAJE_PARTICION = {
  prueba: { clase: "ok", texto:
    "Esta fila estaba en el <strong>conjunto de prueba</strong>: el modelo no la vio nunca, ni al " +
    "entrenar ni al elegir sus parámetros. Es el caso más honesto para juzgarlo." },
  validacion: { clase: "aviso", texto:
    "Esta fila estaba en el <strong>conjunto de validación</strong>: no se usó para entrenar, " +
    "pero sí para elegir la configuración del bosque y el umbral de decisión." },
  entrenamiento: { clase: "aviso", texto:
    "Esta fila estaba en el <strong>conjunto de entrenamiento</strong>: el modelo aprendió con " +
    "ella, así que acertar aquí es más fácil y no demuestra nada sobre clientes nuevos. Son el " +
    "70&nbsp;% del archivo, de modo que al elegir al azar lo más probable es que toque una de estas." },
  desconocida: { clase: "aviso", texto:
    "Esta combinación de valores <strong>no aparece en bank-full.csv</strong>: es un caso " +
    "inventado o modificado. El modelo responde igual, pero no hay resultado real con el que " +
    "compararlo." },
};

async function leerFilaPegada() {
  const caja = $("#pegar-entrada"), estado = $("#pegar-estado");
  estado.hidden = false;
  estado.className = "pegar-estado";

  let f;
  try {
    f = parsearFilaCsv(MODELO, caja.value);
  } catch (e) {
    estado.className = "pegar-estado error";
    estado.textContent = e.message;
    caja.focus();
    return;
  }

  estado.textContent = "Buscando la fila en el archivo…";
  let particion = null;
  try {
    const idx = await cargarIndice();
    particion = "desconocida";
    for (const k of ["prueba", "validacion", "entrenamiento"]) {
      if (idx[k].has(f.huella)) { particion = k; break; }
    }
  } catch {
    particion = null;  // sin indice, el resto sigue funcionando
  }

  aplicarValores(f.valores);
  $$(".caso-boton").forEach((b) => b.classList.remove("activo"));
  CASO_ACTIVO = {
    origen: "pegado", etiqueta: "Fila del archivo", valores: f.valores,
    real: f.real, particion, duration: f.duration,
  };

  const m = particion ? MENSAJE_PARTICION[particion] : null;
  estado.className = "pegar-estado " + (m ? m.clase : "ok");
  estado.innerHTML =
    `<strong>Fila leída.</strong> Los ${Object.keys(f.valores).length} campos del formulario se ` +
    `rellenaron con sus valores. ` + (m ? m.texto + " " : "") +
    `La columna <code>duration</code> valía ${num(f.duration)}${NBSP}segundos y se ignoró. ` +
    (f.real
      ? `El resultado real de la fila (<strong>${f.real === "si" ? "sí contrató" : "no contrató"}</strong>) se compara más abajo.`
      : `La fila no traía la última columna, así que no hay resultado real con el que comparar.`);

  calcular();
  $("#resultado").scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function limpiarEstadoPegado() {
  const e = $("#pegar-estado");
  if (e) e.hidden = true;
}

function prepararFormulario() {
  const f = $("#formulario");

  // rellenar los desplegables con las categorías del propio modelo
  const nominales = {
    job: Object.keys(ETIQUETAS.job), marital: Object.keys(ETIQUETAS.marital),
    education: Object.keys(ETIQUETAS.education), contact: Object.keys(ETIQUETAS.contact),
    month: Object.keys(ETIQUETAS.month), poutcome: Object.keys(ETIQUETAS.poutcome),
    default: ["no", "yes"], housing: ["no", "yes"], loan: ["no", "yes"],
  };
  for (const [campo, cats] of Object.entries(nominales)) {
    const sel = f.elements[campo];
    if (!sel) continue;
    sel.innerHTML = cats.map((c) => `<option value="${c}">${ETIQUETAS[campo][c]}</option>`).join("");
  }

  aplicarValores(VALORES_MEDIOS);

  f.addEventListener("submit", (ev) => {
    ev.preventDefault();
    calcular();
  });
  f.addEventListener("reset", (ev) => {
    ev.preventDefault();
    CASO_ACTIVO = null;
    $$(".caso-boton").forEach((b) => b.classList.remove("activo"));
    aplicarValores(VALORES_MEDIOS);
    $("#resultado").hidden = true;
    $("#error-formulario").hidden = true;
    $("#pegar-entrada").value = "";
    limpiarEstadoPegado();
    $$(".invalido", f).forEach((e) => e.classList.remove("invalido"));
  });

  $("#pegar-boton").addEventListener("click", leerFilaPegada);
  $("#pegar-entrada").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); leerFilaPegada(); }
  });
  // editar cualquier campo convierte el caso precargado en un escenario hipotético
  f.addEventListener("input", () => {
    if (!CASO_ACTIVO) return;
    const v = leerFormulario();
    const igual = Object.entries(CASO_ACTIVO.valores)
      .every(([k, x]) => String(v[k]) === String(x));
    if (!igual) {
      CASO_ACTIVO = null;
      $$(".caso-boton").forEach((b) => b.classList.remove("activo"));
      $("#resultado-real").hidden = true;
      limpiarEstadoPegado();
    }
  });
}

function aplicarValores(valores) {
  const f = $("#formulario");
  for (const [k, v] of Object.entries(valores)) {
    const el = f.elements[k];
    if (el) el.value = v;
  }
}

function leerFormulario() {
  const f = $("#formulario"), v = {};
  for (const el of f.elements) if (el.name) v[el.name] = el.value;
  return v;
}

function pintarCasos() {
  const casos = INFORME.fase5.casos;
  const cont = $("#casos-botones");
  cont.innerHTML = casos.map((c, i) => `
    <button type="button" class="caso-boton" data-caso="${i}">
      <span class="caso-etiqueta">${c.etiqueta}</span>
      <span class="caso-prob banda-${c.banda}">${pct(c.probabilidad * 100, 1)}</span>
      <span class="caso-meta">${ETIQUETAS.job[c.valores.job]}, ${c.valores.age} años ·
        ${c.valores.poutcome === "unknown" ? "sin campaña anterior" : "campaña anterior: " + ETIQUETAS.poutcome[c.valores.poutcome].toLowerCase()}</span>
    </button>`).join("");

  cont.addEventListener("click", (ev) => {
    const b = ev.target.closest(".caso-boton");
    if (!b) return;
    const caso = casos[Number(b.dataset.caso)];
    $$(".caso-boton", cont).forEach((x) => x.classList.toggle("activo", x === b));
    aplicarValores(caso.valores);
    $("#pegar-entrada").value = "";
    limpiarEstadoPegado();
    CASO_ACTIVO = { ...caso, origen: "precargado" };
    calcular();
    $("#resultado").scrollIntoView({ block: "nearest", behavior: "smooth" });
  });
}

function pintarMedidor() {
  const u1 = INFORME.fase3.umbral_medio, u2 = INFORME.fase3.umbral;
  $("#mz-baja").style.width = (u1 * 100) + "%";
  $("#mz-media").style.width = ((u2 - u1) * 100) + "%";
  $("#mz-alta").style.width = ((1 - u2) * 100) + "%";
  $("#medidor-u1").textContent = pct(u1 * 100, 1);
  $("#medidor-u2").textContent = pct(u2 * 100, 1);
}

function calcular() {
  const f = $("#formulario");
  const err = $("#error-formulario");
  const valores = leerFormulario();

  // validación: rangos y campos vacíos
  $$(".invalido", f).forEach((e) => e.classList.remove("invalido"));
  const problemas = [];
  for (const el of f.elements) {
    if (!el.name) continue;
    if (el.value === "") { problemas.push(el); continue; }
    if (el.type === "number") {
      const n = Number(el.value);
      if (!Number.isFinite(n)) { problemas.push(el); continue; }
      if (el.min !== "" && n < Number(el.min)) problemas.push(el);
      else if (el.max !== "" && n > Number(el.max)) problemas.push(el);
    }
  }
  if (problemas.length) {
    problemas.forEach((el) => el.classList.add("invalido"));
    err.hidden = false;
    err.textContent = problemas.length === 1
      ? "Revise el campo marcado: falta un valor o está fuera del rango de los datos de entrenamiento."
      : `Revise los ${problemas.length} campos marcados: falta un valor o están fuera del rango de los datos de entrenamiento.`;
    problemas[0].focus();
    return;
  }
  // coherencia entre pdays y previous
  const pd = Number(valores.pdays), pv = Number(valores.previous);
  if (pd === -1 && pv > 0) {
    err.hidden = false;
    err.innerHTML = "Combinación imposible: si nunca fue contactado antes (<strong>días = −1</strong>), " +
                    "los contactos anteriores deben ser 0.";
    f.elements.previous.classList.add("invalido");
    return;
  }
  err.hidden = true;

  let p;
  try {
    p = predecirProb(MODELO, construirVector(MODELO, valores));
  } catch (e) {
    err.hidden = false;
    err.textContent = "No se pudo calcular la predicción: " + e.message;
    return;
  }
  mostrarResultado(p, valores);
}

function mostrarResultado(p, valores) {
  const r = recomendar(MODELO, p);
  $("#resultado").hidden = false;
  $("#r-prob").textContent = pct(p * 100, 1);
  $("#r-banda").textContent = r.etiqueta;
  $("#r-banda").className = "r-banda banda-" + r.banda;
  $("#r-accion").textContent = r.accion;
  $("#r-detalle").textContent = r.detalle;
  $("#medidor-aguja").style.left = `calc(${(Math.min(1, p) * 100).toFixed(2)}% - 1.5px)`;

  $("#r-razones").innerHTML = razones(valores, p).map((t) => `<li>${t}</li>`).join("");

  const real = $("#resultado-real");
  if (!CASO_ACTIVO || !CASO_ACTIVO.real) { real.hidden = true; return; }
  real.hidden = false;
  const contrato = CASO_ACTIVO.real === "si";
  const llamaria = r.banda === "alta";
  const acierto = contrato === llamaria;
  const errPuntos = Math.abs((contrato ? 1 : 0) - p) * 100;
  $("#comparacion").innerHTML = `
    <div class="comp-celda ${contrato ? "acierto" : ""}">
      <b>${contrato ? "Sí contrató" : "No contrató"}</b>
      <span>Resultado real registrado<br>equivale a ${contrato ? "100" : "0"}${NBSP}%</span>
    </div>
    <div class="comp-celda">
      <b>${pct(p * 100, 1)}</b>
      <span>Estimación del modelo</span>
    </div>
    <div class="comp-celda">
      <b>${num(errPuntos, 1)}</b>
      <span>Error de la estimación<br>en puntos porcentuales</span>
    </div>
    <div class="comp-celda ${acierto ? "acierto" : "fallo"}">
      <b>${llamaria ? "Llamar" : "No llamar"}</b>
      <span>Decisión que habría tomado<br>${acierto ? "fue un acierto" : "fue un fallo"}</span>
    </div>`;

  let nota;
  if (contrato && llamaria) {
    nota = `Acierto. El cliente estaba en el ${pct(INFORME.fase1.criterio_exito.presupuesto * 100, 0)} ` +
           `priorizado por el modelo y efectivamente contrató el depósito.`;
  } else if (!contrato && !llamaria) {
    nota = `Acierto. El modelo lo dejó fuera de la lista de llamadas y, en efecto, el cliente no ` +
           `contrató: esa llamada se habría destinado a otro cliente.`;
  } else if (contrato && !llamaria) {
    nota = `Fallo del tipo «oportunidad perdida»: el cliente sí contrató, pero el modelo no lo había ` +
           `priorizado. Es el error que cuenta la casilla de ${num(INFORME.fase4.matriz_confusion.fn)} ` +
           `casos en la matriz de confusión.`;
  } else {
    nota = `Fallo del tipo «llamada gastada»: el modelo lo priorizó y el cliente no contrató. Es el ` +
           `error que cuenta la casilla de ${num(INFORME.fase4.matriz_confusion.fp)} casos en la ` +
           `matriz de confusión.`;
  }
  let origen = "";
  if (CASO_ACTIVO.origen === "pegado") {
    const part = CASO_ACTIVO.particion;
    origen = ` Fila tomada directamente de bank-full.csv`;
    origen += (part && part !== "desconocida")
      ? `, del conjunto de ${part === "validacion" ? "validación" : part}.`
      : `.`;
    if (part === "entrenamiento") {
      origen += ` Conviene recordarlo al valorar el acierto: el modelo aprendió con esta fila.`;
    }
  } else if (CASO_ACTIVO.fecha) {
    origen = ` Registro de la fila ${num(CASO_ACTIVO.fila_csv)} del archivo, ` +
             `correspondiente al ${fechaLarga(CASO_ACTIVO.fecha)}.`;
  }
  $("#r-real-nota").innerHTML = nota + origen +
    ` Si modifica cualquier valor del formulario, esta comparación desaparece: pasaría a ser un ` +
    `escenario hipotético sin un resultado real asociado.`;

  $("#r-error-nota").innerHTML =
    `<strong>Sobre el error de la estimación:</strong> es la distancia entre el resultado real ` +
    `—que equivale al ${contrato ? "100" : "0"}${NBSP}%— y el ${pct(p * 100, 1)} que estimó el ` +
    `modelo. En un modelo de regresión esa resta sería el error en la unidad que se predice; aquí ` +
    `la respuesta es sí o no, así que la diferencia se mide sobre la probabilidad. Para un solo ` +
    `cliente no significa que el modelo se equivocara: decir ${pct(p * 100, 1)} describe cuántos ` +
    `de cada 100 clientes con este perfil contratarían, no lo que hará este en concreto. ` +
    `Cobra sentido promediada: sobre las ${num(INFORME.fase4.filas_prueba)} filas de prueba el ` +
    `error medio es de <strong>${num(INFORME.fase4.mae_probabilidad, 2)} puntos</strong>. ` +
    `Lo que sí es un acierto o un fallo para el equipo comercial es la decisión de la última casilla.`;
}

/** Explica el resultado a partir de los valores introducidos. */
function razones(v, p) {
  const r = [];
  const imp = {};
  INFORME.fase3.importancias.forEach((i) => { imp[i.variable] = i.importancia; });
  const impPout = imp["poutcome=success"];

  if (v.poutcome === "success") {
    r.push(`El cliente <strong>ya contrató en una campaña anterior</strong>. Es la señal más fuerte ` +
           `del modelo: <code>poutcome = éxito</code> concentra por sí sola ` +
           `${impPout ? pct(impPout, 1) : "la mayor parte"} de la importancia.`);
  } else if (v.poutcome === "failure") {
    r.push(`La <strong>campaña anterior terminó sin contratación</strong>, lo que el modelo asocia a ` +
           `una probabilidad baja aunque el perfil sea bueno.`);
  } else if (v.poutcome === "unknown") {
    r.push(`No hay <strong>campaña anterior registrada</strong>, así que el modelo no dispone de ` +
           `historial de respuesta y se apoya solo en el perfil del cliente.`);
  } else {
    r.push(`El resultado de la campaña anterior está registrado como «otro», una categoría poco ` +
           `informativa para el modelo.`);
  }

  const pd = Number(v.pdays), pv = Number(v.previous);
  if (pd === -1) {
    r.push(`Nunca fue contactado antes (<code>pdays = −1</code>), el caso de ` +
           `${pct(36954 / INFORME.fase1.datos.filas * 100, 0)} de los registros del archivo.`);
  } else {
    const dias = pd === 1 ? "1 día" : `${num(pd)} días`;
    const prev = pv === 1 ? "1 contacto previo" : `${num(pv)} contactos previos`;
    r.push(`Último contacto hace <strong>${dias}</strong>. Acumula ${prev} a esta campaña.`);
  }

  const camp = Number(v.campaign);
  if (camp >= 6) {
    r.push(`Ya acumula <strong>${num(camp)} llamadas en esta campaña</strong> sin contratar. En los ` +
           `datos, la probabilidad cae con fuerza a partir de la cuarta o quinta llamada.`);
  } else if (camp === 1) {
    r.push(`Sería la <strong>primera llamada</strong> de esta campaña, el escenario con mejor ` +
           `respuesta en el histórico.`);
  }

  if (v.contact === "unknown") {
    r.push(`No se registró el <strong>medio de contacto</strong>. En los datos esa categoría ` +
           `corresponde a los registros más antiguos, con tasas de aceptación muy bajas.`);
  } else if (v.contact === "cellular") {
    r.push(`El contacto es por <strong>teléfono móvil</strong>, el canal con mejor respuesta del archivo.`);
  }

  const bal = Number(v.balance);
  if (bal >= 2000) {
    r.push(`Un saldo medio anual de <strong>${num(bal)}${NBSP}€</strong> está muy por encima de la ` +
           `mediana de la cartera (448${NBSP}€): hay liquidez disponible para un depósito.`);
  } else if (bal < 0) {
    r.push(`El <strong>saldo medio anual es negativo</strong>, señal de descubierto y de poca ` +
           `capacidad de ahorro.`);
  }

  if (v.housing === "yes" && v.loan === "yes") {
    r.push(`Tiene <strong>hipoteca y préstamo personal</strong> al mismo tiempo: menos margen para ` +
           `inmovilizar dinero a plazo.`);
  } else if (v.housing === "yes") {
    r.push(`Tiene una <strong>hipoteca</strong> vigente, que en los datos acompaña a una menor ` +
           `contratación de depósitos.`);
  }

  if (v.month === "may") {
    r.push(`Mayo es el mes con <strong>más llamadas y peor tasa</strong> de aceptación del archivo.`);
  } else if (["mar", "sep", "oct", "dec"].includes(v.month)) {
    r.push(`${ETIQUETAS.month[v.month]} es uno de los meses de <strong>mejor respuesta</strong> en ` +
           `el histórico, aunque con muchas menos llamadas.`);
  }

  r.push(`El resultado es el promedio de los <strong>${INFORME.fase5.n_arboles} árboles</strong> del ` +
         `bosque: ${pct(p * 100, 1)}. El umbral de prioridad alta está en ` +
         `${pct(MODELO.umbral * 100, 1)}.`);

  return r.slice(0, 6);
}

/* ====================================================================== */
/*  NAVEGACIÓN                                                            */
/* ====================================================================== */
function inicializarNavegacion() {
  const boton = $("#nav-boton"), nav = $(".nav");
  boton.addEventListener("click", () => {
    const abierta = nav.classList.toggle("abierta");
    boton.setAttribute("aria-expanded", String(abierta));
  });
  nav.addEventListener("click", (ev) => {
    if (ev.target.tagName === "A") {
      nav.classList.remove("abierta");
      boton.setAttribute("aria-expanded", "false");
    }
  });

  const enlaces = $$(".nav a");
  const secciones = enlaces
    .map((a) => ({ a, sec: a.hash ? $(a.hash) : null }))
    .filter((x) => x.sec);

  const barraProgreso = $("#progreso");
  let pendiente = false;
  function alDesplazar() {
    if (pendiente) return;
    pendiente = true;
    requestAnimationFrame(() => {
      pendiente = false;
      const alto = document.documentElement.scrollHeight - window.innerHeight;
      barraProgreso.style.width = alto > 0 ? (window.scrollY / alto * 100) + "%" : "0%";
      const y = window.scrollY + 110;
      let activa = secciones[0];
      for (const s of secciones) if (s.sec.offsetTop <= y) activa = s;
      enlaces.forEach((a) => a.classList.toggle("activo", activa && a === activa.a));
    });
  }
  window.addEventListener("scroll", alDesplazar, { passive: true });
  window.addEventListener("resize", alDesplazar, { passive: true });
  alDesplazar();
}

/* =========================================================================
   El modelo entrenado, por dentro — un arbol del bosque (fase 3)
   ====================================================================== */
const PROF_ARBOL = 2;   // niveles de preguntas que se dibujan

/** Las primeras columnas del vector son numericas; el resto valen 0 o 1. */
function columnaBooleana(col) {
  return col >= MODELO.numericas.length;
}

function preguntaNodo(col, corte) {
  const etq = etiquetaVariable(MODELO.nombres[col]);
  return columnaBooleana(col) ? `¿${etq}?` : `¿${etq} ≤ ${num(corte, 1)}?`;
}

function nodosSubarbol(a, raiz) {
  let n = 0;
  const pila = [raiz];
  while (pila.length) {
    const i = pila.pop();
    n++;
    if (a.f[i] !== -1) pila.push(a.l[i], a.r[i]);
  }
  return n;
}

function statsArbol(a) {
  let hojas = 0;
  for (const x of a.f) if (x === -1) hojas++;
  let prof = 0;
  const pila = [[0, 0]];
  while (pila.length) {
    const [i, d] = pila.pop();
    if (d > prof) prof = d;
    if (a.f[i] !== -1) pila.push([a.l[i], d + 1], [a.r[i], d + 1]);
  }
  return { nodos: a.f.length, hojas, prof };
}

function ramasArbol(a, i, d, etiqueta, filas) {
  const sangria = `style="padding-left:${12 + d * 26}px"`;
  const chip = etiqueta
    ? `<span class="arbol-etq arbol-etq-${etiqueta === "Sí" ? "si" : "no"}">${etiqueta}</span>`
    : "";
  if (a.f[i] === -1) {
    const p = a.p[i] * 100;
    const banda = p >= MODELO.umbral * 100 ? "alta" : (p >= MODELO.umbral_medio * 100 ? "media" : "baja");
    filas.push(`<div class="arbol-fila arbol-hoja" ${sangria}>${chip}` +
      `<span class="arbol-pct arbol-${banda}">${pct(p, 1)}</span>` +
      `<span class="arbol-hoja-txt">de probabilidad</span></div>`);
    return;
  }
  if (d > PROF_ARBOL) {
    filas.push(`<div class="arbol-fila arbol-corte" ${sangria}>${chip}` +
      `<span>sigue ${num(nodosSubarbol(a, i))} nodos más</span></div>`);
    return;
  }
  filas.push(`<div class="arbol-fila" ${sangria}>${chip}` +
    `<span class="arbol-pregunta">${preguntaNodo(a.f[i], a.t[i])}</span></div>`);
  const bool = columnaBooleana(a.f[i]);
  ramasArbol(a, a.l[i], d + 1, bool ? "No" : "Sí", filas);
  ramasArbol(a, a.r[i], d + 1, bool ? "Sí" : "No", filas);
}

function pintarArbol(k) {
  const a = MODELO.arboles[k];
  const s = statsArbol(a);
  $("#arbol-datos").textContent =
    `${num(s.nodos)} nodos · ${num(s.hojas)} hojas · ${s.prof} niveles de profundidad`;
  const filas = [];
  ramasArbol(a, 0, 0, "", filas);
  $("#arbol-vista").innerHTML = filas.join("");
}

function prepararArbol() {
  const sel = $("#sel-arbol");
  const n = MODELO.arboles.length;
  sel.innerHTML = MODELO.arboles
    .map((_, i) => `<option value="${i}">árbol ${i + 1} de ${n}</option>`).join("");
  sel.addEventListener("change", () => pintarArbol(Number(sel.value)));
  $("#btn-arbol-azar").addEventListener("click", () => {
    sel.value = String(Math.floor(Math.random() * n));
    pintarArbol(Number(sel.value));
  });
  const total = MODELO.arboles.reduce((acc, t) => acc + t.f.length, 0);
  $("#arbol-nota").innerHTML =
    `Se dibujan los primeros niveles. El bosque completo suma <strong>${num(total)} nodos</strong> ` +
    `repartidos en ${num(n)} árboles, y por eso el archivo del modelo pesa ` +
    `${num(INFORME.fase5.modelo_json_mb, 2)}${NBSP}MB. El color de cada hoja es la banda de decisión ` +
    `que le corresponde en la fase 5: prioridad alta, prioridad media o no llamar.`;
  $("#arbol-mb").textContent = `${num(INFORME.fase5.modelo_json_mb, 2)}${NBSP}MB`;
  pintarArbol(0);
}
