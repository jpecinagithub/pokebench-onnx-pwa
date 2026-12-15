"use strict";

/* PokeBench-Ref en ONNX: inferencia 100 % local con ONNX Runtime Web (WASM). */

const MODEL_URL = "model/pokebench-ref.onnx";
const SCENARIOS_URL = "data/scenarios.json";

const els = {};
let session = null;
let data = null;
let current = 0;
let deferredInstall = null;
let runCount = 0;

function $(id) { return document.getElementById(id); }

function setStatus(text, isError) {
  els.runtimeStatus.textContent = text;
  els.runtimeStatus.classList.toggle("error", Boolean(isError));
}

function hpColor(pct) {
  if (pct > 50) return "var(--good)";
  if (pct > 20) return "var(--accent-2)";
  return "var(--bad)";
}

function renderScenario() {
  const s = data.scenarios[current];
  els.scenarioTitle.textContent = s.title;
  els.scenarioSubtitle.textContent = s.subtitle;
  els.scenarioExplanation.textContent = s.explanation;

  els.myName.textContent = s.myActive.name;
  els.myTypes.textContent = "Tipo: " + s.myActive.types.join(" / ");
  els.oppName.textContent = s.opponent.name;
  els.oppTypes.textContent = "Tipo: " + s.opponent.types.join(" / ");

  for (const [badge, mon] of [[els.myStatus, s.myActive], [els.oppStatus, s.opponent]]) {
    if (mon.status) { badge.textContent = mon.status; badge.hidden = false; }
    else { badge.hidden = true; }
  }

  els.myHpRange.value = Math.round(s.myActive.hp * 100);
  els.oppHpRange.value = Math.round(s.opponent.hp * 100);
  updateHpDisplay();

  document.querySelectorAll(".tab").forEach((tab, i) => {
    tab.setAttribute("aria-selected", i === current ? "true" : "false");
  });
}

function updateHpDisplay() {
  const my = Number(els.myHpRange.value);
  const opp = Number(els.oppHpRange.value);
  els.myHpOut.textContent = my + " %";
  els.oppHpOut.textContent = opp + " %";
  els.myHpBar.style.width = my + "%";
  els.myHpBar.style.background = hpColor(my);
  els.oppHpBar.style.width = opp + "%";
  els.oppHpBar.style.background = hpColor(opp);
  els.myHpText.textContent = "Vida: " + my + " %";
  els.oppHpText.textContent = "Vida: " + opp + " %";
}

async function runInference() {
  if (!session || !data) return;
  const s = data.scenarios[current];
  const features = Float32Array.from(s.features);
  // Experimento de sensibilidad: solo se tocan los índices de vida conocidos.
  features[s.featureIndices.myHp] = Number(els.myHpRange.value) / 100;
  features[s.featureIndices.oppHp] = Number(els.oppHpRange.value) / 100;
  const mask = Float32Array.from(s.actionMask);

  const feeds = {
    features: new ort.Tensor("float32", features, [1, features.length]),
    action_mask: new ort.Tensor("float32", mask, [1, mask.length]),
  };

  els.runBtn.disabled = true;
  const originalLabel = els.runBtn.textContent;
  els.runBtn.textContent = "Calculando…";
  els.runInfo.textContent = "Ejecutando la red en tu dispositivo…";
  try {
    const t0 = performance.now();
    const out = await session.run(feeds);
    const ms = performance.now() - t0;
    const probabilities = Array.from(out.probabilities.data);
    const value = Number(out.value.data[0]);
    renderDecision(s, probabilities, value, ms);
  } catch (err) {
    console.error(err);
    setStatus("Error al ejecutar el modelo: " + err.message, true);
  } finally {
    els.runBtn.disabled = false;
    els.runBtn.textContent = originalLabel;
  }
}

function renderDecision(scenario, probabilities, value, ms) {
  const winner = probabilities.indexOf(Math.max(...probabilities));
  const action = scenario.actions[winner];
  els.chosenAction.textContent = action.label;
  els.chosenWhy.textContent = action.explanation;
  els.valueOut.textContent = value.toFixed(3);
  els.valueHint.textContent = value > 0.15
    ? "(la red se ve en ventaja)"
    : value < -0.15
      ? "(la red se ve en desventaja)"
      : "(posición más o menos igualada)";
  els.factLatency.textContent = ms < 10 ? ms.toFixed(1) + " ms" : Math.round(ms) + " ms";
  const sum = probabilities.reduce((a, b) => a + b, 0);
  runCount += 1;
  els.runInfo.textContent =
    "✓ Inferencia nº " + runCount + " ejecutada en " + ms.toFixed(1) +
    " ms · las probabilidades suman " + (sum * 100).toFixed(1) +
    " %. Con la misma situación, la red siempre decide lo mismo: es determinista.";
  // Destello visible para que se note que el cálculo se ha repetido,
  // aunque el resultado sea idéntico.
  for (const el of [els.actions, els.runInfo]) {
    el.classList.remove("flash");
    void el.offsetWidth; // reinicia la animación
    el.classList.add("flash");
  }

  els.actions.innerHTML = "";
  scenario.actions.forEach((a, i) => {
    const li = document.createElement("li");
    li.className = "action " + a.kind + (i === winner ? " winner" : "") + (a.legal ? "" : " illegal");
    const pct = probabilities[i] * 100;
    li.innerHTML =
      '<span class="name"></span>' +
      '<span class="track"><span class="fill"></span></span>' +
      '<span class="pct"></span>';
    li.querySelector(".name").textContent = a.label;
    const detail = document.createElement("span");
    detail.className = "detail";
    detail.textContent = a.legal ? a.detail : a.detail + " · no disponible en esta situación";
    li.querySelector(".name").appendChild(detail);
    li.querySelector(".pct").textContent = pct < 0.1 && pct > 0 ? "<0,1 %" : pct.toFixed(1).replace(".", ",") + " %";
    els.actions.appendChild(li);
    requestAnimationFrame(() => {
      li.querySelector(".fill").style.width = Math.max(pct, pct > 0 ? 0.6 : 0) + "%";
    });
  });
}

async function init() {
  for (const id of [
    "runtimeStatus", "installBtn", "factModelSize", "factLatency", "scenarioTabs",
    "scenarioTitle", "scenarioSubtitle", "scenarioExplanation", "myName", "myTypes",
    "oppName", "oppTypes", "myHpBar", "oppHpBar", "myHpText", "oppHpText",
    "myStatus", "oppStatus", "myHpRange", "oppHpRange", "myHpOut", "oppHpOut",
    "resetHp", "chosenAction", "chosenWhy", "valueOut", "valueHint", "actions",
    "runBtn", "runInfo", "randomHpBtn",
  ]) els[id] = $(id);

  try {
    const res = await fetch(SCENARIOS_URL);
    if (!res.ok) throw new Error("No se pudieron cargar los escenarios (" + res.status + ")");
    data = await res.json();

    data.scenarios.forEach((s, i) => {
      const b = document.createElement("button");
      b.className = "tab";
      b.type = "button";
      b.setAttribute("role", "tab");
      b.textContent = s.tab;
      b.addEventListener("click", () => { current = i; renderScenario(); runInference(); });
      els.scenarioTabs.appendChild(b);
    });
    renderScenario();

    if (typeof ort === "undefined") throw new Error("ONNX Runtime Web no se cargó");
    ort.env.wasm.wasmPaths = new URL("vendor/", window.location.href).href;
    ort.env.wasm.numThreads = 1;
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    const kb = data.model.onnxBytes / 1024;
    els.factModelSize.textContent = kb.toFixed(0) + " KB";
    setStatus("Modelo ONNX listo: decide en tu dispositivo, sin servidor.");

    // Calentamiento (la primera ejecución incluye compilación WASM) y medición real.
    await runInference();
    await runInference();
  } catch (err) {
    console.error(err);
    setStatus("Algo falló al cargar: " + err.message, true);
    els.chosenAction.textContent = "No se pudo ejecutar el modelo";
    els.chosenWhy.textContent = "Revisa que la página se sirve por HTTP (no como archivo suelto) y recarga.";
  }

  function markLastUsed(btn) {
    for (const b of [els.runBtn, els.randomHpBtn]) {
      const used = b === btn;
      b.classList.toggle("last-used", used);
      b.setAttribute("aria-pressed", used ? "true" : "false");
    }
    els.runBtn.closest(".run-row").classList.add("has-last-used");
  }
  els.runBtn.addEventListener("click", () => { markLastUsed(els.runBtn); runInference(); });
  els.randomHpBtn.addEventListener("click", () => {
    markLastUsed(els.randomHpBtn);
    // Cambia la entrada (las dos vidas) para que se vea cómo reacciona la red:
    // con la misma entrada, el resultado es siempre idéntico.
    els.myHpRange.value = 5 + Math.floor(Math.random() * 96);
    els.oppHpRange.value = 5 + Math.floor(Math.random() * 96);
    updateHpDisplay();
    runInference();
  });
  let debounce = null;
  for (const range of [els.myHpRange, els.oppHpRange]) {
    range.addEventListener("input", () => {
      updateHpDisplay();
      clearTimeout(debounce);
      debounce = setTimeout(runInference, 180);
    });
  }
  els.resetHp.addEventListener("click", () => { renderScenario(); runInference(); });

  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    deferredInstall = e;
    els.installBtn.hidden = false;
  });
  els.installBtn.addEventListener("click", async () => {
    if (!deferredInstall) return;
    deferredInstall.prompt();
    await deferredInstall.userChoice;
    deferredInstall = null;
    els.installBtn.hidden = true;
  });

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("service-worker.js").catch((err) =>
      console.warn("Service worker no registrado:", err));
  }
}

document.addEventListener("DOMContentLoaded", init);
