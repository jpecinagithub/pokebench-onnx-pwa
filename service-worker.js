"use strict";

/* Cache-first: tras la primera carga, la PWA (modelo incluido) funciona offline. */

const CACHE = "pokebench-onnx-v3";
const ASSETS = [
  ".",
  "index.html",
  "assets/styles.css",
  "assets/app.js",
  "manifest.webmanifest",
  "icons/icon-192.png",
  "icons/icon-512.png",
  "icons/icon-maskable-512.png",
  "data/scenarios.json",
  "model/pokebench-ref.onnx",
  "vendor/ort.wasm.min.js",
  "vendor/ort-wasm-simd-threaded.mjs",
  "vendor/ort-wasm-simd-threaded.wasm",
];

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // fetch + put en vez de cache.addAll: add() falla en Chrome con el WASM
    // grande servido por algunos servidores estáticos simples.
    for (const url of ASSETS) {
      try {
        const response = await fetch(url, { cache: "reload" });
        if (!response.ok) throw new Error(url + " -> " + response.status);
        const body = await response.arrayBuffer();
        await cache.put(url, new Response(body, {
          status: response.status,
          headers: response.headers,
        }));
      } catch (err) {
        console.warn("No se pudo cachear", url, err);
      }
    }
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  event.respondWith(
    caches.match(event.request, { ignoreSearch: true }).then((cached) => {
      if (cached) return cached;
      return fetch(event.request).then((response) => {
        if (response.ok && new URL(event.request.url).origin === self.location.origin) {
          const copy = response.clone();
          caches.open(CACHE).then((cache) => cache.put(event.request, copy));
        }
        return response;
      });
    })
  );
});
