import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dist = path.join(root, "dist");

await rm(dist, { recursive: true, force: true });
await mkdir(dist, { recursive: true });

// Archivos estáticos de la PWA.
for (const item of [
  "index.html",
  "manifest.webmanifest",
  "service-worker.js",
  "assets",
  "data",
]) {
  await cp(path.join(root, item), path.join(dist, item), { recursive: true });
}

// El modelo y los iconos viajan en el repositorio como base64 (texto) y se
// materializan aquí como binarios para servirlos tal cual.
async function decodeBase64(source, destination) {
  const encoded = await readFile(path.join(root, source), "utf8");
  const bytes = Buffer.from(encoded.replace(/\s+/g, ""), "base64");
  await mkdir(path.dirname(path.join(dist, destination)), { recursive: true });
  await writeFile(path.join(dist, destination), bytes);
  return bytes.length;
}

const modelBytes = await decodeBase64(
  "model/pokebench-ref.onnx.b64",
  "model/pokebench-ref.onnx",
);
for (const icon of ["icon-192.png", "icon-512.png", "icon-maskable-512.png"]) {
  await decodeBase64(`icons/${icon}.b64`, `icons/${icon}`);
}

// ONNX Runtime Web desde la dependencia npm: solo los archivos que usa la app.
const ortDist = path.join(root, "node_modules", "onnxruntime-web", "dist");
await mkdir(path.join(dist, "vendor"), { recursive: true });
for (const file of [
  "ort.wasm.min.js",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
]) {
  await cp(path.join(ortDist, file), path.join(dist, "vendor", file));
}

console.log(`Build listo en dist/ · modelo ONNX: ${modelBytes} bytes`);
