# PokeBench en ONNX · Laboratorio de decisiones

Una PWA educativa que ejecuta **en tu navegador** el modelo
[PokeBench-Ref](https://github.com/FabioBuron/PokeBench) —una red neuronal de
107.336 parámetros que juega a Pokémon Gen 1— convertido de PyTorch a **ONNX**.

ONNX es un formato estándar para guardar una red ya entrenada y ejecutarla fuera
del programa que la creó. Aquí el navegador carga el archivo `.onnx`
(472.769 bytes) y lo ejecuta con ONNX Runtime Web (WebAssembly): la decisión se
calcula en tu dispositivo, sin servidor y, tras la primera carga, sin conexión.

> **Estado: proyecto de aprendizaje.** El código vive en un repositorio
> público de GitHub y se despliega en Vercel desde `main`. Ver la advertencia
> de licencia más abajo.

## Probarlo en local

El repositorio guarda solo texto: el modelo y los iconos van en base64 y
ONNX Runtime Web llega como dependencia npm. El build materializa `dist/`:

```bash
cd pokebench-onnx-pwa
npm install
npm run build
python3 -m http.server 8765 --directory dist
# abre http://127.0.0.1:8765/
```

En el móvil, con el ordenador y el teléfono en la misma red:
`python3 -m http.server 8765 --bind 0.0.0.0 --directory dist` y abre `http://<IP-de-tu-PC>:8765/`.
(La instalación como PWA y el modo offline requieren HTTPS o `localhost`;
en red local por HTTP la página funciona, pero el navegador puede no ofrecer
instalarla.)

## Qué hace la página

- Cinco escenarios de combate preparados y explicados para quien no sabe jugar
  a Pokémon: ventaja de tipo, peligro de caer, rival dormido, decisión de
  cambio y rival paralizado.
- Cada escenario se convirtió a los **351 números** que la red espera usando el
  codificador de features original de PokeBench (`encode_battle_state`), así
  que el vector es del mismo tipo que los que la red vio al entrenar.
- La red devuelve la probabilidad de cada una de las **9 acciones**
  (4 movimientos + 5 cambios), la acción elegida, su estimación de la posición
  (`value`) y la latencia medida en tu navegador.
- Un experimento de sensibilidad permite tocar la vida de cada Pokémon
  (índices 14 y 44 del vector) y ver cómo reacciona la red. No es un
  simulador: el resto de la situación no se recalcula.

## Cómo se hizo la conversión

El checkpoint original es `models/PokeBench-Ref.pt` (452.469 bytes), un
`EntityTransformerNet` (d_model=64, 4 cabezas, 1 capa, SwiGLU, pooling por
atención, crítico privilegiado solo en entrenamiento). La exportación
(`tools/export_onnx.py`):

1. Carga el checkpoint con el cargador del propio repositorio.
2. Desactiva el *fastpath* nativo de `nn.MultiheadAttention`
   (`torch.backends.mha.set_fastpath_enabled(False)`), porque el operador
   `aten::_native_multi_head_attention` no se puede exportar a ONNX.
3. Envuelve el modelo en un módulo propio que añade la máscara de acciones
   legales y el softmax, para que el grafo entregue probabilidades listas.
4. Exporta con el exportador TorchScript a **opset 17**, compatible con
   ONNX Runtime Web actual.

### Interfaz del grafo ONNX

| Tensor | Tipo | Forma | Significado |
| --- | --- | --- | --- |
| `features` (entrada) | float32 | `[1, 351]` | Situación de combate codificada (v5) |
| `action_mask` (entrada) | float32 | `[1, 9]` | 1 = acción legal, 0 = ilegal |
| `logits` (salida) | float32 | `[1, 9]` | Puntuaciones crudas de la red |
| `probabilities` (salida) | float32 | `[1, 9]` | Softmax tras la máscara; suman 1 |
| `value` (salida) | float32 | `[1]` | Estimación del crítico (positivo = ventaja) |

### Verificación

`tools/verify_onnx.py` compara PyTorch contra ONNX Runtime con 48 vectores
(cero, 0,5, uno, aleatorios con semilla, binarios, con máscaras parciales y
los cinco escenarios). Resultado en [VERIFICATION.md](VERIFICATION.md):
**misma acción elegida en 48/48**, diferencia máxima de probabilidades
1,4 × 10⁻⁶ (error de redondeo float32). La conversión no cambia las
decisiones.

También se probó en un navegador real (Chrome headless): los cinco escenarios
producen las mismas decisiones que en Python, las probabilidades suman
100,0 %, la latencia tras el calentamiento es de unos pocos milisegundos y no
hay errores de consola.

### Regenerar modelo y escenarios

```bash
git clone https://github.com/FabioBuron/PokeBench /tmp/PokeBench
python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install onnx onnxruntime numpy poke-env pydantic

export POKEBENCH_SRC=/tmp/PokeBench/src
.venv/bin/python tools/export_onnx.py --checkpoint /tmp/PokeBench/models/PokeBench-Ref.pt --out model/pokebench-ref.onnx
.venv/bin/python tools/make_scenarios.py
.venv/bin/python tools/verify_onnx.py --checkpoint /tmp/PokeBench/models/PokeBench-Ref.pt \
    --onnx model/pokebench-ref.onnx --scenarios data/scenarios.json --report VERIFICATION.md
.venv/bin/python tools/make_icons.py   # iconos propios, sin arte oficial
```

## Estructura

```
index.html                  interfaz (español, para principiantes)
assets/styles.css           estilos
assets/app.js               carga el modelo y ejecuta la inferencia
manifest.webmanifest        manifiesto PWA
service-worker.js           caché offline (incluye modelo y runtime)
icons/*.png.b64             iconos generados (red neuronal abstracta), en base64
model/pokebench-ref.onnx.b64 el modelo convertido (472.769 bytes), en base64
data/scenarios.json         5 escenarios: vectores de 351 + metadatos
scripts/build.mjs           genera dist/ y copia ONNX Runtime Web 1.31.1 (MIT)
tools/                      exportar, generar escenarios, verificar, iconos
VERIFICATION.md             informe PyTorch ↔ ONNX
```

Nota sobre tamaños: el modelo pesa menos de medio mega, pero el motor que lo
ejecuta en el navegador (ONNX Runtime Web, WASM) pesa unos 14,9 MB vendorizado.
Es el precio de funcionar offline sin CDN; la primera carga lo descarga y el
service worker lo guarda en caché.

## Límites (lo que esto no es)

- **No es el juego completo.** Los escenarios están preparados de antemano.
  Para jugar partidas reales falta portar a JavaScript el codificador que
  traduce un combate de Pokémon Showdown a los 351 números (incluye cálculo
  de daño Gen 1, creencias bayesianas sobre movimientos no revelados e
  historial) y conectar el cliente con el servidor de Showdown.
- El experimento de vida solo toca dos índices del vector; no recalcula daño,
  velocidades ni probabilidades del rival.
- `value` es la estimación interna del crítico, no una probabilidad de ganar.

## Atribución y licencia ⚠️

- Modelo y codificador: **Fabio Burón Sancho**,
  [FabioBuron/PokeBench](https://github.com/FabioBuron/PokeBench).
  Este proyecto no copia su código fuente: importa su cargador/codificador
  desde un clon local para generar el `.onnx` y los vectores de escenario,
  que sí se incluyen aquí derivados de su modelo.
- **El repositorio de origen no declara ninguna licencia.** En GitHub, eso
  significa que por defecto todos los derechos están reservados: el código y
  el modelo se pueden ver, pero no reutilizar ni publicar derivados sin
  permiso. Antes de subir esto a GitHub o desplegarlo en Vercel conviene
  pedir permiso al autor o esperar a que añada una licencia (por ejemplo MIT
  o Apache-2.0).
- ONNX Runtime Web se incluye bajo licencia MIT (Microsoft).
- Sin afiliación con Nintendo, Game Freak ni The Pokémon Company. No se usa
  arte oficial; los iconos son un dibujo propio.

## Despliegue

Vercel despliega automáticamente desde `main`: instala dependencias,
ejecuta `npm run build` y sirve `dist/` (ver `vercel.json`). Como el repo
de origen no declara licencia, conviene contar con permiso del autor para
reutilizar su modelo, como se explica arriba.
