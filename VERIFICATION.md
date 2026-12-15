# Verificación PyTorch ↔ ONNX

- Checkpoint original: `PokeBench-Ref.pt` — 452.469 bytes
- Modelo exportado: `pokebench-ref.onnx` — 472.769 bytes
- Opset ONNX: 17 · Entradas `features` [1,351] y `action_mask` [1,9] (float32)
- Salidas: `logits` [1,9], `probabilities` [1,9] (softmax con máscara), `value` [1]
- Casos comparados: 48 (vectores cero/0,5/uno, aleatorios con semilla,
  binarios, con máscaras parciales y los escenarios de la PWA)
- Acción elegida idéntica: **48/48**
- Diferencia máxima en logits: **1.049e-05**
- Diferencia máxima en probabilidades: **1.431e-06**
- Diferencia máxima en value: **9.537e-07**

Las diferencias son del orden del error de redondeo de float32: la conversión
no cambia las decisiones del modelo.

| Caso | Δ logits | Δ probabilidades | Δ value | Misma acción |
| --- | ---: | ---: | ---: | :---: |
| vector cero | 4.77e-07 | 2.98e-08 | 1.79e-07 | sí |
| vector 0,5 | 9.54e-07 | 1.49e-08 | 2.98e-07 | sí |
| vector uno | 2.86e-06 | 2.98e-08 | 5.36e-07 | sí |
| aleatorio uniforme 1 | 2.38e-06 | 1.34e-07 | 5.96e-08 | sí |
| aleatorio uniforme 2 | 2.86e-06 | 2.38e-07 | 0.00e+00 | sí |
| aleatorio uniforme 3 | 2.32e-06 | 1.27e-07 | 4.17e-07 | sí |
| aleatorio uniforme 4 | 3.81e-06 | 5.96e-07 | 1.19e-07 | sí |
| aleatorio uniforme 5 | 3.49e-06 | 1.12e-08 | 5.66e-07 | sí |
| aleatorio uniforme 6 | 1.91e-06 | 9.60e-10 | 1.94e-07 | sí |
| aleatorio uniforme 7 | 2.38e-06 | 5.96e-08 | 2.38e-07 | sí |
| aleatorio uniforme 8 | 5.48e-06 | 4.17e-07 | 3.58e-07 | sí |
| aleatorio uniforme 9 | 5.72e-06 | 5.96e-08 | 3.28e-07 | sí |
| aleatorio uniforme 10 | 1.91e-06 | 7.45e-09 | 5.96e-08 | sí |
| aleatorio uniforme 11 | 3.22e-06 | 1.08e-07 | 6.56e-07 | sí |
| aleatorio uniforme 12 | 1.43e-06 | 2.98e-07 | 1.19e-07 | sí |
| aleatorio uniforme 13 | 2.86e-06 | 1.79e-07 | 8.94e-08 | sí |
| aleatorio uniforme 14 | 5.96e-06 | 1.19e-06 | 1.19e-07 | sí |
| aleatorio uniforme 15 | 2.86e-06 | 2.38e-07 | 0.00e+00 | sí |
| aleatorio uniforme 16 | 1.43e-06 | 1.79e-07 | 1.79e-07 | sí |
| aleatorio uniforme 17 | 6.68e-06 | 4.17e-07 | 2.38e-07 | sí |
| aleatorio uniforme 18 | 1.05e-05 | 1.43e-06 | 5.96e-08 | sí |
| aleatorio uniforme 19 | 2.15e-06 | 1.27e-07 | 4.17e-07 | sí |
| aleatorio uniforme 20 | 3.04e-06 | 2.38e-07 | 6.26e-07 | sí |
| aleatorio binario 1 | 2.15e-06 | 7.15e-07 | 1.19e-07 | sí |
| aleatorio binario 2 | 1.43e-06 | 1.19e-07 | 1.79e-07 | sí |
| aleatorio binario 3 | 1.91e-06 | 2.24e-07 | 2.98e-08 | sí |
| aleatorio binario 4 | 1.91e-06 | 2.38e-07 | 1.79e-07 | sí |
| aleatorio binario 5 | 1.94e-06 | 2.38e-07 | 5.36e-07 | sí |
| aleatorio binario 6 | 3.81e-06 | 5.07e-07 | 3.58e-07 | sí |
| aleatorio binario 7 | 1.91e-06 | 1.79e-07 | 8.64e-07 | sí |
| aleatorio binario 8 | 1.91e-06 | 5.96e-08 | 9.54e-07 | sí |
| aleatorio binario 9 | 3.81e-06 | 1.19e-07 | 1.79e-07 | sí |
| aleatorio binario 10 | 1.43e-06 | 1.04e-07 | 5.96e-08 | sí |
| aleatorio con máscara 1 | 2.15e-06 | 1.58e-08 | 1.79e-07 | sí |
| aleatorio con máscara 2 | 2.38e-06 | 5.22e-08 | 5.36e-07 | sí |
| aleatorio con máscara 3 | 5.48e-06 | 5.96e-08 | 1.79e-07 | sí |
| aleatorio con máscara 4 | 2.86e-06 | 5.96e-08 | 3.58e-07 | sí |
| aleatorio con máscara 5 | 2.86e-06 | 1.19e-07 | 5.36e-07 | sí |
| aleatorio con máscara 6 | 5.72e-06 | 3.58e-07 | 1.79e-07 | sí |
| aleatorio con máscara 7 | 1.91e-06 | 1.19e-07 | 0.00e+00 | sí |
| aleatorio con máscara 8 | 6.68e-06 | 1.19e-07 | 1.79e-07 | sí |
| aleatorio con máscara 9 | 5.84e-06 | 1.34e-07 | 8.34e-07 | sí |
| aleatorio con máscara 10 | 1.91e-06 | 1.34e-07 | 1.79e-07 | sí |
| escenario: Ventaja clara: fuego contra planta | 5.60e-06 | 4.17e-07 | 8.05e-07 | sí |
| escenario: Peligro de caer: tu Alakazam está a 28 % de vida | 2.98e-06 | 9.31e-09 | 2.38e-07 | sí |
| escenario: Rival dormido: turnos gratis, ¿cómo aprovecharlos? | 2.38e-06 | 2.38e-07 | 8.64e-07 | sí |
| escenario: ¿Cambiar o aguantar? Tu Rhydon teme al agua | 2.86e-06 | 4.84e-08 | 7.15e-07 | sí |
| escenario: Rival paralizado: ahora eres tú quien manda en velocidad | 9.54e-07 | 7.45e-09 | 2.38e-07 | sí |
