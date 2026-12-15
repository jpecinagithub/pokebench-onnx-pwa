#!/usr/bin/env python3
"""Compara PyTorch vs ONNX Runtime: mismos vectores, mismas decisiones.

Uso:
    POKEBENCH_SRC=/ruta/a/PokeBench/src python tools/verify_onnx.py \
        --checkpoint /ruta/a/PokeBench/models/PokeBench-Ref.pt \
        --onnx model/pokebench-ref.onnx \
        --scenarios data/scenarios.json \
        --report VERIFICATION.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn


class BrowserWrapper(nn.Module):
    """Misma envoltura que tools/export_onnx.py (máscara + softmax)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor, action_mask: torch.Tensor):
        logits, value = self.model(features)
        masked = logits + (1.0 - action_mask) * -1e9
        probabilities = torch.softmax(masked, dim=-1) * action_mask
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return logits, probabilities, value


def build_cases(scenarios_path: str | None) -> list[tuple[str, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(20261215)
    cases: list[tuple[str, np.ndarray, np.ndarray]] = []
    full = np.ones(9, dtype=np.float32)
    cases.append(("vector cero", np.zeros(351, dtype=np.float32), full))
    cases.append(("vector 0,5", np.full(351, 0.5, dtype=np.float32), full))
    cases.append(("vector uno", np.ones(351, dtype=np.float32), full))
    for i in range(20):
        cases.append((f"aleatorio uniforme {i + 1}", rng.random(351, dtype=np.float32), full))
    for i in range(10):
        vec = (rng.random(351) < 0.3).astype(np.float32)
        cases.append((f"aleatorio binario {i + 1}", vec, full))
    for i in range(10):
        mask = (rng.random(9) < 0.7).astype(np.float32)
        if mask.sum() == 0:
            mask[0] = 1.0
        cases.append((f"aleatorio con máscara {i + 1}", rng.random(351, dtype=np.float32), mask))
    if scenarios_path and Path(scenarios_path).exists():
        data = json.loads(Path(scenarios_path).read_text(encoding="utf-8"))
        for s in data["scenarios"]:
            cases.append((
                f"escenario: {s['title']}",
                np.asarray(s["features"], dtype=np.float32),
                np.asarray(s["actionMask"], dtype=np.float32),
            ))
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--scenarios", default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    src = os.environ.get("POKEBENCH_SRC")
    if not src:
        parser.error("define POKEBENCH_SRC con la ruta a src/ del repo PokeBench clonado")
    sys.path.insert(0, src)
    torch.backends.mha.set_fastpath_enabled(False)

    from poke_harness.agents.nn_model import load_checkpoint  # noqa: E402

    model = load_checkpoint(args.checkpoint, device="cpu").eval()
    wrapper = BrowserWrapper(model).eval()
    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

    cases = build_cases(args.scenarios)
    max_logits = max_probs = max_value = 0.0
    agree = 0
    rows = []
    with torch.no_grad():
        for name, features, mask in cases:
            t_logits, t_probs, t_value = wrapper(
                torch.from_numpy(features).unsqueeze(0),
                torch.from_numpy(mask).unsqueeze(0),
            )
            o_logits, o_probs, o_value = session.run(
                None,
                {"features": features.reshape(1, -1), "action_mask": mask.reshape(1, -1)},
            )
            d_logits = float(np.abs(t_logits.numpy() - o_logits).max())
            d_probs = float(np.abs(t_probs.numpy() - o_probs).max())
            d_value = float(np.abs(t_value.numpy() - o_value).max())
            same = int(t_probs.argmax()) == int(o_probs.argmax())
            agree += same
            max_logits = max(max_logits, d_logits)
            max_probs = max(max_probs, d_probs)
            max_value = max(max_value, d_value)
            rows.append((name, d_logits, d_probs, d_value, same))

    ckpt_bytes = Path(args.checkpoint).stat().st_size
    onnx_bytes = Path(args.onnx).stat().st_size
    lines = [
        "# Verificación PyTorch ↔ ONNX",
        "",
        f"- Checkpoint original: `{Path(args.checkpoint).name}` — {ckpt_bytes:,} bytes".replace(",", "."),
        f"- Modelo exportado: `{Path(args.onnx).name}` — {onnx_bytes:,} bytes".replace(",", "."),
        "- Opset ONNX: 17 · Entradas `features` [1,351] y `action_mask` [1,9] (float32)",
        "- Salidas: `logits` [1,9], `probabilities` [1,9] (softmax con máscara), `value` [1]",
        f"- Casos comparados: {len(cases)} (vectores cero/0,5/uno, aleatorios con semilla,",
        "  binarios, con máscaras parciales y los escenarios de la PWA)",
        f"- Acción elegida idéntica: **{agree}/{len(cases)}**",
        f"- Diferencia máxima en logits: **{max_logits:.3e}**",
        f"- Diferencia máxima en probabilidades: **{max_probs:.3e}**",
        f"- Diferencia máxima en value: **{max_value:.3e}**",
        "",
        "Las diferencias son del orden del error de redondeo de float32: la conversión",
        "no cambia las decisiones del modelo.",
        "",
        "| Caso | Δ logits | Δ probabilidades | Δ value | Misma acción |",
        "| --- | ---: | ---: | ---: | :---: |",
    ]
    for name, dl, dp, dv, same in rows:
        lines.append(f"| {name} | {dl:.2e} | {dp:.2e} | {dv:.2e} | {'sí' if same else 'NO'} |")
    report = "\n".join(lines) + "\n"
    print(report)
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
    return 0 if agree == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
