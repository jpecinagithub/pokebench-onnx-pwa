#!/usr/bin/env python3
"""Exporta PokeBench-Ref.pt (PyTorch) a ONNX con interfaz pensada para navegador.

Uso:
    POKEBENCH_SRC=/ruta/a/PokeBench/src python tools/export_onnx.py \
        --checkpoint /ruta/a/PokeBench/models/PokeBench-Ref.pt \
        --out model/pokebench-ref.onnx

Interfaz del grafo ONNX:
    Entradas:
        features     float32 [1, 351]  vector del codificador v5 de PokeBench
        action_mask  float32 [1, 9]    1.0 = acción legal, 0.0 = ilegal
    Salidas:
        logits         float32 [1, 9]  puntuaciones crudas de la red
        probabilities  float32 [1, 9]  softmax tras aplicar la máscara (suman 1)
        value          float32 [1]     estimación del crítico (posición favorable si > 0)

No se copia código del repositorio de origen: se importa su cargador de
checkpoint desde la ruta indicada y se envuelve el modelo en un módulo propio.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch import nn


class BrowserWrapper(nn.Module):
    """Añade máscara de acciones + softmax alrededor del modelo original."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor, action_mask: torch.Tensor):
        logits, value = self.model(features)
        masked = logits + (1.0 - action_mask) * -1e9
        probabilities = torch.softmax(masked, dim=-1) * action_mask
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return logits, probabilities, value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    src = os.environ.get("POKEBENCH_SRC")
    if not src:
        parser.error("define POKEBENCH_SRC con la ruta a src/ del repo PokeBench clonado")
    sys.path.insert(0, src)

    from poke_harness.agents.nn_model import load_checkpoint  # noqa: E402

    # Sin esto, nn.MultiheadAttention usa el fastpath nativo
    # (aten::_native_multi_head_attention), que el exportador ONNX no soporta.
    torch.backends.mha.set_fastpath_enabled(False)

    model = load_checkpoint(args.checkpoint, device="cpu")
    model.eval()
    wrapper = BrowserWrapper(model).eval()

    dummy_features = torch.zeros(1, 351, dtype=torch.float32)
    dummy_mask = torch.ones(1, 9, dtype=torch.float32)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_features, dummy_mask),
            str(out_path),
            input_names=["features", "action_mask"],
            output_names=["logits", "probabilities", "value"],
            opset_version=args.opset,
            dynamo=False,
            do_constant_folding=True,
        )

    import onnx

    graph = onnx.load(str(out_path))
    onnx.checker.check_model(graph)
    params = sum(p.numel() for p in model.parameters())
    print(f"checkpoint: {args.checkpoint} ({Path(args.checkpoint).stat().st_size} bytes)")
    print(f"onnx:       {out_path} ({out_path.stat().st_size} bytes)")
    print(f"parámetros: {params}  opset: {args.opset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
