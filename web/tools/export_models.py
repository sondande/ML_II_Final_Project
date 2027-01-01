"""Write the ONNX files the browser runs, from the same weights the Python app loads.

    uv run python web/tools/export_models.py models/web web/assets.json

After a change, copy the new hashes into `BROWSER` in src/bmi/assets.py.

Weights are stored small and turned back into float32 when the model loads, so the arithmetic is the
same float arithmetic as in Python.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import onnx
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from onnx import TensorProto, helper, numpy_helper
from torchvision.models import resnet34

from bmi import assets, features

SMALLEST = 1024  # tensors below this many values stay as they are


def fp16(value: np.ndarray, name: str) -> tuple[list[onnx.TensorProto], onnx.NodeProto]:
    stored = numpy_helper.from_array(value.astype(np.float16), f"{name}_small")
    cast = helper.make_node("Cast", [stored.name], [name], to=TensorProto.FLOAT, name=f"{name}_cast")
    return [stored], cast


def int8(value: np.ndarray, name: str) -> tuple[list[onnx.TensorProto], onnx.NodeProto]:
    """One scale for each output channel, which for these layers is the first axis."""
    axes = tuple(range(1, value.ndim))
    scale = np.maximum(np.abs(value).max(axis=axes), 1e-12) / 127
    quantized = np.round(value / scale.reshape(-1, *[1] * len(axes))).astype(np.int8)
    stored = [
        numpy_helper.from_array(quantized, f"{name}_small"),
        numpy_helper.from_array(scale.astype(np.float32), f"{name}_scale"),
        numpy_helper.from_array(np.zeros(len(scale), np.int8), f"{name}_zero"),
    ]
    back = helper.make_node(
        "DequantizeLinear", [t.name for t in stored], [name], axis=0, name=f"{name}_dequantize"
    )
    return stored, back


def shrink(model: onnx.ModelProto, weights: str) -> onnx.ModelProto:
    convert = {"fp16": fp16, "int8": int8}[weights]
    kept, nodes = [], []
    for tensor in model.graph.initializer:
        value = numpy_helper.to_array(tensor)
        if value.dtype != np.float32 or value.size < SMALLEST:
            kept.append(tensor)
            continue
        stored, node = convert(value, tensor.name)
        kept += stored
        nodes.append(node)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    for i, node in enumerate(nodes):
        model.graph.node.insert(i, node)
    onnx.checker.check_model(model)
    return model


def export(net: torch.nn.Module, example: torch.Tensor, outputs: list[str], path: Path, weights: str) -> None:
    free = {0: "batch"} if example.shape[-1] != 12 else {0: "batch", 2: "height", 3: "width"}
    dynamic = {"input": free} | {name: dict(free) for name in outputs}
    buffer = io.BytesIO()
    torch.onnx.export(
        net.eval(),
        (example,),
        buffer,  # type: ignore[arg-type]  # it takes a file-like object too
        input_names=["input"],
        output_names=outputs,
        dynamic_axes=dynamic,
        opset_version=17,
        dynamo=False,
    )
    onnx.save(shrink(onnx.load_from_string(buffer.getvalue()), weights), path)


def manifest(folder: Path, page: Path) -> None:
    """Write the list of files the page loads, with their hashes. Paths are relative to the page."""
    files = {name: folder / Path(asset.filename).name for name, asset in assets.BROWSER.items()}
    files["landmarks"] = assets.MODELS / assets.LANDMARKS.filename
    files["regressor"] = assets.MODELS / assets.REGRESSOR.filename
    listed = {
        name: {
            "path": Path(os.path.relpath(path, page.parent)).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for name, path in files.items()
    }
    page.write_text(json.dumps(listed, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("page", type=Path, help="the assets.json to write")
    parser.add_argument("--weights", choices=("fp16", "int8"), default="fp16")
    args = parser.parse_args(argv)
    args.folder.mkdir(parents=True, exist_ok=True)

    assets.fetch_embedding()
    with assets.full_unpickling():
        mtcnn = MTCNN()
        embedding = InceptionResnetV1(pretrained="vggface2")
    fairface = resnet34(weights=None)
    fairface.fc = torch.nn.Linear(fairface.fc.in_features, features.FAIRFACE_OUTPUTS)
    state = torch.load(assets.FAIRFACE.verified(), map_location="cpu", weights_only=False)  # nosec B614
    fairface.load_state_dict(state)

    nets = [
        ("pnet", mtcnn.pnet, 12, ["offsets", "scores"]),
        ("rnet", mtcnn.rnet, 24, ["offsets", "scores"]),
        ("onet", mtcnn.onet, 48, ["offsets", "points", "scores"]),
        ("embedding", embedding, 160, ["embedding"]),
        ("fairface", fairface, 224, ["logits"]),
    ]
    for name, net, side, outputs in nets:
        export(net, torch.zeros(1, 3, side, side), outputs, args.folder / f"{name}.onnx", args.weights)
        print(f"{name}.onnx {(args.folder / f'{name}.onnx').stat().st_size / 1e6:.1f} MB")
    manifest(args.folder, args.page)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
