from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from .engine import torch2onnx


def torch2postmo(model: torch.nn.Module, image: torch.Tensor, file: Path, metadata: dict) -> str:
    """Quantize and compile a static YOLO model for the PostMo M50 IPU.

    Args:
        model (torch.nn.Module): Model prepared for export.
        image (torch.Tensor): RGB NCHW calibration image normalized to [0, 1].
        file (Path): Destination PMM file.
        metadata (dict): Ultralytics export metadata to embed in the model.

    Returns:
        (str): Path to the compiled PMM file.
    """
    import postmo_quant.api as pq
    import tcim

    args = metadata["args"]
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        onnx = torch2onnx(model, image, Path(tmp) / "model.onnx", opset=args["opset"] or 13)
        # An FP16 tensor port keeps preprocessing on the host and disables the hardware image resizer.
        config = pq.create_quant_config(pq.QuantScheme(quant_type="w8a8h1_sefp", input_ppc_config=["float16"]))
        quantized = str(Path(tmp) / "quant.onnx")
        pq.convert_onnx_to_pmonnx(
            onnx, [image.cpu()], pq.DeviceType.M50, quantized, quant_config=config, simplify=args["simplify"]
        )
        tcim.build_from_pmonnx(
            quantized, output_dir=tmp, work_dir=f"{tmp}/work", arch="m50", ncore=1, custom_msg=json.dumps(metadata)
        )
        return str((Path(tmp) / "model.hmm").replace(file))
