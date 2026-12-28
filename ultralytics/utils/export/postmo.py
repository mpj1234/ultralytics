from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from ultralytics.utils import LOGGER

from .engine import torch2onnx


def torch2postmo(
    model: torch.nn.Module, image: torch.Tensor, file: Path, metadata: dict, loader: torch.utils.data.DataLoader
) -> str:
    """Quantize and compile a static YOLO model for the PostMo M50 IPU.

    Args:
        model (torch.nn.Module): Model prepared for export.
        image (torch.Tensor): NCHW example input for ONNX tracing.
        file (Path): Destination PMM file.
        metadata (dict): Ultralytics export metadata to embed in the model.
        loader (torch.utils.data.DataLoader): RGB image batches for PostMo Quant.

    Returns:
        (str): Path to the compiled PMM file.
    """
    import postmo_quant.api as pq
    import tcim

    args = metadata["args"]
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        outputs = ["output0", "output1"] if metadata["task"] == "segment" else ["output0"]
        onnx = torch2onnx(model, image, Path(tmp) / "model.onnx", opset=args["opset"] or 13, output_names=outputs)
        # An FP16 tensor port keeps preprocessing on the host and disables the hardware image resizer.
        config = pq.create_quant_config(pq.QuantScheme(quant_type="w8a8h1_sefp", input_ppc_config=["float16"]))
        # Pass separate batches to PTQ. The M50 SEFP implementation uses the first batch for shape inference.
        batches = [[batch["img"].half().div_(255)] for batch in loader]
        graph = pq.to_frontend_graph(
            onnx,
            pq.FrontendType.ONNX,
            batches[0],
            quant_config=config,
            target_device=pq.DeviceType.M50,
            simplify=args["simplify"],
        )
        graph = pq.to_quant_graph(graph, "M50", config)
        LOGGER.info(f"PostMo M50: passing {len(batches)} RGB batches to W8A8 SEFP PTQ")
        pq.ptq_quantize(graph, batches, execution_devices="cuda" if torch.cuda.is_available() else "cpu")
        quantized = str(Path(tmp) / "quant.onnx")
        pq.convert_quanted_model_to_pmonnx(graph, batches[0], quantized, ["images"], outputs)
        tcim.build_from_pmonnx(
            quantized, output_dir=tmp, work_dir=f"{tmp}/work", arch="m50", ncore=1, custom_msg=json.dumps(metadata)
        )
        return str((Path(tmp) / "model.hmm").replace(file))
