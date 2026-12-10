"""Export and verify the frozen SASRec session encoder."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.models.sasrec import SASRec

ROOT = Path(__file__).resolve().parents[2]


def main():
    checkpoint = torch.load(ROOT / "checkpoints/ranker/sasrec_frozen.pt",
                            map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    model = SASRec(**config).eval()
    model.load_state_dict(checkpoint["model"])
    torch.backends.mha.set_fastpath_enabled(False)
    example = torch.zeros((1, config["max_length"]), dtype=torch.long)
    example[0, :2] = torch.tensor([1, 2])
    output = ROOT / "artifacts" / "sasrec.onnx"
    temporary = output.with_suffix(".tmp.onnx")
    with torch.no_grad():
        torch.onnx.export(model, (example,), temporary, input_names=["history"],
                          output_names=["session_vector"], opset_version=17, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(temporary), options, providers=["CPUExecutionProvider"])
        for length in (1, 2, config["max_length"]):
            history = torch.zeros_like(example)
            history[0, :length] = torch.arange(1, length + 1)
            actual = session.run(None, {"history": history.numpy()})[0]
            np.testing.assert_allclose(actual, model(history).numpy(), rtol=1e-4, atol=1e-5)
    del session
    temporary.replace(output)
    print(f"Verified frozen epoch {checkpoint['epoch']} export: {output}")


if __name__ == "__main__":
    main()
