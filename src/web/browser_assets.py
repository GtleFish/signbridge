"""Prepare browser MediaPipe assets and export the released Keras inference weights."""
import base64
import gzip
import hashlib
import io
import json
import struct
import tarfile
from shutil import copyfileobj
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
BROWSER_ASSETS = PROJECT / "assets" / "browser"
VISION_VERSION = "0.10.32"
VISION_URL = f"https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-{VISION_VERSION}.tgz"
VISION_SHA512 = "3tiAZnmKloYnRXYoO3dKltTUGnqeCwzC4lV03uY0vCsE+aveJTyEVQyZHOlQGQNsjK+gRHzkf9q08C99Qm2K0Q=="
VISION_FILES = (
    "vision_bundle.mjs",
    "wasm/vision_wasm_internal.js",
    "wasm/vision_wasm_internal.wasm",
    "wasm/vision_wasm_nosimd_internal.js",
    "wasm/vision_wasm_nosimd_internal.wasm",
)


def prepare_browser_assets():
    from src.data.video_to_dataset import ensure_model

    ensure_model()
    vision_dir = BROWSER_ASSETS / "vision"
    if not all((vision_dir / name).is_file() for name in VISION_FILES):
        with urlopen(VISION_URL, timeout=60) as response:
            archive = response.read()
        if hashlib.sha512(archive).digest() != base64.b64decode(VISION_SHA512):
            raise ValueError("MediaPipe Web archive failed its integrity check.")
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
            for name in VISION_FILES:
                destination = vision_dir / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with package.extractfile(f"package/{name}") as entry:
                    temporary = destination.with_suffix(".tmp")
                    temporary.write_bytes(entry.read())
                    temporary.replace(destination)
    for name in VISION_FILES:
        if name.endswith(".wasm"):
            original = vision_dir / name
            compressed = original.with_suffix(".wasm.gz")
            if not compressed.is_file() or compressed.stat().st_mtime < original.stat().st_mtime:
                temporary = compressed.with_suffix(".tmp")
                with original.open("rb") as source, gzip.open(temporary, "wb") as target:
                    copyfileobj(source, target)
                temporary.replace(compressed)


@lru_cache(maxsize=1)
def export_browser_model(model_dir):
    with ZipFile(model_dir / "vsl_model.keras") as archive:
        config = json.loads(archive.read("config.json"))["config"]["layers"]
        weights = archive.read("model.weights.h5")
    labels = np.load(model_dir / "actions.npy", allow_pickle=False).tolist()
    meaningful = [layer for layer in config if layer["class_name"] not in ("InputLayer", "Dropout")]
    if [layer["class_name"] for layer in meaningful] != ["LSTM", "LSTM", "Dense", "Dense"]:
        raise ValueError("Browser inference requires two LSTM layers and two dense layers.")
    _, steps, features = config[0]["config"]["batch_shape"]
    if features != 252 or steps not in (16, 30):
        raise ValueError("Unsupported browser landmark window.")
    arrays, metadata = [], []
    with h5py.File(io.BytesIO(weights)) as saved:
        for index, (layer, name) in enumerate(zip(meaningful, ("lstm", "lstm_1", "dense", "dense_1"))):
            settings = layer["config"]
            units = settings["units"]
            if index < 2:
                if (settings["activation"] != "tanh" or settings["recurrent_activation"] != "sigmoid"
                        or settings["go_backwards"] or settings["stateful"]
                        or settings["return_sequences"] != (index == 0)):
                    raise ValueError("Unsupported browser LSTM options.")
                group = saved[f"layers/{name}/cell/vars"]
                kernel, recurrent, bias = (group[str(i)][:] for i in range(3))
                expected = ((features, 4 * units), (units, 4 * units), (4 * units,))
                if (kernel.shape, recurrent.shape, bias.shape) != expected:
                    raise ValueError("Invalid LSTM weights.")
                arrays.extend((kernel.T, recurrent.T, bias))
            else:
                if settings["activation"] != ("relu" if index == 2 else "softmax"):
                    raise ValueError("Unsupported browser dense activation.")
                group = saved[f"layers/{name}/vars"]
                kernel, bias = group["0"][:], group["1"][:]
                if (kernel.shape, bias.shape) != ((features, units), (units,)):
                    raise ValueError("Invalid dense weights.")
                arrays.extend((kernel.T, bias))
            metadata.append({"inputs": features, "units": units})
            features = units
    if features != len(labels):
        raise ValueError("Browser model and vocabulary dimensions differ.")
    header = json.dumps({"steps": steps, "layers": metadata, "labels": labels}, ensure_ascii=True).encode()
    header += b" " * (-len(header) % 4)
    return struct.pack("<I", len(header)) + header + b"".join(
        np.asarray(array, dtype="<f4").tobytes() for array in arrays
    )


if __name__ == "__main__":
    prepare_browser_assets()
