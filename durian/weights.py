"""Pretrained models. `python -m durian.weights` downloads all of them (about 16 GB) ahead of the first run."""
import shutil
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

DURIAN = "HyunsooCha/Durian"
VAE = "stabilityai/sd-vae-ft-mse"
CLIP = "openai/clip-vit-large-patch14"
NETWORKS = ("denoiser", "face_reference", "attribute_reference", "pose_encoder", "identity_encoder", "face_parser")

FILES = Path(__file__).parents[1] / "weights"
LIVEPORTRAIT = FILES / "LivePortrait"
LIVEPORTRAIT_COMMIT = "9b294b3d0536135442ea73cb01e6cb3ca7029dd3"


def from_url(url, path):
    if not path.exists():
        print(f"Downloading {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url) as response, open(partial, "wb") as file:
            shutil.copyfileobj(response, file)
        partial.rename(path)
    return path


def network(name):
    return hf_hub_download(DURIAN, f"{name}.safetensors")


def keypoint_detector():
    return hf_hub_download("facebook/sapiens-pose-1b-torchscript",
                           "sapiens_1b_goliath_best_goliath_AP_639_torchscript.pt2")


def matting():
    return from_url("https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
                    "rvm_mobilenetv3_fp32.torchscript", FILES / "rvm_mobilenetv3_fp32.torchscript")


def liveportrait():
    """The LivePortrait code with its weights; returns the folder to import from."""
    if not (LIVEPORTRAIT / "src").exists():
        archive = from_url(f"https://github.com/KlingTeam/LivePortrait/archive/{LIVEPORTRAIT_COMMIT}.zip",
                           FILES / "LivePortrait.zip")
        with zipfile.ZipFile(archive) as z:
            z.extractall(FILES)
        archive.unlink()
        shutil.move(FILES / f"LivePortrait-{LIVEPORTRAIT_COMMIT}", LIVEPORTRAIT)
    snapshot_download("KlingTeam/LivePortrait", local_dir=LIVEPORTRAIT / "pretrained_weights",
                      allow_patterns=["insightface/*", "liveportrait/*"])
    return LIVEPORTRAIT


def arcface():
    """InsightFace's antelopev2 face detector and ArcFace; returns the root folder that InsightFace expects."""
    folder = FILES / "insightface" / "models" / "antelopev2"
    if not folder.exists():
        archive = from_url("https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip",
                           FILES / "antelopev2.zip")
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder.parent, [f"antelopev2/{n}.onnx" for n in ("scrfd_10g_bnkps", "glintr100")])
        archive.unlink()
    return folder.parents[1]


if __name__ == "__main__":
    for name in NETWORKS:
        network(name)
    snapshot_download(VAE, allow_patterns=["config.json", "*.safetensors"])
    snapshot_download(CLIP, allow_patterns=["config.json", "model.safetensors"])
    keypoint_detector()
    matting()
    liveportrait()
    arcface()
