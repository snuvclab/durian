"""LivePortrait (https://github.com/KlingTeam/LivePortrait) is a repository, not a package: import it from its folder."""
import os
import pickle
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
import onnxruntime
import torch

from . import weights


class Session(onnxruntime.InferenceSession):
    """By default ONNX Runtime starts a thread for each core of the host, which stalls a container that has fewer."""

    def __init__(self, path, sess_options=None, **kwargs):
        options = sess_options or onnxruntime.SessionOptions()
        options.intra_op_num_threads = min(8, os.cpu_count())
        super().__init__(path, options, **kwargs)


onnxruntime.InferenceSession = Session
sys.path.append(str(weights.liveportrait()))

from src.config.argument_config import ArgumentConfig  # noqa: E402
from src.config.crop_config import CropConfig  # noqa: E402
from src.config.inference_config import InferenceConfig  # noqa: E402
from src.live_portrait_pipeline import LivePortraitPipeline  # noqa: E402
from src.utils.dependencies.insightface.app import FaceAnalysis  # noqa: E402

torch.backends.cudnn.benchmark = False  # LivePortrait turns it on, which makes the first run 45 s slower


def motion_template(path, folder, max_frames):
    """Rewrites a .npz motion file in LivePortrait's own format, a pickle."""
    with np.load(path) as file:
        data = {name: values[:max_frames] if values.ndim else values for name, values in file.items()}
    fps, eyes, lip = data.pop("fps"), data.pop("eyes"), data.pop("lip")
    template = {"n_frames": len(eyes), "output_fps": int(fps), "c_eyes_lst": list(eyes), "c_lip_lst": list(lip),
                "motion": [{name: values[i] for name, values in data.items()} for i in range(len(eyes))]}
    with open(f"{folder}/driving.pkl", "wb") as file:
        pickle.dump(template, file)
    return file.name


def trim_video(path, folder, max_frames):
    """Copies the first frames without loss. The fixed name keeps LivePortrait from unpickling a .pkl file."""
    length = ["-frames:v", str(max_frames)] if max_frames else []
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(path), *length,
                    "-an", "-c:v", "libx264", "-crf", "0", f"{folder}/driving.mp4"], check=True)
    return f"{folder}/driving.mp4"


def reenact(portrait, driving, folder, device, max_frames=None):
    """Animates the image file `portrait` with the motion of `driving`, a video or a .npz motion file.
    Returns the path of the video, which it writes to `folder`."""
    load = motion_template if str(driving).endswith(".npz") else trim_video
    driving = load(driving, folder, max_frames)
    args = ArgumentConfig(source=str(portrait), driving=driving, output_dir=str(folder), flag_relative_motion=False,
                          flag_force_cpu=device.type == "cpu")
    configs = [config(**{k: v for k, v in vars(args).items() if hasattr(config, k)})
               for config in (InferenceConfig, CropConfig)]
    video, _ = LivePortraitPipeline(*configs).execute(args)
    return video


class ArcFace:
    """Embedding of the largest face in an RGB image."""

    def __init__(self):
        self.app = FaceAnalysis("antelopev2", root=str(weights.arcface()), providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1)

    def __call__(self, image):
        faces = self.app.get(image[..., ::-1])
        if not faces:
            return None
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).embedding
