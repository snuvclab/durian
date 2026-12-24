"""From a portrait, attribute photos and a driving video to the inputs of the video model."""
import tempfile
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from . import weights
from .liveportrait import reenact
from .sapiens import FaceParser, KeypointDetector, draw_keypoints

SIZE = 1024
ATTRIBUTES = {"hair": [13], "hat": [17, 18], "beard": [14], "eyeglasses": [16]}  # classes of the face parser
FACE_POINTS = np.r_[0:3, 70:308]  # nose, eyes and the dense facial keypoints


@dataclass
class Inputs:
    face: np.ndarray  # portrait with the attribute regions grayed out, (1024, 1024, 3)
    face_mask: np.ndarray  # True where the portrait is kept
    attributes: list  # (attribute on gray, its mask) for every attribute
    poses: list  # one drawn pose per frame
    fps: float


def square(image):
    side = min(image.size)
    left, top = image.width // 2 - side // 2, image.height // 2 - side // 2
    crop = image.convert("RGB").crop((left, top, left + side, top + side))
    return np.array(crop.resize((SIZE, SIZE), Image.LANCZOS))


def on_gray(image, mask):
    return np.where(mask[..., None], image, 127).astype(np.uint8)


def dilate(mask, name):
    size = 5 if name == "eyeglasses" else 30
    return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


class Preprocessor:
    def __init__(self, device):
        self.device = torch.device(device)
        dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        with torch.device("meta"):
            self.parser = FaceParser()
        self.parser.load_state_dict(load_file(weights.network("face_parser")), assign=True)
        self.parser.to(self.device, dtype).eval()
        self.detector = KeypointDetector(weights.keypoint_detector(), self.device)
        self.matting = torch.jit.load(weights.matting(), map_location="cpu").eval()

    def person(self, image, state=(None,) * 4):
        """Mask of the person, and the matting network's memory for the next video frame."""
        x = torch.from_numpy(image.copy()).to(self.device).permute(2, 0, 1)[None] / 255
        _, alpha, *state = self.matting(x, *state, downsample_ratio=512 / SIZE)
        return alpha[0, 0].cpu().numpy() > 0.5, state

    def align(self, mask, source, target):
        """Moves a mask between two heads with the similarity transform that fits their facial keypoints."""
        (p, p_scores), (q, q_scores) = source, target
        seen = FACE_POINTS[(p_scores[FACE_POINTS] > 0.3) & (q_scores[FACE_POINTS] > 0.3)]
        matrix, _ = cv2.estimateAffinePartial2D(p[seen].astype(np.float32), q[seen].astype(np.float32),
                                                ransacReprojThreshold=40)
        return cv2.warpAffine(mask.astype(np.uint8), matrix, (SIZE, SIZE), flags=cv2.INTER_NEAREST) > 0

    @torch.inference_mode()
    def __call__(self, portrait, attributes, driving, max_frames=None):
        """portrait: PIL image; attributes: {name in ATTRIBUTES: PIL image}; driving: video or .npz motion file."""
        # Here and not in __init__, because a ZeroGPU Space has no GPU when it loads TorchScript models.
        self.detector.network.to(self.device)
        self.matting.to(self.device)

        portrait = square(portrait)
        portrait_points = self.detector(portrait, self.person(portrait)[0])
        portrait_labels = self.parser.labels(portrait)

        references, removed = [], np.zeros((SIZE, SIZE), bool)
        for name in (n for n in ATTRIBUTES if n in attributes):
            image = square(attributes[name])
            person, _ = self.person(image)
            mask = np.isin(self.parser.labels(image), ATTRIBUTES[name]) & person
            if not mask.any():
                raise ValueError(f"No {name} found in the {name} photo.")
            references.append((on_gray(image, mask), mask))
            # Remove the portrait's own attribute and make room for the new one.
            room = self.align(mask, self.detector(image, person), portrait_points)
            if name == "hat":  # also over the hair above the brim, which goes under the hat
                brim = np.flatnonzero(room.any(axis=1))[-1]
                room[:brim] |= np.isin(portrait_labels[:brim], ATTRIBUTES["hair"])
            removed |= dilate(np.isin(portrait_labels, ATTRIBUTES[name]) | room, name)

        poses, fps = self.poses(portrait, driving, max_frames)
        return Inputs(on_gray(portrait, ~removed), ~removed, references, poses, fps)

    def poses(self, portrait, driving, max_frames):
        with tempfile.TemporaryDirectory() as folder:
            Image.fromarray(portrait).save(f"{folder}/portrait.png")
            video = cv2.VideoCapture(reenact(f"{folder}/portrait.png", driving, folder, self.device, max_frames))
            poses, state = [], (None,) * 4
            while (frame := video.read()[1]) is not None:
                frame = frame[..., ::-1]
                person, state = self.person(frame, state)
                poses.append(draw_keypoints(*self.detector(frame, person), SIZE))
            fps = video.get(cv2.CAP_PROP_FPS)
            video.release()
        return poses, fps
