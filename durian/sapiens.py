"""Sapiens-1B face parsing (19 classes) and whole-body keypoints (308 points, mostly on the face)."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

MEAN = torch.tensor([123.675, 116.28, 103.53])[:, None, None]
STD = torch.tensor([58.395, 57.12, 57.375])[:, None, None]
WIDTH, HEIGHT = 768, 1024  # input size of both networks

BLUE, GREEN, ORANGE = (51, 153, 255), (0, 255, 0), (255, 128, 0)
FINGERS = [ORANGE, (255, 153, 255), (102, 178, 255), (255, 51, 51), GREEN]
BONES = [
    (GREEN, [13, 11, 9]), (ORANGE, [14, 12, 10]),
    (BLUE, [9, 10]), (BLUE, [5, 9]), (BLUE, [6, 10]), (BLUE, [5, 6]),
    (GREEN, [5, 7]), (ORANGE, [6, 8]), (GREEN, [7, 62]), (ORANGE, [8, 41]),
    (BLUE, [1, 2]), (BLUE, [0, 1]), (BLUE, [0, 2]), (BLUE, [1, 3]), (BLUE, [2, 4]), (BLUE, [3, 5]), (BLUE, [4, 6]),
    (GREEN, [13, 15]), (GREEN, [13, 16]), (GREEN, [13, 17]),
    (ORANGE, [14, 18]), (ORANGE, [14, 19]), (ORANGE, [14, 20]),
    *((color, [wrist, *range(tip + 3, tip - 1, -1)])
      for wrist, first in ((62, 42), (41, 21)) for color, tip in zip(FINGERS, range(first, first + 20, 4))),
]
POINTS = [  # (end index, color) of consecutive keypoint groups
    (70, BLUE), (96, (255, 255, 255)), (120, (192, 64, 128)), (144, (64, 32, 192)), (161, (64, 192, 128)),
    (178, (64, 192, 32)), (188, (0, 192, 0)), (204, (192, 0, 0)), (220, (0, 192, 192)), (246, (200, 200, 0)),
    (272, (0, 200, 200)), (281, (128, 192, 64)), (290, (192, 32, 64)), (299, (192, 128, 64)), (308, (32, 192, 192)),
]


def normalize(image):
    return ((torch.from_numpy(image.copy()).permute(2, 0, 1).float() - MEAN) / STD)[None]


class Block(nn.Module):
    def __init__(self, dim, heads=24):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        q, k, v = rearrange(self.qkv(self.norm1(x)), "b n (three h c) -> three b h n c", three=3, h=self.heads)
        x = x + self.proj(rearrange(F.scaled_dot_product_attention(q, k, v), "b h n c -> b n (h c)"))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class FaceParser(nn.Module):
    def __init__(self, dim=1536, depth=40, head_dim=768, classes=19):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, 16, stride=16, padding=2)
        self.positions = nn.Parameter(torch.zeros(1, WIDTH * HEIGHT // 16 ** 2, dim))
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.deconvs, self.convs = nn.Sequential(), nn.Sequential()
        for i in range(3):
            self.deconvs += nn.Sequential(nn.ConvTranspose2d(head_dim if i else dim, head_dim, 4, 2, 1, bias=False),
                                          nn.InstanceNorm2d(head_dim), nn.SiLU())
            self.convs += nn.Sequential(nn.Conv2d(head_dim, head_dim, 1), nn.InstanceNorm2d(head_dim), nn.SiLU())
        self.classifier = nn.Conv2d(head_dim, classes, 1)

    def forward(self, x):
        x = self.patch(x)
        height = x.shape[2]
        x = rearrange(x, "b c h w -> b (h w) c") + self.positions
        for block in self.blocks:
            x = block(x)
        x = rearrange(self.norm(x), "b (h w) c -> b c h w", h=height)
        return self.classifier(self.convs(self.deconvs(x)))

    def labels(self, image):
        """Class index of every pixel of an RGB image."""
        # Durian was trained on masks made from BGR input, so the channels stay swapped here.
        x = normalize(cv2.resize(image, (WIDTH, HEIGHT))[..., ::-1]).to(self.positions)
        logits = F.interpolate(self(x).float(), image.shape[:2], mode="bilinear")
        return logits.argmax(1)[0].cpu().numpy()


class KeypointDetector:
    def __init__(self, path, device):
        self.network = torch.jit.load(path, map_location="cpu").eval()
        self.device = device

    def __call__(self, image, person):
        """Pixel positions (308, 2) and scores (308,) in an RGB image; `person` is a boolean mask."""
        ys, xs = np.nonzero(person)
        x0, y0, x1, y1 = (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else (0, 0, *image.shape[1::-1])
        center = np.array([x0 + x1, y0 + y1]) / 2
        width = 1.25 * max(x1 - x0, (y1 - y0) * WIDTH / HEIGHT)
        size = np.array([width, width * HEIGHT / WIDTH])

        scale = np.array([WIDTH - 1, HEIGHT - 1]) / size
        crop = cv2.warpAffine(image, np.column_stack([np.diag(scale), scale * (size / 2 - center)]).astype(np.float32),
                              (WIDTH, HEIGHT))
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"):
            heatmaps = self.network(normalize(crop).to(self.device))[0]
        points, scores = decode_heatmaps(heatmaps.float().cpu().numpy())
        return points * size + center - size / 2, scores


def decode_heatmaps(heatmaps):
    """Sub-pixel peaks (UDP, https://arxiv.org/abs/1911.07524) as fractions of the heatmap size, and their scores."""
    count, height, width = heatmaps.shape
    flat = heatmaps.reshape(count, -1)
    ys, xs = np.divmod(flat.argmax(1), width)
    scores = flat.max(1)

    logs = np.empty((count, height + 2, width + 2), np.float32)
    for log, heatmap, score in zip(logs, heatmaps, scores):
        blurred = cv2.GaussianBlur(heatmap, (11, 11), 0, borderType=cv2.BORDER_CONSTANT)
        log[:] = np.pad(np.log(np.clip(blurred * (score / blurred.max()), 1e-3, 50)), 1, mode="edge")

    at = lambda dx, dy: logs[np.arange(count), ys + 1 + dy, xs + 1 + dx]
    center, right, left, below, above = at(0, 0), at(1, 0), at(-1, 0), at(0, 1), at(0, -1)
    gradient = np.stack([right - left, below - above], axis=-1) / 2
    dxx, dyy = right - 2 * center + left, below - 2 * center + above
    dxy = (at(1, 1) - right - below + 2 * center - left - above + at(-1, -1)) / 2
    hessian = np.stack([dxx, dxy, dxy, dyy], axis=-1).reshape(-1, 2, 2) + np.finfo(np.float32).eps * np.eye(2)
    points = np.stack([xs, ys], axis=-1) - np.linalg.solve(hessian, gradient[..., None])[..., 0]
    return points / [width - 1, height - 1], scores


def draw_keypoints(points, scores, size, threshold=0.3, radius=7):
    """The pose image Durian was trained on: colored keypoints and bones on black."""
    image = np.zeros((size, size, 3), np.uint8)
    pixels = [tuple(int(v) for v in p) for p in points]
    inside = ((points > 0) & (points < size)).all(1) & (scores > threshold)
    for color, chain in BONES:
        for a, b in zip(chain, chain[1:]):
            if inside[a] and inside[b]:
                cv2.line(image, pixels[a], pixels[b], color, radius)
    start = 0
    for end, color in POINTS:
        for i in range(start, end):
            if scores[i] >= threshold:
                cv2.circle(image, pixels[i], radius, color, -1)
        start = end
    return image
