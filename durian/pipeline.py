"""The Durian video model: a portrait, attribute references and poses in, video frames out."""
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDIMScheduler
from einops import rearrange
from PIL import Image
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import CLIPVisionModelWithProjection

from . import weights
from .identity import IdentityEncoder
from .liveportrait import ArcFace
from .unet import PoseEncoder, UNet

SIZE, LATENT_SIZE, LATENT_SCALE = 512, 64, 0.18215
WINDOW, OVERLAP = 24, 4  # frames denoised together, frames shared by neighbors
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]


def to_tensor(image, size, resample):
    """RGB array to a (1, 3, size, size) tensor in [0, 1]."""
    image = Image.fromarray(image).resize((size, size), resample)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)[None] / 255


def windows(frames):
    """Overlapping frame windows that wrap around the end of the video."""
    if frames <= WINDOW:
        return [list(range(frames))]
    return [[(start + i) % frames for i in range(WINDOW)] for start in range(0, frames, WINDOW - OVERLAP)]


class Durian:
    def __init__(self, device):
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self.denoiser = self.load("denoiser", UNet, 4, 4, motion=True)
        self.face_reference = self.load("face_reference", UNet, 5)
        self.attribute_reference = self.load("attribute_reference", UNet, 5)
        self.pose_encoder = self.load("pose_encoder", PoseEncoder)
        self.identity_encoder = self.load("identity_encoder", IdentityEncoder)
        self.vae = AutoencoderKL.from_pretrained(weights.VAE).to(self.device, self.dtype)
        self.clip = CLIPVisionModelWithProjection.from_pretrained(weights.CLIP).to(self.device, self.dtype)
        self.arcface = ArcFace()
        self.scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="linear", steps_offset=1,
                                       clip_sample=False, rescale_betas_zero_snr=True, timestep_spacing="trailing",
                                       prediction_type="v_prediction")

    def load(self, name, network, *args, **kwargs):
        with torch.device("meta"):
            model = network(*args, **kwargs)
        model.load_state_dict(load_file(weights.network(name)), assign=True)
        return model.to(self.device, self.dtype).eval()

    def embed(self, image):
        """CLIP token (1, 1, 768) of an image."""
        x = (to_tensor(image, 224, Image.BICUBIC) - CLIP_MEAN) / CLIP_STD
        return self.clip(x.to(self.device, self.dtype)).image_embeds[None]

    def record(self, reference_net, image, mask, context):
        """Self-attention inputs of a ReferenceNet for a masked image."""
        x = to_tensor(image, SIZE, Image.LANCZOS) * 2 - 1
        latent = self.vae.encode(x.to(self.device, self.dtype)).latent_dist.mean * LATENT_SCALE
        mask = F.interpolate(torch.from_numpy(mask).float()[None, None], (LATENT_SIZE, LATENT_SIZE), mode="bilinear",
                             antialias=True)
        return reference_net(torch.cat([latent, mask.to(latent)], dim=1), torch.tensor(0, device=self.device), context)

    @torch.inference_mode()
    def __call__(self, inputs, steps=20, guidance=3.5, seed=42):
        """inputs: durian.preprocess.Inputs. Returns uint8 frames (frames, 1024, 1024, 3)."""
        frames = len(inputs.poses)
        clip = self.embed(inputs.face)
        arcface = self.arcface(inputs.face)
        arcface = np.zeros(512, np.float32) if arcface is None else arcface
        identity = self.identity_encoder(torch.from_numpy(arcface)[None].to(self.device, self.dtype), clip)
        context = torch.cat([clip, identity], dim=1)

        records = [self.record(self.face_reference, inputs.face, inputs.face_mask, context)]
        records += [self.record(self.attribute_reference, image, mask, self.embed(image))
                    for image, mask in inputs.attributes]
        references = [torch.cat(layer, dim=1) for layer in zip(*records)]

        poses = torch.cat([self.pose_encoder(to_tensor(p, SIZE, Image.BICUBIC).to(self.device, self.dtype))
                           for p in inputs.poses])
        latents = torch.randn(1, 4, frames, LATENT_SIZE, LATENT_SIZE, device=self.device, dtype=self.dtype,
                              generator=torch.Generator(self.device).manual_seed(seed))
        latents = rearrange(latents, "1 c f h w -> f c h w")

        # Classifier-free guidance: the first half of each batch is unconditional.
        context = torch.cat([torch.zeros_like(context), context])
        self.scheduler.set_timesteps(steps, device=self.device)
        for t in tqdm(self.scheduler.timesteps, desc="Denoising"):
            total, count = torch.zeros_like(latents).repeat(2, 1, 1, 1, 1), torch.zeros_like(latents[:, :1, :1, :1])
            for window in windows(frames):
                prediction = self.denoiser(latents[window].repeat(2, 1, 1, 1), t, context, len(window),
                                           poses[window].repeat(2, 1, 1, 1), references)
                total[:, window] += rearrange(prediction, "(b f) c h w -> b f c h w", b=2)
                count[window] += 1
            uncond, cond = total / count
            latents = self.scheduler.step(uncond + guidance * (cond - uncond), t, latents).prev_sample

        return np.stack([self.decode(latent) for latent in tqdm(latents, desc="Decoding")])

    def decode(self, latent):
        image = self.vae.decode(latent[None] / LATENT_SCALE).sample
        image = F.interpolate((image.float() / 2 + 0.5).clamp(0, 1), scale_factor=2, mode="bilinear")
        return (image[0].permute(1, 2, 0) * 255).byte().cpu().numpy()
