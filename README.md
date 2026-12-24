<div align="center">

# Durian: Dual Reference Image-Guided Portrait Animation with Attribute Transfer

<a href="https://arxiv.org/abs/2509.04434"><img src='https://img.shields.io/badge/arXiv-2509.04434-b31b1b.svg?style=for-the-badge' alt='arXiv'></a>
<a href="https://arxiv.org/pdf/2509.04434.pdf"><img src='https://img.shields.io/badge/Paper-PDF-green?style=for-the-badge' alt='Paper PDF'></a>
<a href="https://hyunsoocha.github.io/durian/"><img src='https://img.shields.io/badge/Project-Page-blue?style=for-the-badge' alt='Project Page'></a>
<a href="https://openreview.net/forum?id=tz5GRv9Vzu"><img src='https://img.shields.io/badge/OpenReview-Forum-8c1b13?style=for-the-badge' alt='OpenReview'></a>
<a href="https://huggingface.co/HyunsooCha/Durian"><img src='https://img.shields.io/badge/Hugging%20Face-Model-yellow?style=for-the-badge' alt='Model'></a>
<a href="https://huggingface.co/spaces/HyunsooCha/Durian"><img src='https://img.shields.io/badge/Hugging%20Face-Demo-yellow?style=for-the-badge' alt='Demo'></a>

### ICLR 2026

[Hyunsoo Cha](https://hyunsoocha.github.io/) &nbsp;&nbsp; [Byungjun Kim](https://bjkim95.github.io/) &nbsp;&nbsp; [Hanbyul Joo](https://jhugestar.github.io/)

Seoul National University

<br>

https://github.com/user-attachments/assets/26a8e05b-060c-46d6-a7ca-c7e1287eda55

</div>

---

## News

- **[2026.12]** The inference code, the [weights](https://huggingface.co/HyunsooCha/Durian) and a [demo](https://huggingface.co/spaces/HyunsooCha/Durian) are released.
- **[2026.04]** [arXiv preprint](https://arxiv.org/abs/2509.04434) and [project page](https://hyunsoocha.github.io/durian/) are released.
- **[2026.01]** Paper accepted to **ICLR 2026**!

## TODO

- [x] Release project page
- [x] Release arXiv paper
- [x] Release inference code & pretrained weights

## Installation

You need about 35 GB of free disk space. An NVIDIA GPU with 16 GB of memory is recommended.

```bash
git clone https://github.com/snuvclab/durian.git
cd durian
./install.sh        # Linux, macOS, WSL
.\install.ps1       # Windows PowerShell
```

The script installs [uv](https://docs.astral.sh/uv/) if it is missing, Python 3.12, the locked packages and all pretrained models. It changes nothing in your system Python, and you can run it again at any time.

## Usage

```bash
uv run infer.py \
    --portrait examples/hair_beard_eyeglasses/portrait.jpg \
    --hair examples/hair_beard_eyeglasses/hair.jpg \
    --beard examples/hair_beard_eyeglasses/beard.jpg \
    --eyeglasses examples/hair_beard_eyeglasses/eyeglasses.jpg \
    --driving examples/driving.npz \
    --output output.mp4
```

Give one or more of `--hair`, `--hat`, `--beard` and `--eyeglasses`. `--driving` is a video of one face, or a motion file like [`examples/driving.npz`](examples/driving.npz), which holds only the LivePortrait keypoints of such a video. `uv run infer.py --help` lists all options.

For the web demo, run `uv run app.py`.

**Choosing photos.** Durian works at the framing it was trained on. Photos are cropped to their central square, so center the face, let it fill 35–50 % of the width, and keep the whole attribute (the top of a hat, for example) inside the square.

### Samples

The people in these photos are AI-generated, with [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image).

| Portrait | Hair | Beard | Eyeglasses | Result |
|:---:|:---:|:---:|:---:|:---:|
| <img src="examples/hair_beard_eyeglasses/portrait.jpg" width="150"> | <img src="examples/hair_beard_eyeglasses/hair.jpg" width="150"> | <img src="examples/hair_beard_eyeglasses/beard.jpg" width="150"> | <img src="examples/hair_beard_eyeglasses/eyeglasses.jpg" width="150"> | <img src="examples/hair_beard_eyeglasses/result.webp" width="150"> |

| Portrait | Hat | Beard | Eyeglasses | Result |
|:---:|:---:|:---:|:---:|:---:|
| <img src="examples/hat_beard_eyeglasses/portrait.jpg" width="150"> | <img src="examples/hat_beard_eyeglasses/hat.jpg" width="150"> | <img src="examples/hat_beard_eyeglasses/beard.jpg" width="150"> | <img src="examples/hat_beard_eyeglasses/eyeglasses.jpg" width="150"> | <img src="examples/hat_beard_eyeglasses/result.webp" width="150"> |

## Code

| File | Content |
|---|---|
| [`infer.py`](infer.py), [`app.py`](app.py) | command line and web demo |
| [`durian/preprocess.py`](durian/preprocess.py) | attribute masks, masked portrait and pose images |
| [`durian/pipeline.py`](durian/pipeline.py) | Dual ReferenceNet features and video sampling |
| [`durian/unet.py`](durian/unet.py) | ReferenceNet, denoiser, motion modules and pose encoder |
| [`durian/identity.py`](durian/identity.py) | identity tokens from ArcFace and CLIP |
| [`durian/sapiens.py`](durian/sapiens.py) | face parsing and keypoints |
| [`durian/liveportrait.py`](durian/liveportrait.py) | reenactment of the portrait |
| [`durian/weights.py`](durian/weights.py) | model downloads |

To compose attributes on heads of different shapes, the paper enlarges the masked region of the portrait with SDXL and GAGAvatar estimates. This release instead aligns each attribute mask to the portrait with facial keypoints, which needs neither model. For a hat, it also hides the hair of the portrait above the brim.

## Abstract

We present **Durian**, the first method for generating portrait animation videos with cross-identity attribute transfer from one or more reference images to a target portrait. Training such models typically requires attribute pairs of the same individual, which are rarely available at scale. To address this challenge, we propose a self-reconstruction formulation that leverages ordinary portrait videos to learn attribute transfer without explicit paired data. Two frames from the same video act as a pseudo pair: one serves as an attribute reference and the other as an identity reference. To enable this self-reconstruction training, we introduce a **Dual ReferenceNet** that processes the two references separately and then fuses their features via spatial attention within a diffusion model. To make sure each reference functions as a specialized stream for either identity or attribute information, we apply complementary masking to the reference images. Together, these two components guide the model to reconstruct the original video, naturally learning cross-identity attribute transfer. To bridge the gap between self-reconstruction training and cross-identity inference, we introduce a mask expansion strategy and augmentation schemes, enabling robust transfer of attributes with varying spatial extent and misalignment. Durian achieves state-of-the-art performance on portrait animation with attribute transfer. Moreover, its dual reference design uniquely supports multi-attribute composition and smooth attribute interpolation within a single generation pass, enabling highly flexible and controllable synthesis.

## Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{cha2026durian,
  title     = {Durian: Dual Reference Image-Guided Portrait Animation with Attribute Transfer},
  author    = {Cha, Hyunsoo and Kim, Byungjun and Joo, Hanbyul},
  booktitle = {Proceedings of the International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```

## Acknowledgements

This work was conducted at [SNU VCLab](https://jhugestar.github.io/).

The code builds on [Diffusers](https://github.com/huggingface/diffusers), [AnimateDiff](https://github.com/guoyww/AnimateDiff), [MagicAnimate](https://github.com/magic-research/magic-animate), [Champ](https://github.com/fudan-generative-vision/champ), [Paint-by-Example](https://github.com/Fantasy-Studio/Paint-by-Example), [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter), [Sapiens](https://github.com/facebookresearch/sapiens), [LivePortrait](https://github.com/KlingTeam/LivePortrait), [InsightFace](https://github.com/deepinsight/insightface) and [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting).

## License

Durian is for academic, non-commercial use only, under the [Academic Research License 1.0](LICENSE).

- Commercial use is not allowed. This includes products, services, paid work and internal use by a company.
- Do not alter or animate an image of a real person without the consent of that person.
- State that a result is generated by AI when you share it.

Some code and weights come from other projects with their own licenses. [NOTICE](NOTICE) lists them.
