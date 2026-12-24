"""Web demo: `uv run app.py`. The same file runs as a Hugging Face Space with a GPU."""
import tempfile
from pathlib import Path

import gradio as gr
import spaces

from durian.pipeline import Durian
from durian.preprocess import ATTRIBUTES, Preprocessor
from infer import best_device, write_video

preprocess, durian = Preprocessor(best_device()), Durian(best_device())


def gpu_seconds(path, portrait, attributes, driving, max_frames, seed):
    """Time to reserve on a ZeroGPU Space, where 24 frames took 40 s."""
    return int(20 + 1.6 * max_frames)


@spaces.GPU(duration=gpu_seconds, size="xlarge")
def generate(path, portrait, attributes, driving, max_frames, seed):
    inputs = preprocess(portrait, attributes, driving, max_frames)
    write_video(path, durian(inputs, seed=seed), inputs.fps)


def animate(portrait, driving, consent, max_frames, seed, *photos):
    if not consent:
        raise gr.Error("Please confirm that you may use these photos.")
    if not portrait or not driving:
        raise gr.Error("Please give a portrait and a driving video.")
    attributes = {name: photo for name, photo in zip(ATTRIBUTES, photos) if photo}
    if not attributes:
        raise gr.Error("Please give at least one attribute photo.")
    with tempfile.TemporaryDirectory() as folder:
        generate(f"{folder}/durian.mp4", portrait, attributes, driving, int(max_frames), int(seed))
        yield f"{folder}/durian.mp4"  # Gradio copies the file, then the folder is deleted.


with gr.Blocks(title="Durian", delete_cache=(600, 600)) as demo:  # delete uploads and results after 10 minutes
    gr.Markdown("# Durian\nAnimate a portrait with the hair, eyeglasses, beard or hat of other photos. "
                "[Paper](https://arxiv.org/abs/2509.04434) · [Code](https://github.com/snuvclab/durian)")
    with gr.Row():
        with gr.Column():
            portrait = gr.Image(label="Portrait", type="pil")
            driving = gr.File(label="Driving video, or a .npz motion file", file_types=[".mp4", ".mov", ".npz"])
        with gr.Column():
            with gr.Row():
                photos = [gr.Image(label=f"Photo with {name}", type="pil", height=200) for name in ATTRIBUTES]
        with gr.Column():
            video = gr.Video(label="Result (AI-generated)")
            max_frames = gr.Slider(24, 72, 48, step=1, label="Most frames to generate")
            seed = gr.Number(42, label="Seed", precision=0)
            consent = gr.Checkbox(label="These are photos of me, or I have consent to use them.")
            run = gr.Button("Animate", variant="primary")
    inputs = [portrait, driving, consent, max_frames, seed, *photos]
    run.click(animate, inputs, video)

    def sample(folder):
        files = {path.stem: str(path) for path in Path("examples", folder).glob("*.jpg")}
        return [files["portrait"], "examples/driving.npz", *(files.get(name) for name in ATTRIBUTES)]

    gr.Examples([sample("hair_beard_eyeglasses"), sample("hat_beard_eyeglasses")], [portrait, driving, *photos])

if __name__ == "__main__":
    demo.launch()
