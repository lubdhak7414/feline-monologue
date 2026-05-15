"""Gradio demo: prompt plus a Disdain slider in, cat monologue out.

Needs the demo extra: pip install -e ".[demo]"
"""

from __future__ import annotations

import argparse

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "gradio is required for the demo UI; install with: pip install -e \".[demo]\""
    ) from exc

import torch
from tokenizers import Tokenizer

from feline_monologue.model import GPT
from feline_monologue.sample import load_checkpoint_and_tokenizer, sample_monologue

_CSS = """
.gradio-container { background: #16140f; }
#title-md h1 { color: #f0c987; font-family: Georgia, "Times New Roman", serif; }
#title-md p { color: #cbbfa3; }
"""

_EXAMPLE_PROMPTS = [
    "What is the capital of France?",
    "Can you help me write a cover letter?",
    "Why is the sky blue?",
    "What's a good recipe for banana bread?",
]


def _load_model(checkpoint: str, tokenizer_path: str | None, device: str) -> tuple[GPT, Tokenizer]:
    return load_checkpoint_and_tokenizer(checkpoint, tokenizer_path, device)


def _disdain_to_temperature(disdain: float) -> float:
    """Disdain 0-100 -> temperature 0.5-1.3."""
    return 0.5 + (disdain / 100.0) * 0.8


def build_app(model: GPT, tokenizer: Tokenizer, device: str) -> gr.Blocks:
    def generate(prompt: str, disdain: float) -> tuple[str, str]:
        if not prompt.strip():
            return "", "Enter a question above to summon a response."
        temperature = _disdain_to_temperature(disdain)
        monologue = sample_monologue(model, tokenizer, prompt.strip(), device, temperature)
        return monologue, f"temperature={temperature:.2f}"

    with gr.Blocks(title="Existential Feline Monologue Engine", css=_CSS) as demo:
        gr.Markdown(
            "# Existential Feline Monologue Engine\n"
            "Ask it anything. It will answer as a highly sophisticated, deeply "
            "judgmental house cat.",
            elem_id="title-md",
        )

        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(
                    label="Your question",
                    placeholder="What is the capital of France?",
                    lines=2,
                )
                disdain = gr.Slider(
                    minimum=0, maximum=100, value=40, step=5,
                    label="Disdain",
                )
                generate_btn = gr.Button("Ask the Cat", variant="primary")
                gr.Markdown("### Try one of these")
                with gr.Row():
                    for example in _EXAMPLE_PROMPTS:
                        gr.Button(example, size="sm").click(
                            lambda text=example: text, outputs=prompt
                        )

            with gr.Column(scale=2):
                monologue_out = gr.Textbox(label="The cat's response", lines=8, interactive=False)
                info_out = gr.Textbox(label="Sampling info", interactive=False)

        generate_btn.click(generate, inputs=[prompt, disdain], outputs=[monologue_out, info_out])
        prompt.submit(generate, inputs=[prompt, disdain], outputs=[monologue_out, info_out])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument(
        "--tokenizer", default=None,
        help="tokenizer.json path (optional: checkpoints embed their tokenizer)",
    )
    parser.add_argument("--device", default=None, help="cpu, cuda, or mps (auto-detected if omitted)")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"loading model from {args.checkpoint} (device={device})")
    model, tokenizer = _load_model(args.checkpoint, args.tokenizer, device)
    print(f"model loaded: {model.num_params() / 1e6:.1f}M params, vocab={tokenizer.get_vocab_size()}")

    demo = build_app(model, tokenizer, device)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
