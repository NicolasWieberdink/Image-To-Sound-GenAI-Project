import argparse
import json
import re
from pathlib import Path

import gradio as gr
import soundfile as sf
import torch
import transformers
from diffusers import AudioLDMPipeline
from jsonschema import validate
from PIL import Image
from pydub import AudioSegment, effects
from transformers import (
    AutoModelForMultimodalLM,
    AutoProcessor,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

# LM Format Enforcer compatibility patch
import transformers.tokenization_utils
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

transformers.tokenization_utils.PreTrainedTokenizerBase = PreTrainedTokenizerBase

from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import (
    build_transformers_prefix_allowed_tokens_fn,
)



# Paths and generation settings
BASE_DIR = Path(__file__).resolve().parent
SOUND_DIR = BASE_DIR / "soundFiles"
SOUND_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen3.5-2B"
AUDIO_MODEL_ID = "cvssp/audioldm-l-full"
MIN_SOUNDS = 3
MAX_SOUNDS = 5
MAX_TOKENS = 768
SAMPLE_RATE = 16000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCHEMA = {
    "type": "object",
    "properties": {
        "scene_description": {"type": "string"},
        "sound_sources": {
            "type": "array",
            "minItems": MIN_SOUNDS,
            "maxItems": MAX_SOUNDS,
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "description": {"type": "string"},
                    "role": {"type": "string", "enum": ["foreground", "background"]},
                    "prominence": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                    },
                },
                "required": [
                    "source",
                    "description",
                    "role",
                    "prominence",
                    "confidence",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["scene_description", "sound_sources"],
    "additionalProperties": False,
}

PROMPT = """
Identify 3-5 plausible audible sound sources in this image.
Describe each sound source using its audible characteristics, including texture,
rhythm, intensity, and temporal behavior. Describe only the sound, rather than
visuals. Each description will be used independently to generate an isolated
audio recording.

Rules:
- Do not explain your reasoning or include an introduction or conclusion.
- Do not repeat the same sound source.
- Do not describe sounds that are silent or inaudible.
- Only include sounds plausibly supported by the image.
- Prioritize distinct and reasonable sound sources over the number of sources.
- Return ONLY valid JSON.

Required format:
{
    "scene_description": "Brief description, maximum 25 words",
    "sound_sources": [
        {
            "source": "Sound name",
            "description": "Audio generation prompt, maximum 50 words",
            "role": "foreground",
            "prominence": "high",
            "confidence": 0.5
        }
    ]
}
"""

PROMINENCE_DB = {"high": 0, "medium": -6, "low": -12}
DEFAULT_SPEED = 1


class StopOnValidJSON(StoppingCriteria):
    def __init__(self, tokenizer, input_length):
        self.tokenizer = tokenizer
        self.input_length = input_length

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids[0, self.input_length:]
        text = self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()

        if not text.endswith("}"):
            return False

        try:
            json.loads(text)
            return True
        except json.JSONDecodeError:
            return False


def change_speed(segment, speed=1.0):
    return segment._spawn(
        segment.raw_data,
        overrides={"frame_rate": int(segment.frame_rate * speed)},
    ).set_frame_rate(segment.frame_rate)


def loop_to_length(segment, length_ms, crossfade_ms=1000):
    """Repeat a clip with crossfades so looping doesn't click."""
    if len(segment) == 0:
        return AudioSegment.silent(duration=length_ms, frame_rate=SAMPLE_RATE)

    crossfade_ms = min(crossfade_ms, len(segment) // 2)
    output = segment
    while len(output) < length_ms:
        output = output.append(segment, crossfade=crossfade_ms)
    return output[:length_ms]


def mix_tracks(
    tracks,
    volumes_db=None,
    speed_factors=None,
    muted=(),
    duration_s=20,
):
    """Mix generated tracks with per-track speed and gain controls."""
    volumes_db = volumes_db or {}
    speed_factors = speed_factors or {}
    length_ms = int(duration_s * 1000)
    mix = AudioSegment.silent(duration=length_ms, frame_rate=SAMPLE_RATE)

    active_tracks = [track for track in tracks if track["source"] not in muted]
    for track in active_tracks:
        segment = AudioSegment.from_wav(track["path"])
        segment = change_speed(
            segment,
            speed=speed_factors.get(track["source"], DEFAULT_SPEED),
        )
        segment = effects.normalize(segment, headroom=12.0)
        segment = loop_to_length(segment, length_ms)
        gain = PROMINENCE_DB.get(track["prominence"], -6)
        gain += volumes_db.get(track["source"], 0)
        segment = segment.apply_gain(gain).fade_in(300).fade_out(300)
        mix = mix.overlay(segment)

    return effects.normalize(mix, headroom=1.0) if active_tracks else mix


def safe_filename(name):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return name.strip("._") or "sound"


def load_models():
    print(f"Loading models on {DEVICE}...")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        min_pixels=224 * 224,
        max_pixels=512 * 512,
    )

    if DEVICE.type == "cuda":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            quantization_config=quantization_config,
            device_map="auto",
        )
    else:
        model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
        ).to(DEVICE)

    model.eval()

    audio_pipe = AudioLDMPipeline.from_pretrained(
        AUDIO_MODEL_ID,
        dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
    ).to(DEVICE)

    parser = JsonSchemaParser(SCHEMA)
    prefix_function = build_transformers_prefix_allowed_tokens_fn(
        character_level_parser=parser,
        tokenizer_data=processor.tokenizer,
    )

    print("Models loaded.")
    return processor, model, audio_pipe, prefix_function


def make_analyze_handler(processor, model, prefix_function):
    def analyze(image):
        if image is None:
            raise gr.Error("Upload an image first.")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.convert("RGB")},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(DEVICE)

        input_length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_TOKENS,
                do_sample=True,
                temperature=0.4,
                top_p=0.9,
                repetition_penalty=1.05,
                prefix_allowed_tokens_fn=prefix_function,
                stopping_criteria=StoppingCriteriaList(
                    [StopOnValidJSON(processor.tokenizer, input_length)]
                ),
            )

        text = processor.batch_decode(
            output[:, input_length:],
            skip_special_tokens=True,
        )[0]

        try:
            plan = json.loads(text)
            validate(instance=plan, schema=SCHEMA)
        except Exception as exc:
            raise gr.Error(f"Model returned invalid JSON. Please try again: {exc}")

        return plan, plan

    return analyze


def make_generate_handler(audio_pipe):
    def generate(plan, steps, duration, progress=gr.Progress()):
        if not plan:
            raise gr.Error("Analyze an image first.")

        new_tracks = []
        for index, sound in enumerate(plan["sound_sources"]):
            progress(
                index / len(plan["sound_sources"]),
                desc=f"Generating {sound['source']}...",
            )

            try:
                audio = audio_pipe(
                    sound["description"],
                    negative_prompt=(
                        "music, instruments, speech, singing, "
                        "low quality, distorted"
                    ),
                    num_inference_steps=int(steps),
                    audio_length_in_s=10.0,
                    guidance_scale=1.5,
                ).audios[0]
            except Exception as exc:
                raise gr.Error(f"Audio generation failed: {exc}")

            filename = f"{index + 1}_{safe_filename(sound['source'])}.wav"
            path = SOUND_DIR / filename
            sf.write(path, audio, SAMPLE_RATE)
            new_tracks.append({**sound, "path": str(path)})

        mix = mix_tracks(
            new_tracks,
            speed_factors={
                track["source"]: DEFAULT_SPEED for track in new_tracks
            },
            duration_s=duration,
        )
        mix_path = SOUND_DIR / "mix.wav"
        mix.export(str(mix_path), format="wav")

        row_updates = []
        for index in range(MAX_SOUNDS):
            if index < len(new_tracks):
                track = new_tracks[index]
                row_updates.extend(
                    [
                        gr.update(visible=True),
                        gr.update(
                            value=(
                                f"**{track['source']}** "
                                f"({track['role']}, {track['prominence']}) — "
                                f"{track['description']}"
                            )
                        ),
                        gr.update(value=track["path"]),
                        gr.update(value=DEFAULT_SPEED),
                        gr.update(value=0),
                        gr.update(value=False),
                    ]
                )
            else:
                row_updates.extend(
                    [
                        gr.update(visible=False),
                        gr.update(value=""),
                        gr.update(value=None),
                        gr.update(value=DEFAULT_SPEED),
                        gr.update(value=0),
                        gr.update(value=False),
                    ]
                )

        return [new_tracks, str(mix_path)] + row_updates

    return generate


def make_remix_handler():
    def remix(current_tracks, duration, *values):
        if not current_tracks:
            raise gr.Error("Generate sounds first.")

        count = len(current_tracks)
        speeds = values[:MAX_SOUNDS][:count]
        volumes = values[MAX_SOUNDS : 2 * MAX_SOUNDS][:count]
        mutes = values[2 * MAX_SOUNDS :][:count]

        if all(mutes):
            raise gr.Error("Everything is muted.")

        mix = mix_tracks(
            current_tracks,
            speed_factors={
                track["source"]: speed
                for track, speed in zip(current_tracks, speeds)
            },
            volumes_db={
                track["source"]: volume
                for track, volume in zip(current_tracks, volumes)
            },
            muted=[
                track["source"]
                for track, muted in zip(current_tracks, mutes)
                if muted
            ],
            duration_s=duration,
        )

        mix_path = SOUND_DIR / "mix.wav"
        mix.export(str(mix_path), format="wav")
        return str(mix_path)

    return remix


def build_app(processor, model, audio_pipe, prefix_function):
    analyze = make_analyze_handler(processor, model, prefix_function)
    generate = make_generate_handler(audio_pipe)
    remix = make_remix_handler()

    with gr.Blocks(title="Image → Soundscape") as demo:
        gr.Markdown("Image → Soundscape")
        plan_state = gr.State(None)
        tracks_state = gr.State([])

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Image", height=340)
                analyze_button = gr.Button("1 · Analyze image", variant="primary")
                plan_view = gr.JSON(label="Sound plan")

            with gr.Column():
                steps = gr.Slider(
                    20,
                    300,
                    value=150,
                    step=10,
                    label="AudioLDM steps",
                )
                duration = gr.Slider(
                    5,
                    30,
                    value=20,
                    step=1,
                    label="Mix length (s)",
                )
                generate_button = gr.Button(
                    "2 · Generate sounds",
                    variant="primary",
                )
                mix_output = gr.Audio(
                    label="Final mix",
                    type="filepath",
                    interactive=False,
                )

        groups, labels, previews, speeds, volumes, mutes = [], [], [], [], [], []
        for _ in range(MAX_SOUNDS):
            with gr.Group(visible=False) as group:
                label = gr.Markdown()
                with gr.Row():
                    preview = gr.Audio(
                        label="Preview",
                        type="filepath",
                        interactive=False,
                        scale=3,
                    )
                    with gr.Column(scale=2):
                        speed = gr.Slider(
                            0.25,
                            2.0,
                            value=DEFAULT_SPEED,
                            step=0.05,
                            label="Speed (×)",
                        )
                        volume = gr.Slider(
                            -24,
                            12,
                            value=0,
                            step=1,
                            label="Volume (dB)",
                        )
                        mute = gr.Checkbox(label="Mute")

            groups.append(group)
            labels.append(label)
            previews.append(preview)
            speeds.append(speed)
            volumes.append(volume)
            mutes.append(mute)

        row_outputs = [
            component
            for row in zip(groups, labels, previews, speeds, volumes, mutes)
            for component in row
        ]

        analyze_button.click(
            analyze,
            inputs=image_input,
            outputs=[plan_state, plan_view],
        )
        generate_button.click(
            generate,
            inputs=[plan_state, steps, duration],
            outputs=[tracks_state, mix_output] + row_outputs,
        )

        remix_inputs = [tracks_state, duration] + speeds + volumes + mutes
        for component in speeds + volumes:
            component.release(
                remix,
                inputs=remix_inputs,
                outputs=mix_output,
                show_progress="hidden",
            )
        for component in mutes:
            component.change(
                remix,
                inputs=remix_inputs,
                outputs=mix_output,
                show_progress="hidden",
            )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch the image-to-soundscape app.")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    args = parser.parse_args()

    processor, model, audio_pipe, prefix_function = load_models()
    app = build_app(processor, model, audio_pipe, prefix_function)
    app.queue().launch(share=args.share)


if __name__ == "__main__":
    main()