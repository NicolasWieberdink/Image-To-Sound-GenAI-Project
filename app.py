import os
import json
from pathlib import Path

import torch
import transformers
import gradio as gr
import soundfile as sf

from PIL import Image
from jsonschema import validate
from pydub import AudioSegment, effects
from diffusers import AudioLDMPipeline
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    set_seed,
)

# Compatibility for LM Format Enforcer with some Transformers releases.
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
import transformers.tokenization_utils

transformers.tokenization_utils.PreTrainedTokenizerBase = PreTrainedTokenizerBase

from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import (
    build_transformers_prefix_allowed_tokens_fn,
)


BASE_DIR = Path(__file__).resolve().parent
SOUND_DIR = BASE_DIR / "soundFiles"
SOUND_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen3.5-2B"
AUDIO_MODEL_ID = "cvssp/audioldm-l-full"
MIN_SOUNDS = 3
MAX_SOUNDS = 5
MAX_TOKENS = 768
DEFAULT_SPEED = 1.0
DEFAULT_SEED = 42


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = get_device()
print(f"Using device: {device}")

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
                    "prominence": {"type": "string", "enum": ["low", "medium", "high"]},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["source", "description", "role", "prominence", "confidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["scene_description", "sound_sources"],
    "additionalProperties": False,
}

PROMPT = """
Identify 3-5 plausible audible sound sources in this image.
Describe each sound source using its audible characteristics, including texture, rhythm, intensity, and temporal behavior.
Describe only the sound, rather than visuals.
Each description will be used independently to generate an isolated audio recording.

Rules:
- Do not explain your reasoning.
- Do not describe your thought process.
- Do not repeat the same sound source.
- Do not include an introduction or conclusion.
- Do not describe sounds that are silent or inaudible.
- Only include sounds plausibly supported by the image.
- Prioritize distinct and reasonable sound sources over the number of sources.
- Return ONLY valid JSON.

Required format:
{
    "scene_description": "Brief description, MAXIMUM 25 words",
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


class StopOnValidJSON(StoppingCriteria):
    def __init__(self, tokenizer, input_length):
        self.tokenizer = tokenizer
        self.input_length = input_length

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids[0, self.input_length :]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not text.endswith("}"):
            return False
        try:
            json.loads(text)
            return True
        except json.JSONDecodeError:
            return False


print("Loading processor...")
processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    min_pixels=224 * 224,
    max_pixels=512 * 512,
)

print("Loading vision-language model...")
model_kwargs = {}
if device.type == "cuda":
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, **model_kwargs)
model.eval()

parser = JsonSchemaParser(SCHEMA)
prefix_function = build_transformers_prefix_allowed_tokens_fn(
    character_level_parser=parser,
    tokenizer_data=processor.tokenizer,
)

print("Loading text-to-audio model...")
audio_dtype = torch.float16 if device.type == "cuda" else torch.float32
pipe = AudioLDMPipeline.from_pretrained(AUDIO_MODEL_ID, dtype=audio_dtype)
pipe = pipe.to(device)
print("Models loaded!")


PROMINENCE_DB = {"high": 0, "medium": -6, "low": -12}


def change_speed(seg, speed=1.0):
    return seg._spawn(
        seg.raw_data,
        overrides={"frame_rate": int(seg.frame_rate * speed)},
    ).set_frame_rate(seg.frame_rate)


def loop_to_length(seg, length_ms, crossfade_ms=1000):
    crossfade_ms = min(crossfade_ms, len(seg) // 2)
    out = seg
    if len(out) == 0:
        return out
    while len(out) < length_ms:
        out = out.append(seg, crossfade=crossfade_ms)
    return out[:length_ms]


def mix_tracks(tracks, volumes_db=None, muted=(), duration_s=20, speeds=None):
    volumes_db = volumes_db or {}
    speeds = speeds or {}
    length_ms = int(duration_s * 1000)
    mix = AudioSegment.silent(duration=length_ms, frame_rate=16000)

    active = [track for track in tracks if track["source"] not in muted]
    if not active:
        return mix

    for track in active:
        seg = AudioSegment.from_wav(track["path"])
        seg = change_speed(seg, speed=speeds.get(track["source"], DEFAULT_SPEED))
        seg = effects.normalize(seg, headroom=12.0)
        seg = loop_to_length(seg, length_ms)
        gain = PROMINENCE_DB.get(track["prominence"], -6)
        gain += volumes_db.get(track["source"], 0)
        seg = seg.apply_gain(gain)
        mix = mix.overlay(seg.fade_in(300).fade_out(300))

    return effects.normalize(mix, headroom=1.0)


def safe_filename(source):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in source).strip("_") or "sound"


def analyze(img, seed):
    if img is None:
        raise gr.Error("Upload an image first.")

    pil_image = img.convert("RGB") if hasattr(img, "convert") else Image.fromarray(img).convert("RGB")
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": pil_image},
            {"type": "text", "text": PROMPT},
        ],
    }]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(device)
    input_length = inputs["input_ids"].shape[1]

    set_seed(int(seed))
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_TOKENS,
            do_sample=True,
            temperature=0.4,
            top_p=0.9,
            repetition_penalty=1.15,
            prefix_allowed_tokens_fn=prefix_function,
            stopping_criteria=StoppingCriteriaList([
                StopOnValidJSON(processor.tokenizer, input_length)
            ]),
        )

    text = processor.batch_decode(
        output[:, input_length:],
        skip_special_tokens=True,
    )[0]

    try:
        plan = json.loads(text)
        validate(instance=plan, schema=SCHEMA)
    except Exception as exc:
        raise gr.Error(f"Model returned invalid JSON. Try again: {exc}")

    return plan, plan


def generate(plan, steps, duration, seed, progress=gr.Progress()):
    if not plan:
        raise gr.Error("Analyze an image first.")

    tracks = []
    sound_sources = plan["sound_sources"]

    for index, source in enumerate(sound_sources):
        progress(index / len(sound_sources), desc=f"Generating {source['source']}...")
        generator = torch.Generator(device=device).manual_seed(int(seed) + index)
        audio = pipe(
            source["description"],
            negative_prompt="music, instruments, speech, singing, low quality, distorted",
            num_inference_steps=int(steps),
            audio_length_in_s=10.0,
            guidance_scale=1.5,
            generator=generator,
        ).audios[0]

        path = SOUND_DIR / f"{safe_filename(source['source'])}.wav"
        sf.write(str(path), audio, 16000)
        tracks.append({**source, "path": str(path)})

    mix = mix_tracks(tracks, duration_s=duration)
    mix_path = SOUND_DIR / "mix.wav"
    mix.export(str(mix_path), format="wav")

    rows = []
    for index in range(MAX_SOUNDS):
        track = tracks[index] if index < len(tracks) else None
        if track:
            label = (
                f"**{track['source']}** ({track['role']}, {track['prominence']}) — "
                f"{track['description']}"
            )
            rows.extend([
                gr.update(visible=True),
                gr.update(value=label),
                gr.update(value=track["path"]),
                gr.update(value=DEFAULT_SPEED),
                gr.update(value=0),
                gr.update(value=False),
            ])
        else:
            rows.extend([
                gr.update(visible=False),
                gr.update(value=""),
                gr.update(value=None),
                gr.update(value=DEFAULT_SPEED),
                gr.update(value=0),
                gr.update(value=False),
            ])

    return [tracks, str(mix_path)] + rows


def remix(cur_tracks, duration, *values):
    if not cur_tracks:
        raise gr.Error("Generate sounds first.")

    count = len(cur_tracks)
    speeds = values[:MAX_SOUNDS][:count]
    volumes = values[MAX_SOUNDS:2 * MAX_SOUNDS][:count]
    muted_flags = values[2 * MAX_SOUNDS:][:count]

    if all(muted_flags):
        raise gr.Error("Everything is muted.")

    mix = mix_tracks(
        cur_tracks,
        speeds={track["source"]: value for track, value in zip(cur_tracks, speeds)},
        volumes_db={track["source"]: value for track, value in zip(cur_tracks, volumes)},
        muted=[track["source"] for track, muted in zip(cur_tracks, muted_flags) if muted],
        duration_s=duration,
    )

    mix_path = SOUND_DIR / "mix.wav"
    mix.export(str(mix_path), format="wav")
    return str(mix_path)


try:
    demo.close()
except NameError:
    pass

with gr.Blocks(title="Image to Soundscape") as demo:
    gr.Markdown("# Image to Soundscape")
    plan_state = gr.State(None)
    tracks_state = gr.State([])

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Image", height=340)
            analyze_button = gr.Button("1. Analyze image", variant="primary")
            plan_output = gr.JSON(label="Sound plan")
        with gr.Column():
            seed_input = gr.Number(value=DEFAULT_SEED, precision=0, minimum=0, label="Seed")
            steps_input = gr.Slider(20, 200, value=100, step=10, label="AudioLDM steps")
            duration_input = gr.Slider(10, 30, value=20, step=1, label="Mix length (seconds)")
            generate_button = gr.Button("2. Generate sounds", variant="primary")
            mix_output = gr.Audio(label="Final mix", type="filepath", interactive=False)

    groups = []
    labels = []
    previews = []
    speed_controls = []
    volume_controls = []
    mute_controls = []

    for _ in range(MAX_SOUNDS):
        with gr.Group(visible=False) as group:
            labels.append(gr.Markdown())
            with gr.Row():
                previews.append(gr.Audio(label="Preview", type="filepath", interactive=False, scale=3))
                with gr.Column(scale=2):
                    speed_controls.append(gr.Slider(0.25, 2.0, value=DEFAULT_SPEED, step=0.05, label="Speed (x)"))
                    volume_controls.append(gr.Slider(-24, 12, value=0, step=1, label="Volume (dB)"))
                    mute_controls.append(gr.Checkbox(label="Mute"))
        groups.append(group)

    row_outputs = [component for row in zip(
        groups,
        labels,
        previews,
        speed_controls,
        volume_controls,
        mute_controls,
    ) for component in row]

    remix_inputs = [tracks_state, duration_input] + speed_controls + volume_controls + mute_controls

    analyze_button.click(analyze, [image_input, seed_input], [plan_state, plan_output])
    generate_button.click(
        generate,
        [plan_state, steps_input, duration_input, seed_input],
        [tracks_state, mix_output] + row_outputs,
    )

    for control in speed_controls + volume_controls:
        control.release(remix, remix_inputs, mix_output, show_progress="hidden")
    for control in mute_controls:
        control.change(remix, remix_inputs, mix_output, show_progress="hidden")


if __name__ == "__main__":
    demo.queue().launch(share=True, debug=True)