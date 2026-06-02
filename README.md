# LTX 2.3 Motion Style LoRA Training Guide

Complete step-by-step walkthrough for training a standard motion LoRA using the official Lightricks LTX-2 trainer.

**Goal:** Train a LoRA that injects a specific person's gesture/movement style into your existing first-frame + last-frame + audio + prompt video generation workflow.

**Training method:** Standard LoRA, `text_to_video` strategy, `with_audio: false`

**Training inputs:** Video clips (VAE-encoded into latents) + text captions (Gemma-encoded into embeddings). No audio.

---

## Prerequisites

**Hardware:**
- GPU with 80GB+ VRAM (A100/H100) for standard config
- OR GPU with 32GB+ VRAM (RTX 4090/5090) using low-VRAM config with INT8 quantization
- RunPod A100 80GB at ~$2-3/hr is the budget path for prototyping

**Software:**
- Linux with CUDA (Ubuntu recommended; the trainer requires `triton` which is Linux-only)
- Python 3.12+
- CUDA 12.7+
- `uv` package manager

**Models to download (before starting):**
- BF16 dev model: `ltx-2.3-22b-dev.safetensors` from [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3)
- Gemma text encoder: full directory from [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3)
- Your FP8 model stays for inference only. Train on BF16, deploy LoRA on FP8.

---

## Step 1: Environment Setup

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the official repo
git clone https://github.com/Lightricks/LTX-2.git
cd LTX-2

# Install all dependencies (ltx-core, ltx-pipelines, ltx-trainer)
uv sync --frozen
source .venv/bin/activate

# Navigate to the trainer package
cd packages/ltx-trainer
```

Verify the install:
```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Should output `True` and your GPU name.

---

## Step 2: Download Models

```bash
# Create a models directory
mkdir -p ~/models

# Option A: Using huggingface-cli (recommended)
pip install huggingface_hub
huggingface-cli login  # Enter your HF token

# Download the BF16 dev model (this is the TRAINING model, ~44GB)
huggingface-cli download Lightricks/LTX-2.3 ltx-2.3-22b-dev.safetensors --local-dir ~/models/

# Download the Gemma text encoder (all files in the directory)
huggingface-cli download Lightricks/LTX-2.3 --include "text_encoder/*" --local-dir ~/models/

# Option B: Manual download from https://huggingface.co/Lightricks/LTX-2.3
# Download ltx-2.3-22b-dev.safetensors → ~/models/
# Download entire text_encoder/ folder → ~/models/text_encoder/
```

After downloading, you should have:
```
~/models/
├── ltx-2.3-22b-dev.safetensors       # BF16 model for training
└── text_encoder/                       # Gemma text encoder directory
    ├── config.json
    ├── model-00001-of-00004.safetensors
    ├── model-00002-of-00004.safetensors
    ├── model-00003-of-00004.safetensors
    ├── model-00004-of-00004.safetensors
    ├── model.safetensors.index.json
    ├── special_tokens_map.json
    ├── tokenizer.json
    └── tokenizer_config.json
```

---

## Step 3: Source YouTube Clips (Prototype Dataset)

Pick one YouTube speaker with distinctive gestures. TED talks work well (consistent framing, strong gesture vocabulary, long uncut segments).

```bash
# Install yt-dlp
pip install yt-dlp

# Download the video (1080p max)
yt-dlp -f "bestvideo[height<=1080]+bestaudio" --merge-output-format mp4 \
    -o "raw_video.mp4" "YOUR_YOUTUBE_URL"
```

---

## Step 4: Split Into Scenes

```bash
# Create dataset directory structure
mkdir -p dataset/scenes dataset/final

# Use the built-in scene splitter
# Filters out clips shorter than 2 seconds
uv run python scripts/split_scenes.py raw_video.mp4 dataset/scenes/ \
    --filter-shorter-than 2s
```

This outputs individual scene clips in `dataset/scenes/`.

---

## Step 5: Curate and Trim Clips

**Manual review:** Go through `dataset/scenes/` and select 15-20 clips that meet these criteria:

- Single person visible, waist-up or head-and-shoulders framing
- No cuts, no camera movement within the clip
- Person is actively speaking with natural gestures
- No other people walking through frame
- No unusual lighting changes

**Trim to target lengths (mixed distribution):**

```bash
# ~30% short clips (2-3 seconds)
ffmpeg -i dataset/scenes/scene_001.mp4 -t 3 -c copy dataset/final/clip_01.mp4

# ~50% medium clips (4-7 seconds)
ffmpeg -i dataset/scenes/scene_005.mp4 -t 6 -c copy dataset/final/clip_02.mp4

# ~20% longer clips (8-12 seconds)
ffmpeg -i dataset/scenes/scene_010.mp4 -t 10 -c copy dataset/final/clip_03.mp4

# Repeat for all selected clips...
```

Alternatively, trim with start offset:
```bash
# Start at 5 seconds, take 7 seconds
ffmpeg -i dataset/scenes/scene_008.mp4 -ss 5 -t 7 -c copy dataset/final/clip_04.mp4
```

**Target: 15-20 clips total in `dataset/final/`**

---

## Step 6: Create dataset.json with Uniform Captions

Every clip gets the **same caption** (matches your inference prompt). This is deliberate. See prior discussion on why uniform captions work for your use case.

```bash
cd /path/to/LTX-2/packages/ltx-trainer

# Create dataset.json manually
python3 -c "
import os, json

clips_dir = 'dataset/final'
caption = 'An adult man speaking naturally, natural body movements, realistic gestures, looking at the camera'

entries = []
for f in sorted(os.listdir(clips_dir)):
    if f.endswith('.mp4'):
        entries.append({
            'caption': caption,
            'media_path': os.path.join(clips_dir, f)
        })

with open('dataset.json', 'w') as fh:
    fh.write('\n'.join(json.dumps(e) for e in entries))

print(f'Created dataset.json with {len(entries)} entries')
"
```

**Verify:** Open `dataset.json` and confirm each line is a valid JSON object with `caption` and `media_path`.

The file format is JSONL (one JSON object per line):
```json
{"caption": "An adult man speaking naturally, natural body movements, realistic gestures, looking at the camera", "media_path": "dataset/final/clip_01.mp4"}
{"caption": "An adult man speaking naturally, natural body movements, realistic gestures, looking at the camera", "media_path": "dataset/final/clip_02.mp4"}
```

**DO NOT use the auto-captioner** (`caption_videos.py`) for this use case. Auto-captioning would generate varied descriptions per clip, which is the opposite of what you want. You want uniform captions to force the LoRA to encode motion style into the weights rather than into text-conditional pathways.

---

## Step 7: Preprocess Dataset

This is the most compute-intensive prep step. It VAE-encodes all video clips into latents and Gemma-encodes all captions into text embeddings.

```bash
uv run python scripts/process_dataset.py dataset.json \
    --resolution-buckets "960x544x49" "960x544x97" \
    --model-path ~/models/ltx-2.3-22b-dev.safetensors \
    --text-encoder-path ~/models/text_encoder \
    --lora-trigger "GESTX" \
    --output-dir preprocessed_data/
```

**Key flags explained:**
- `--resolution-buckets "960x544x49" "960x544x97"`: Two bucket sizes. 49 frames (~2 sec at 25fps) for shorter clips, 97 frames (~4 sec) for longer clips. Clips are automatically assigned to the nearest fitting bucket.
- `--lora-trigger "GESTX"`: Automatically prepends this trigger word to every caption during encoding.
- `--output-dir`: Where preprocessed latents/embeddings are saved.

**Optional: verify preprocessing**
```bash
# Decode latents back to video to visually check quality
uv run python scripts/process_dataset.py dataset.json \
    --resolution-buckets "960x544x49" "960x544x97" \
    --model-path ~/models/ltx-2.3-22b-dev.safetensors \
    --text-encoder-path ~/models/text_encoder \
    --lora-trigger "GESTX" \
    --output-dir preprocessed_data/ \
    --decode
```

This saves decoded videos in `preprocessed_data/.precomputed/decoded_videos/` so you can check that clips were encoded/decoded correctly.

After preprocessing, you should have:
```
preprocessed_data/
├── latents/          # VAE-encoded video latents (.pt files)
├── conditions/       # Gemma-encoded text embeddings (.pt files)
└── .precomputed/     # (if --decode was used) decoded verification videos
```

---

## Step 8: Configure Training

Use the YAML config generated earlier in this conversation (ltx2_motion_style_lora.yaml), or create a new one. The critical settings:

```yaml
model:
  model_path: "~/models/ltx-2.3-22b-dev.safetensors"    # BF16 model
  text_encoder_path: "~/models/text_encoder"
  training_mode: "lora"

lora:
  rank: 32
  alpha: 32
  dropout: 0.0
  target_modules:                      # VIDEO-ONLY modules
    - "attn1.to_k"
    - "attn1.to_q"
    - "attn1.to_v"
    - "attn1.to_out.0"
    - "attn2.to_k"
    - "attn2.to_q"
    - "attn2.to_v"
    - "attn2.to_out.0"
    - "ff.net.0.proj"
    - "ff.net.2"

training_strategy:
  name: "text_to_video"
  first_frame_conditioning_p: 0.5
  with_audio: false                    # Your pipeline handles audio

optimization:
  learning_rate: 1e-4
  steps: 1000
  batch_size: 1
  gradient_accumulation_steps: 1
  max_grad_norm: 1.0
  optimizer_type: "adamw"
  scheduler_type: "linear"
  enable_gradient_checkpointing: true

acceleration:
  mixed_precision_mode: "bf16"
  quantization: null                   # Set "int8-quanto" for 32GB GPU
  load_text_encoder_in_8bit: false     # Set true for 32GB GPU

data:
  preprocessed_data_root: "preprocessed_data/"
  num_dataloader_workers: 2

validation:
  prompts:
    - "GESTX An adult man speaking naturally, natural body movements, realistic gestures, looking at the camera"
    - "GESTX A man talking to camera with natural hand gestures, relaxed posture, natural movements"
  negative_prompt: "worst quality, inconsistent motion, blurry, jittery, distorted, static, frozen"
  video_dims: [576, 576, 89]
  frame_rate: 25.0
  seed: 42
  inference_steps: 30
  interval: 250                        # Validate every 250 steps
  guidance_scale: 4.0

checkpointing:
  interval: 250                        # Save checkpoint every 250 steps
  keep_last_n: 4
```

**Update these three paths before running:**
1. `model.model_path` → your BF16 model location
2. `model.text_encoder_path` → your Gemma encoder directory
3. `data.preprocessed_data_root` → your preprocessed output directory

---

## Step 9: Run Training

```bash
# Single GPU (most common for prototyping)
uv run python scripts/train.py ltx2_motion_style_lora.yaml
```

For multi-GPU setups:
```bash
# First time: configure accelerate
uv run accelerate config

# Then launch with DDP
CUDA_VISIBLE_DEVICES=0,1 uv run accelerate launch \
    --config_file configs/accelerate/ddp.yaml \
    scripts/train.py ltx2_motion_style_lora.yaml
```

**What happens during training:**
1. Model and LoRA weights initialize
2. Training loop begins, logging loss every step
3. Every 250 steps: validation videos generated + checkpoint saved
4. After 1000 steps: final LoRA weights saved

**Expected runtime:** 1-3 hours on A100 80GB for 1000 steps with 15-20 clips.

**Output files:**
```
output/
├── lora_weights.safetensors          # Final LoRA (this is what you deploy)
├── training_config.yaml              # Copy of your config
├── checkpoints/
│   ├── checkpoint-250/
│   ├── checkpoint-500/
│   ├── checkpoint-750/
│   └── checkpoint-1000/
└── validation_samples/
    ├── step_250/                     # Validation videos at step 250
    ├── step_500/
    ├── step_750/
    └── step_1000/
```

---

## Step 10: Evaluate Checkpoints

Open the validation videos from each checkpoint. You're comparing against two baselines:

**Baseline A:** Base LTX 2.3 output with the same prompt but NO LoRA (generic motion)
**Baseline B:** Your actual training clips (the target motion style)

**What to look for at each checkpoint:**

| Signal | Meaning | Action |
|---|---|---|
| Motion looks identical to base model | LoRA hasn't learned yet (underfit) | Keep training, extend to 1500-2000 steps |
| Motion feels distinctive but not like training subject | LoRA learned "some motion style" but not specific enough | Scale dataset to 40+ clips, or accept and test in full pipeline |
| Motion visibly matches training subject's patterns | Success | Use this checkpoint |
| Validation reproduces exact training clip content | Overfit | Roll back to earlier checkpoint |
| Artifacts, jitter, frozen frames | Training diverged | Lower learning rate to 5e-5, retry |

**The most likely outcome for a first prototype:** the motion will feel "better" and more distinctive than base model, but may not be clearly recognizable as one specific person's movement. This is expected and is why this is a prototype run.

---

## Step 11: Load LoRA Into Your Inference Workflow

The output `lora_weights.safetensors` is a standard LoRA file compatible with ComfyUI and the ltx-pipelines package.

**In ComfyUI:**
1. Copy `lora_weights.safetensors` to `ComfyUI/models/loras/`
2. Add a LoRA Loader node to your workflow
3. Point it at your LoRA file
4. Set strength to 0.6-0.7 (adjust from there)
5. Update your prompt to include the trigger word: `GESTX An adult man speaking naturally, natural body movements, realistic gestures, looking at the camera`

**In ltx-pipelines (Python):**
The ltx-pipelines package supports loading custom LoRAs directly. See the package docs for the exact API.

**Important:** The LoRA was trained on the BF16 model but deploys on your FP8 model. This is normal and supported. The LoRA weights are separate adapter matrices that work with either precision variant of the base model.

---

## Troubleshooting Quick Reference

| Problem | Likely Cause | Fix |
|---|---|---|
| OOM during preprocessing | Clips too large for GPU | Use smaller resolution buckets: `768x432x49` |
| OOM during training | Model too large for GPU | Enable `quantization: "int8-quanto"` and `load_text_encoder_in_8bit: true` |
| Training loss doesn't decrease | Learning rate too low or data issue | Check preprocessed data with `--decode`, try lr 2e-4 |
| Validation videos are black/corrupted | Preprocessing failed | Re-run preprocessing, verify decoded videos |
| LoRA has no visible effect at inference | Strength too low or trigger word missing | Increase strength to 0.8+, verify GESTX in prompt |
| Frame count error | Clips don't follow 8n+1 rule | Preprocessing handles this, but verify resolution bucket frame counts are valid (9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97) |

---

## Summary of Key Decisions

| Decision | Setting | Why |
|---|---|---|
| Training mode | Standard LoRA (`text_to_video`) | Learning motion style as a general bias, not pose-conditioned transfer |
| Audio | `with_audio: false` | Your inference pipeline handles audio separately |
| Target modules | Video-only (attn1, attn2, ff) | Avoids interfering with audio conditioning at inference |
| Captions | Uniform (same for all clips) | Forces LoRA to encode style into weights, not text-conditional pathways |
| Trigger word | GESTX | Activation control and strength modulation at inference |
| Base model | BF16 dev (`ltx-2.3-22b-dev`) | Required for training; FP8 lacks precision for gradient flow |
| Deploy model | FP8 distilled (your existing) | LoRA is compatible with both precision variants |
| First frame conditioning | 50% (`0.5`) | Matches your inference setup (always uses first frame) |
| Caption dropout | Default (~0%) | With uniform captions, dropout is less critical; 15-20% optional |
