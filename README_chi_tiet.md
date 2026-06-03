# LTX 2.3 Motion Style LoRA Training Guide
## Complete Command Reference (Tested & Working)

**Server:** NVIDIA A800 80GB PCIe, Ubuntu, Miniconda, CUDA 12.8
**Training time:** ~2 hours for 1000 steps
**Peak VRAM:** 63.81 GB

---

## Step 1: Environment Setup (Conda)

```bash
# Use existing conda base environment (must have PyTorch + CUDA working)
conda activate base

# Verify GPU
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Clone the official LTX-2 repo
git clone https://github.com/Lightricks/LTX-2.git
cd LTX-2

# Install trainer packages into base env
pip install -e packages/ltx-core
pip install -e packages/ltx-pipelines
pip install -e packages/ltx-trainer

# Verify
cd packages/ltx-trainer
python -c "import ltx_core; import ltx_pipelines; print('all packages OK')"
```

**Note:** Do NOT use `uv`. All commands use `python` directly with conda.

---

## Step 2: Install Correct Transformers Version

The LTX-2 repo requires transformers 5.x for Gemma 3 support, but 5.1.0 has a meta tensor bug requiring a code patch (see Step 5).

```bash
pip install transformers==5.1.0 --no-cache-dir
```

---

## Step 3: Download Models

### 3a. BF16 Dev Model (~46GB)

**Must train on BF16, not FP8.** FP8 is for inference only.

```bash
mkdir -p ~/models

aria2c -x 16 -s 16 \
    "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-dev.safetensors" \
    -d ~/models/ -o ltx-2.3-22b-dev.safetensors
```

Verify after download:
```bash
ls -lh ~/models/ltx-2.3-22b-dev.safetensors   # should be ~46GB
xxd ~/models/ltx-2.3-22b-dev.safetensors | head -3   # should show non-zero bytes
```

If header shows all zeros, file is corrupt. Delete and re-download.

### 3b. Gemma Text Encoder (~24.5GB)

Download from `google/gemma-3-12b-it-qat-q4_0-unquantized` (specified in official LTX-2 README).

**Requires:** Accept Google's license at https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized

```bash
mkdir -p ~/models/gemma-3-12b-it-qat

BASE="https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized/resolve/main"
DIR=~/models/gemma-3-12b-it-qat

# Small config/tokenizer files
for f in config.json generation_config.json added_tokens.json chat_template.json \
         preprocessor_config.json processor_config.json special_tokens_map.json \
         model.safetensors.index.json tokenizer_config.json; do
    aria2c -x 16 "$BASE/$f" -d "$DIR" -o "$f"
done

# Tokenizer files (~38MB)
aria2c -x 16 "$BASE/tokenizer.json" -d "$DIR" -o "tokenizer.json"
aria2c -x 16 "$BASE/tokenizer.model" -d "$DIR" -o "tokenizer.model"

# Model shards (~24.5GB total)
for i in 1 2 3 4 5; do
    shard=$(printf "model-%05d-of-00005.safetensors" $i)
    aria2c -x 16 -s 16 --continue=true "$BASE/$shard" -d "$DIR" -o "$shard"
done

# Verify
ls -lh ~/models/gemma-3-12b-it-qat/
```

---

## Step 4: Prepare Dataset

### 4a. Video Requirements

- Single person, waist-up framing, front-facing
- No cuts or camera movement within clips
- Resolution must be divisible by 32 (e.g., 1920x1088)
- Mixed clip lengths: ~30% at 2-3s, ~50% at 4-7s, ~20% at 8-12s
- Target: 15-20 clips total

### 4b. Pad Videos to Valid Resolution (if needed)

If source is 1920x1080 (height not divisible by 32), pad to 1920x1088:

```bash
mkdir -p ~/train_lora/dataset_padded

# Example: pad height from 1080 to 1088 (adds 8px)
for f in ~/train_lora/dataset/*.mp4; do
    ffmpeg -i "$f" -vf "pad=1920:1088:0:4" \
        ~/train_lora/dataset_padded/$(basename "$f")
done
```

### 4c. Rename Files (remove problematic characters)

```bash
cd ~/train_lora/dataset_padded
for f in *.mp4; do
    newname=$(echo "$f" | tr '()' '__')
    if [ "$f" != "$newname" ]; then
        mv "$f" "$newname"
    fi
done
```

### 4d. Validate Clips

```bash
cd ~/train_lora/LTX-2/packages/ltx-trainer

python -c "
import subprocess, os, json

clips_dir = '/home/max/train_lora/dataset_padded'

for f in sorted(os.listdir(clips_dir)):
    if not f.endswith('.mp4'):
        continue
    path = os.path.join(clips_dir, f)
    result = subprocess.run([
        'ffprobe', '-v', 'quiet', '-print_format', 'json',
        '-show_streams', '-show_format', path
    ], capture_output=True, text=True)
    info = json.loads(result.stdout)
    video = [s for s in info['streams'] if s['codec_type'] == 'video'][0]
    w, h = int(video['width']), int(video['height'])
    fps = eval(video.get('r_frame_rate', '0/1'))
    duration = float(info['format']['duration'])
    print(f'{f}: {w}x{h} | {fps:.1f}fps | {duration:.1f}s')
"
```

### 4e. Create Symlink and dataset.json

```bash
cd ~/train_lora/LTX-2/packages/ltx-trainer

# Symlink dataset into trainer directory (required for relative paths)
ln -s /home/max/train_lora/dataset_padded dataset_padded

# Create dataset.json with uniform captions (same caption for all clips)
python -c "
import os, json

clips_dir = 'dataset_padded'
caption = 'An adult man speaking naturally, natural body movements, realistic gestures, looking at the camera'

entries = []
for f in sorted(os.listdir(clips_dir)):
    if f.endswith('.mp4'):
        entries.append({'caption': caption, 'media_path': os.path.join(clips_dir, f)})

with open('dataset.json', 'w') as fh:
    json.dump(entries, fh, indent=2)

print(f'Created dataset.json with {len(entries)} entries')
"
```

**Why uniform captions:** The LoRA learns motion style from the video data itself, not from text descriptions. Using the same caption forces the LoRA to encode gesture patterns into the weights rather than into text-conditional pathways.

---

## Step 5: Patch Gemma Encoder (Required for transformers 5.x)

Transformers 5.x has a meta tensor bug with Gemma 3 multimodal models. Fix by editing the encoder:

```bash
nano ~/train_lora/LTX-2/packages/ltx-core/src/ltx_core/text_encoders/gemma/encoders/base_encoder.py
```

**Replace the `encode` method body (lines 41-47)** from:

```python
        token_pairs = self.tokenizer.tokenize_with_weights(text)["gemma"]
        input_ids = torch.tensor([[t[0] for t in token_pairs]], device=self.model.device)
        attention_mask = torch.tensor([[w[1] for w in token_pairs]], device=self.model.device)
        outputs = self.model.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        del outputs
        return hidden_states, attention_mask
```

**To:**

```python
        def encode(
        self,
        text: str,
        padding_side: str = "left",  # noqa: ARG002
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Run Gemma LLM and return raw hidden states + attention mask."""
        
        # 1. Trích xuất token thô từ văn bản
        token_pairs = self.tokenizer.tokenize_with_weights(text)["gemma"]
        seq_len = len(token_pairs)
        
        # 2. Xác định thiết bị thực tế (Nếu self.model.device là 'meta', hãy đổi thành 'cuda' hoặc 'cpu')
        device = self.model.device
        if str(device) == "meta":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 3. Khởi tạo các tensor trực tiếp trên thiết bị thực tế
        input_ids = torch.tensor([[t[0] for t in token_pairs]], device=device)
        attention_mask = torch.tensor([[bool(w[1]) for w in token_pairs]], device=device, dtype=torch.bool)
        
        # 4. Tự tạo token_type_ids (0 đại diện cho văn bản) khớp với số lượng token
        token_type_ids = torch.zeros((1, seq_len), dtype=torch.long, device=device)
        
        # 5. ĐÂY LÀ CHÌA KHÓA: Tạo cache_position thực tế chạy từ 0 đến seq_len-1
        cache_position = torch.arange(seq_len, dtype=torch.long, device=device)

        # 6. Ép mô hình về eval và chạy trong inference_mode
        self.model.eval()
        with torch.inference_mode():
            outputs = self.model.model(
                input_ids=input_ids, 
                attention_mask=attention_mask, 
                token_type_ids=token_type_ids,
                cache_position=cache_position, # Ép mô hình dùng cache thực, bỏ qua thiết bị meta
                output_hidden_states=True
            )
            hidden_states = outputs.hidden_states
            del outputs
            
        return hidden_states, attention_mask

```

**What this fixes:**
- `self.model.eval()` - prevents training-mode token_type_ids requirement
- `token_type_ids = torch.zeros(...)` - provides explicit tensor instead of letting model create from meta tensors
- `cache_position = torch.arange(...)` - forces cache position onto real GPU device
- `torch.inference_mode()` - optimizes memory for inference-only text encoding
- Device fallback from `meta` to `cuda` - handles meta device edge case

---

## Step 6: Preprocess Dataset

```bash
cd ~/train_lora/LTX-2/packages/ltx-trainer

python scripts/process_dataset.py dataset.json \
    --resolution-buckets "960x544x49;960x544x97" \
    --model-path ~/models/ltx-2.3-22b-dev.safetensors \
    --text-encoder-path ~/models/gemma-3-12b-it-qat \
    --lora-trigger "GESTX" \
    --output-dir preprocessed_data/
```

**What this does:**
- Loads Gemma text encoder, encodes all captions (with "GESTX" trigger prepended) into text embeddings
- Loads LTX VAE (bundled inside the dev model), encodes all video clips into compressed latent representations
- Resolution buckets: `960x544x49` (~2s at 25fps) and `960x544x97` (~4s at 25fps) handle different clip lengths
- Saves everything to `preprocessed_data/` (latents + conditions)

Expected output:
```
Processing captions 100% 21/21
Processed 21 captions -> preprocessed_data/conditions
Processing videos 100% 21/21
Processed 21 videos -> preprocessed_data/latents
Dataset preprocessing complete!
```

---

## Step 7: Create Training Config

```bash
cat > ~/train_lora/LTX-2/packages/ltx-trainer/ltx2_motion_style_lora.yaml << 'EOF'
model:
  model_path: "/home/max/models/ltx-2.3-22b-dev.safetensors"
  text_encoder_path: "/home/max/models/gemma-3-12b-it-qat"
  training_mode: "lora"
  load_checkpoint: null

lora:
  rank: 32
  alpha: 32
  dropout: 0.0
  target_modules:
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
  with_audio: false

optimization:
  learning_rate: 1e-4
  steps: 1000
  batch_size: 1
  gradient_accumulation_steps: 1
  max_grad_norm: 1.0
  optimizer_type: "adamw"
  scheduler_type: "linear"
  scheduler_params: {}
  enable_gradient_checkpointing: true

acceleration:
  mixed_precision_mode: "bf16"
  quantization: null
  load_text_encoder_in_8bit: false

data:
  preprocessed_data_root: "preprocessed_data/"
  num_dataloader_workers: 2

validation:
  prompts:
    - "GESTX An adult man speaking naturally, natural body movements, realistic gestures, looking at the camera"
  negative_prompt: "worst quality, inconsistent motion, blurry, jittery, distorted, static, frozen"
  images: null
  video_dims: [576, 576, 89]
  frame_rate: 25.0
  seed: 42
  inference_steps: 30
  interval: 250
  guidance_scale: 4.0

wandb:
  enabled: false
EOF
```

**Key config decisions:**
- `training_mode: "lora"` - standard LoRA, NOT IC-LoRA
- `with_audio: false` - audio handled separately by inference pipeline
- `target_modules` - video-only (excludes audio attention/FFN layers)
- `first_frame_conditioning_p: 0.5` - matches inference setup
- `quantization: null` - full BF16 (requires ~64GB VRAM free)
- Set `quantization: "int8-quanto"` if VRAM is limited

---

## Step 8: Run Training

```bash
cd ~/train_lora/LTX-2/packages/ltx-trainer

# Kill other GPU processes if needed to free VRAM
nvidia-smi  # check what's running

# Start training
python scripts/train.py ltx2_motion_style_lora.yaml
```

**Expected output:**
```
Training 1000/1000 ━━━━━━━━━━━━━━━━━━━━ Loss: 0.1824 | LR: 1.00e-05
Lora weights for step 1000 saved in checkpoints/lora_weights_step_01000.safetensors
Total time: 122.6 minutes
Peak GPU memory: 63.81 GB
```

**Output files:**
```
checkpoints/lora_weights_step_01000.safetensors  # final LoRA
samples/                                          # validation videos at steps 0/250/500/750/1000
```

**Tip:** Run in `screen` or `tmux` to survive SSH disconnections:
```bash
screen -S train
python scripts/train.py ltx2_motion_style_lora.yaml
# Ctrl+A then D to detach
# screen -r train to reattach
```

---

## Step 9: Deploy to ComfyUI

```bash
# Copy LoRA to ComfyUI
cp ~/train_lora/LTX-2/packages/ltx-trainer/checkpoints/lora_weights_step_01000.safetensors \
    /home/max/ComfyUI/models/loras/motion_style_gestx.safetensors
```

In your ComfyUI workflow:
1. Add a **LoRA Loader** node
2. Select `motion_style_gestx.safetensors`
3. Set strength to **0.6-0.7** (adjust up/down based on results)
4. Update prompt: `GESTX An adult man speaking naturally, natural body movements, realistic gestures, looking at the camera`
5. Use your normal first frame + last frame + audio pipeline
6. Generate at your normal resolution and duration

**Note:** The LoRA was trained on BF16 but works with your FP8 inference model. No conversion needed.

---

## Troubleshooting Reference

| Problem | Fix |
|---|---|
| `safetensors_rust.SafetensorError: invalid JSON in header` | Model file corrupt. Delete and re-download. Check with `xxd file.safetensors \| head -3` |
| `Gemma model path is not a directory` | Text encoder must be a HuggingFace directory, not a single .safetensors file |
| `token_type_ids is required` | Apply the base_encoder.py patch from Step 5 |
| `Cannot copy out of meta tensor` | Apply the base_encoder.py patch from Step 5 |
| `CUDA out of memory` | Kill other GPU processes, or set `quantization: "int8-quanto"` in config |
| `resolution not divisible by 32` | Pad videos (e.g., 1080 to 1088 height) |
| `Extra data in JSON` | dataset.json must be JSON array `[{...}, {...}]`, not JSONL |
| `not in the subpath of` | Use relative paths in dataset.json, symlink dataset directory |
| Validation videos are 576x576 / 3s | Normal. Validation uses config's `video_dims`. Real output uses your inference pipeline |
