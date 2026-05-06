import argparse
import json
import math
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LLAVA_DQ_DEFAULT = _REPO_ROOT / "LLaVA-RadbiuldDQ"
_LLAVA_WEIGHT_DEFAULT = _REPO_ROOT / "LLaVARadWeight"
PROJECT_ROOT = os.environ.get("MEDEVALKIT_ROOT", str(_REPO_ROOT))
LLAVA_DQ_ROOT = os.environ.get("LLAVA_DQ_ROOT", str(_LLAVA_DQ_DEFAULT))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if LLAVA_DQ_ROOT not in sys.path:
    sys.path.insert(0, LLAVA_DQ_ROOT)

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize per-layer visual patch PCA and text-patch similarity for LLaVA-Rad."
    )
    _def_weight = str(_LLAVA_WEIGHT_DEFAULT)
    _def_base = str(_LLAVA_WEIGHT_DEFAULT / "vicuna-7b-v1.5")
    parser.add_argument("--model_path", type=str, default=_def_weight)
    parser.add_argument(
        "--model_base",
        type=str,
        default=_def_base,
    )
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--system", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="./viz_outputs/pca")
    parser.add_argument("--conv_mode", type=str, default="v1")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    return parser.parse_args()


def build_prompt(user_prompt: str, system_prompt: str, conv_mode: str) -> str:
    if DEFAULT_IMAGE_TOKEN not in user_prompt:
        user_prompt = DEFAULT_IMAGE_TOKEN + "\n" + user_prompt
    merged_prompt = f"{system_prompt}\n{user_prompt}" if system_prompt else user_prompt
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], merged_prompt)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def preprocess_inputs(tokenizer, image_processor, model, image_path: str, prompt_text: str):
    image = Image.open(image_path).convert("RGB")
    image_tensor = process_images([image], image_processor, model.config).to(model.device, dtype=torch.float16)
    input_ids = tokenizer_image_token(
        prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(model.device)
    return image, image_tensor, input_ids


@torch.inference_mode()
def generate_answer(model, tokenizer, input_ids, image_tensor, max_new_tokens, temperature, top_p):
    output_ids = model.generate(
        input_ids=input_ids,
        images=image_tensor,
        do_sample=temperature > 0,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        use_cache=True,
    )
    generated = tokenizer.batch_decode(
        output_ids[:, input_ids.shape[1]:], skip_special_tokens=True
    )[0].strip()
    return generated


def patch_grid_size(num_patches: int):
    side = int(math.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError(f"num_patches={num_patches} is not a square number.")
    return side


def pca_to_rgb(patch_features: torch.Tensor) -> torch.Tensor:
    x = patch_features.float()
    x = x - x.mean(dim=0, keepdim=True)
    q = min(3, x.shape[0], x.shape[1])
    if q < 1:
        raise ValueError("Invalid patch feature size for PCA.")
    u, s, _ = torch.pca_lowrank(x, q=q)
    proj = u[:, :q] * s[:q]
    if q < 3:
        pad = torch.zeros((proj.shape[0], 3 - q), device=proj.device, dtype=proj.dtype)
        proj = torch.cat([proj, pad], dim=1)
    rgb = proj[:, :3]
    rgb_min = rgb.min(dim=0, keepdim=True).values
    rgb_max = rgb.max(dim=0, keepdim=True).values
    rgb = (rgb - rgb_min) / (rgb_max - rgb_min + 1e-8)
    return rgb.clamp(0, 1)


@torch.inference_mode()
def get_text_embedding(model, tokenizer, text: str) -> torch.Tensor:
    tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    token_ids = tokens["input_ids"].to(model.device)
    embeds = model.get_model().embed_tokens(token_ids).squeeze(0)
    return torch.nn.functional.normalize(embeds.mean(dim=0), dim=0)


def cosine_similarity_map(layer_features: torch.Tensor, text_emb: torch.Tensor):
    feats = torch.nn.functional.normalize(layer_features.float(), dim=-1)
    sims = feats @ text_emb.float()
    sims = (sims - sims.min()) / (sims.max() - sims.min() + 1e-8)
    return sims


def visualize_layer(
    image: Image.Image,
    layer_idx: int,
    layer_features: torch.Tensor,
    text_similarity: torch.Tensor,
    save_path: Path,
):
    num_patches = layer_features.shape[0]
    side = patch_grid_size(num_patches)

    rgb = pca_to_rgb(layer_features).cpu().reshape(side, side, 3).numpy()
    heat = text_similarity.cpu().reshape(side, side).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(rgb)
    axes[1].set_title(f"Layer {layer_idx} Patch PCA (RGB)")
    axes[1].axis("off")

    hm = axes[2].imshow(heat, cmap="inferno")
    axes[2].set_title(f"Layer {layer_idx} Text-Patch Similarity")
    axes[2].axis("off")
    fig.colorbar(hm, ax=axes[2], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def extract_local_projected_features(model, image_tensor):
    base_model = model.get_model()
    vision_tower = base_model.get_vision_tower()
    local_visual_patch_list = vision_tower(image_tensor)
    local_projected = [proj(feat) for proj, feat in zip(base_model.mm_projectors, local_visual_patch_list)]
    return local_projected


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=args.model_path,
        model_base=args.model_base,
        model_name="llavarad",
        load_8bit=False,
        load_4bit=False,
        device_map="auto",
    )

    prompt_text = build_prompt(args.prompt, args.system, args.conv_mode)
    image, image_tensor, input_ids = preprocess_inputs(
        tokenizer, image_processor, model, args.image_path, prompt_text
    )

    answer = generate_answer(
        model,
        tokenizer,
        input_ids,
        image_tensor,
        args.max_new_tokens,
        args.temperature,
        args.top_p,
    )
    text_emb = get_text_embedding(model, tokenizer, answer)

    local_projected_features = extract_local_projected_features(model, image_tensor)

    saved_files = []
    for i, layer_feat in enumerate(local_projected_features):
        # layer_feat: [B, NumPatches, Hidden], use first sample
        patch_feat = layer_feat[0].detach()
        sim = cosine_similarity_map(patch_feat, text_emb)
        file_path = out_dir / f"layer_{i:02d}_pca_similarity.png"
        visualize_layer(image, i, patch_feat, sim, file_path)
        saved_files.append(str(file_path))

    metadata = {
        "image_path": args.image_path,
        "prompt": args.prompt,
        "generated_answer": answer,
        "num_layers_visualized": len(saved_files),
        "files": saved_files,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
