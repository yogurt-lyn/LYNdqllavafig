import torch
import os
import sys
import json
import math
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
_REPO_ROOT = Path(__file__).resolve().parents[2]
_LLAVA_DQ_DEFAULT = _REPO_ROOT / "LLaVA-RadbiuldDQ"
LLAVA_DQ_ROOT = os.environ.get("LLAVA_DQ_ROOT", str(_LLAVA_DQ_DEFAULT))
if LLAVA_DQ_ROOT not in sys.path:
    sys.path.insert(0, LLAVA_DQ_ROOT)

# export CUDA_HOME=/usr/local/cuda-11.8
# export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH
# export PATH=/usr/local/cuda-11.8/bin:$PATH

# from LLaVARad.llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
# from LLaVARad.llava.conversation import conv_templates, SeparatorStyle
# from LLaVARad.llava.model.builder import load_pretrained_model
# from LLaVARad.llava.utils import disable_torch_init
# from LLaVARad.llava.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria, process_images

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria, process_images

class Llava:
    def __init__(self, model_path, args):
        super().__init__()
        
        print(f"Loading LLaVA-Rad model from: {model_path}")
        _default_mb = _REPO_ROOT / "LLaVARadWeight" / "vicuna-7b-v1.5"
        model_base = os.environ.get("LLAVA_RAD_VICUNA_BASE", str(_default_mb))
        
        disable_torch_init()

        try:

            self.tokenizer, self.model, self.image_processor, self.context_len = load_pretrained_model(
                model_path=model_path,
                model_base=model_base,
                model_name="llavarad",
                load_8bit=False,
                load_4bit=False,
                device_map="auto"
            )
            print("LLaVA-Rad model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            import traceback
            traceback.print_exc()
            raise
        

        self.temperature = args.temperature
        self.top_p = args.top_p
        self.repetition_penalty = args.repetition_penalty
        self.max_new_tokens = args.max_new_tokens
        

        self.conv_mode = "v1"

    def process_messages(self, messages):
        # 1. 构建 Prompt
        system_msg = messages.get("system", "")
        user_msg = messages.get("prompt", "")
        
        # 确保 prompt 中有 <image> 占位符，否则 prepare_inputs_labels_for_multimodal 可能不会处理图像
        if DEFAULT_IMAGE_TOKEN not in user_msg:
            user_msg = DEFAULT_IMAGE_TOKEN + "\n" + user_msg
            
        full_prompt = f"{system_msg}\n{user_msg}" if system_msg else user_msg

        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], full_prompt)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()

        # 2. 处理图像
        image_tensor = None
        if "images" in messages:
            images = messages["images"]
            if not isinstance(images, list): images = [images]
            images = [img if isinstance(img, Image.Image) else Image.open(img).convert('RGB') for img in images]
            
            # 使用模型对应的 image_processor
            image_tensor = process_images(images, self.image_processor, self.model.config)
            image_tensor = image_tensor.to(self.model.device, dtype=torch.float16)

        # 3. 转化为 Input IDs
        input_ids = tokenizer_image_token(
            prompt_text, 
            self.tokenizer, 
            IMAGE_TOKEN_INDEX, 
            return_tensors='pt'
        ).unsqueeze(0).to(self.model.device)

        return {
            'input_ids': input_ids,
            'images': image_tensor
        }
    
    # def process_messages(self, messages):

    #     prompt = ""
    #     images = None
        

    #     if "system" in messages:
    #         prompt = messages["system"]
        

    #     if "prompt" in messages:
    #         if prompt:
    #             prompt = prompt + "\n" + messages["prompt"]
    #         else:
    #             prompt = messages["prompt"]
        

    #     if "images" in messages:
    #         images = messages["images"]
    #         if not isinstance(images, list):
    #             images = [images]
    #         images = [img if isinstance(img, Image.Image) else Image.open(img).convert('RGB') for img in images]
        
    #     else:
    #         images = None
        
    #     conv = conv_templates[self.conv_mode].copy()



        # if images:

        #     if len(images) == 1:
        #         image_tokens = DEFAULT_IMAGE_TOKEN
        #     else:
        #         image_tokens = "".join([DEFAULT_IMAGE_TOKEN] * len(images))
            
        #     if prompt:
        #         is_token_present=prompt.strip().startswith(DEFAULT_IMAGE_TOKEN)

        #         if is_token_present:
        #             query = prompt
        #         else:
        #             query = query = f"{image_tokens}\n{prompt}"

        #     else:
        #         query = image_tokens
        # else:
        #     query = prompt if prompt else ""

        # print(query)
        # 1. 构建 Prompt
        # system_msg = messages.get("system", "")
        # user_msg = messages.get("prompt", "")
        
        # # 确保 prompt 中有 <image> 占位符，否则 prepare_inputs_labels_for_multimodal 可能不会处理图像
        # if DEFAULT_IMAGE_TOKEN not in user_msg:
        #     user_msg = DEFAULT_IMAGE_TOKEN + "\n" + user_msg
            
        # query = f"{system_msg}\n{user_msg}" if system_msg else user_msg

        # conv.append_message(conv.roles[0], query)
        # conv.append_message(conv.roles[1], None)
        # prompt_text = conv.get_prompt()
        
        # if images:

        #     image_tensor = process_images(images, self.image_processor, self.model.config)
        #     if type(image_tensor) is list:
        #         image_tensor = [image.to(self.model.device, dtype=torch.float16) for image in image_tensor]
        #     else:
        #         image_tensor = image_tensor.to(self.model.device, dtype=torch.float16)
        # else:
        #     image_tensor = None
        
        # input_ids = tokenizer_image_token(
        #     prompt_text, 
        #     self.tokenizer, 
        #     IMAGE_TOKEN_INDEX, 
        #     return_tensors='pt'
        # ).unsqueeze(0).to(self.model.device)
        
        # return {
        #     'input_ids': input_ids,
        #     'images': image_tensor
        # }
    
    def generate_output(self, messages):
        """生成输出"""
        inputs = self.process_messages(messages)
        Images=inputs['images']
        # print(Images.shape)
        
       #######一堆调试代码#########
        # 生成参数
        generation_kwargs = {
            "input_ids": inputs['input_ids'],
            "images": inputs['images'],
            "do_sample": True if self.temperature > 0 else False,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "max_new_tokens": self.max_new_tokens,  # 使用原始值，不调整
            "use_cache": True
            # "stopping_criteria": [stopping_criteria],
        }
        
        # 生成输出
        with torch.inference_mode():
            try:
                output_ids = self.model.generate(**generation_kwargs)
            except Exception as e:
                print(f"生成失败: {e}")
                # if total_input_length > max_context_len:
                #     return f"错误: 输入序列长度({total_input_length})超过模型最大上下文长度({max_context_len})。请减少图片数量或缩短prompt。"
                raise
        
        # 解码输出（跳过输入token）
        generated_text = self.tokenizer.batch_decode(
            output_ids[:, inputs['input_ids'].shape[1]:], 
            skip_special_tokens=True
        )[0]
        
        # # 移除停止词（如果存在）
        # if generated_text.endswith(stop_str):
        #     generated_text = generated_text[:-len(stop_str)].strip()
        
        return generated_text.strip()
    
    def generate_outputs(self, messages_list):
        """批量生成输出"""
        results = []
        for messages in messages_list:
            result = self.generate_output(messages)
            results.append(result)
        return results

    def _patch_grid_size(self, num_patches):
        side = int(math.sqrt(num_patches))
        if side * side != num_patches:
            raise ValueError(f"num_patches={num_patches} is not a square number.")
        return side

    def _pca_to_rgb(self, patch_features):
        x = patch_features.detach().float()
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x - x.mean(dim=0, keepdim=True)
        # If all patch vectors collapse to (near) constant, return zero map instead of unstable PCA.
        if torch.allclose(x.std(dim=0, unbiased=False), torch.zeros_like(x.std(dim=0, unbiased=False)), atol=1e-8):
            proj = torch.zeros((x.shape[0], 3), device="cpu", dtype=torch.float32)
            return proj
        q = min(3, x.shape[0], x.shape[1])
        if q < 1:
            raise ValueError("Invalid patch feature size for PCA.")

        # For ill-conditioned matrices, CUDA SVD may fail to converge.
        # Move to CPU float32 and add tiny jitter retry for robustness.
        x_cpu = x.to(device="cpu", dtype=torch.float32)
        proj = None
        try:
            u, s, _ = torch.pca_lowrank(x_cpu, q=q)
            proj = u[:, :q] * s[:q]
        except Exception:
            try:
                jitter = 1e-6 * torch.randn_like(x_cpu)
                u, s, _ = torch.pca_lowrank(x_cpu + jitter, q=q)
                proj = u[:, :q] * s[:q]
            except Exception:
                # Stable fallback: covariance eigendecomposition.
                cov = torch.matmul(x_cpu.T, x_cpu) / max(x_cpu.shape[0] - 1, 1)
                evals, evecs = torch.linalg.eigh(cov)
                top = torch.argsort(evals, descending=True)[:q]
                comps = evecs[:, top]
                proj = torch.matmul(x_cpu, comps)

        if q < 3:
            pad = torch.zeros((proj.shape[0], 3 - q), device=proj.device, dtype=proj.dtype)
            proj = torch.cat([proj, pad], dim=1)
        rgb = proj[:, :3]
        rgb_min = rgb.min(dim=0, keepdim=True).values
        rgb_max = rgb.max(dim=0, keepdim=True).values
        rgb = (rgb - rgb_min) / (rgb_max - rgb_min + 1e-8)
        return rgb.clamp(0, 1)

    @torch.inference_mode()
    def _text_embedding(self, text):
        toks = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        embed_tokens = self.model.get_model().embed_tokens
        embed_device = embed_tokens.weight.device
        token_ids = toks["input_ids"].to(embed_device)
        emb = embed_tokens(token_ids).squeeze(0)
        return torch.nn.functional.normalize(emb.mean(dim=0), dim=0)

    @torch.inference_mode()
    def _text_token_embeddings(self, text):
        toks = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        embed_tokens = self.model.get_model().embed_tokens
        embed_device = embed_tokens.weight.device
        token_ids = toks["input_ids"].to(embed_device)
        emb = embed_tokens(token_ids).squeeze(0)
        emb = torch.nan_to_num(emb.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        return torch.nn.functional.normalize(emb, dim=-1)

    def _cosine_similarity_map(self, layer_features, text_emb):
        feats_raw = torch.nan_to_num(layer_features.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        feats = torch.nn.functional.normalize(feats_raw, dim=-1)
        text_vec = text_emb.to(device=feats.device, dtype=feats.dtype)
        sims = feats @ text_vec
        sims = torch.nan_to_num(sims, nan=0.0, posinf=0.0, neginf=0.0)
        sims = (sims - sims.min()) / (sims.max() - sims.min() + 1e-8)
        return sims

    @torch.inference_mode()
    def _extract_local_projected_features(self, image_tensor):
        base_model = self.model.get_model()
        vision_tower = base_model.get_vision_tower()
        local_visual_patch_list = vision_tower(image_tensor)
        local_projected_features = [
            proj(patch) for proj, patch in zip(base_model.mm_projectors, local_visual_patch_list)
        ]
        return local_projected_features

    @torch.inference_mode()
    def _extract_global_projected_features(self, image_tensor):
        base_model = self.model.get_model()
        vision_tower = base_model.get_vision_tower()
        visual_patch_list = vision_tower(image_tensor)
        global_visual_patch = visual_patch_list[-1]
        global_projected_features = base_model.mm_projector_global(global_visual_patch)
        # Keep output format aligned with local path: list of layer tensors.
        return [global_projected_features]


    def _save_pca_figure(self, image_pil, layer_idx, patch_features, text_similarity, save_path):
        num_patches = patch_features.shape[0]
        side = self._patch_grid_size(num_patches)

        rgb = self._pca_to_rgb(patch_features).cpu().reshape(side, side, 3).numpy()
        heat = text_similarity.cpu().reshape(side, side).numpy()

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(image_pil)
        axes[0].set_title("Input Image")
        axes[0].axis("off")

        axes[1].imshow(rgb)
        axes[1].set_title(f"Layer {layer_idx} Patch PCA (RGB)")
        axes[1].axis("off")

        hm = axes[2].imshow(heat, cmap="viridis")
        axes[2].set_title(f"Layer {layer_idx} Text-Patch Similarity")
        axes[2].axis("off")
        fig.colorbar(hm, ax=axes[2], fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def _cknna(self, feats_A, feats_B, topk=10):
        n = min(feats_A.shape[0], feats_B.shape[0])
        if n < 3:
            return None
        k = min(topk, n - 1)
        if k < 2:
            return None

        A = feats_A[:n]
        B = feats_B[:n]
        A = torch.nan_to_num(A.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        B = torch.nan_to_num(B.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        A = torch.nn.functional.normalize(A, dim=-1)
        B = torch.nn.functional.normalize(B, dim=-1)

        K = A @ A.T
        L = B @ B.T
        K_hat = K.clone().fill_diagonal_(float("-inf"))
        L_hat = L.clone().fill_diagonal_(float("-inf"))

        _, topk_K_indices = torch.topk(K_hat, k, dim=1)
        _, topk_L_indices = torch.topk(L_hat, k, dim=1)

        mask_K = torch.zeros(n, n, device=A.device).scatter_(1, topk_K_indices, 1.0)
        mask_L = torch.zeros(n, n, device=A.device).scatter_(1, topk_L_indices, 1.0)
        mask = mask_K * mask_L

        def hsic_unbiased(X, Y):
            m = X.shape[0]
            X_tilde = X.clone().fill_diagonal_(0)
            Y_tilde = Y.clone().fill_diagonal_(0)
            hsic_val = (
                (torch.sum(X_tilde * Y_tilde.T))
                + (torch.sum(X_tilde) * torch.sum(Y_tilde) / ((m - 1) * (m - 2)))
                - (2 * torch.sum(torch.mm(X_tilde, Y_tilde)) / (m - 2))
            )
            hsic_val /= m * (m - 3)
            return hsic_val

        sim_kl = hsic_unbiased(mask * K, mask * L)
        sim_kk = hsic_unbiased(mask * K, mask * K)
        sim_ll = hsic_unbiased(mask * L, mask * L)
        score = sim_kl / (torch.sqrt(sim_kk * sim_ll) + 1e-6)
        score = torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
        return float(score.item())

    def _save_cknna_figure(self, cknna_scores, save_path):
        labels = [str(x["layer"]) for x in cknna_scores]
        values = [x["cknna"] for x in cknna_scores]
        fig, ax = plt.subplots(1, 1, figsize=(7, 4))
        ax.bar(labels, values, color="#4c72b0")
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Layer")
        ax.set_ylabel("CKNNA")
        ax.set_title("Layer-wise CKNNA")
        fig.tight_layout()
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def _patchwise_cknna_scores(self, patch_feats, text_token_embs, topk=10):
        """
        Patch-level CKNNA-style score:
        1) Build text-conditioned patch features via token attention.
        2) Compare kNN neighborhoods in patch space vs text-conditioned patch space.
        3) Score each patch by neighborhood-overlap ratio in [0, 1].
        """
        feats = torch.nan_to_num(patch_feats.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        text = torch.nan_to_num(text_token_embs.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        text = torch.nn.functional.normalize(text, dim=-1)

        n = feats.shape[0]
        if n < 3:
            return None
        k = min(topk, n - 1)
        if k < 1:
            return None

        # Text-conditioned representation for each patch (same N as patches).
        token_sim = feats @ text.T
        token_w = torch.softmax(token_sim, dim=-1)
        text_cond_feats = token_w @ text
        text_cond_feats = torch.nn.functional.normalize(text_cond_feats, dim=-1)

        K = feats @ feats.T
        L = text_cond_feats @ text_cond_feats.T
        K_hat = K.clone().fill_diagonal_(float("-inf"))
        L_hat = L.clone().fill_diagonal_(float("-inf"))

        _, nn_K = torch.topk(K_hat, k, dim=1)
        _, nn_L = torch.topk(L_hat, k, dim=1)

        mask_K = torch.zeros(n, n, device=feats.device).scatter_(1, nn_K, 1.0)
        mask_L = torch.zeros(n, n, device=feats.device).scatter_(1, nn_L, 1.0)

        overlap = (mask_K * mask_L).sum(dim=1) / float(k)
        overlap = torch.nan_to_num(overlap, nan=0.0, posinf=0.0, neginf=0.0)
        return overlap

    def _save_patchwise_cknna_heatmap(self, layer_id, patch_scores, save_path):
        side = self._patch_grid_size(patch_scores.shape[0])
        heat = patch_scores.detach().cpu().reshape(side, side).numpy()
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        hm = ax.imshow(heat, cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(f"Layer {layer_id} Patch-wise CKNNA")
        ax.axis("off")
        fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)


    def _save_sample_pca(self, messages, generated_text, sample_idx, pca_output_dir):
        if "images" not in messages:
            return
        images = messages["images"]
        if not isinstance(images, list):
            images = [images]
        image_pil = images[0] if isinstance(images[0], Image.Image) else Image.open(images[0]).convert("RGB")

        inputs = self.process_messages(messages)
        image_tensor = inputs["images"]
        visual_source = os.environ.get("PCA_VISUAL_SOURCE", "global").strip().lower()
        if visual_source == "local":
            selected_features = self._extract_local_projected_features(image_tensor)
        else:
            selected_features = self._extract_global_projected_features(image_tensor)
        text_emb = self._text_embedding(generated_text)
        text_token_embs = self._text_token_embeddings(generated_text)
        cknna_topk = int(os.environ.get("CKNNA_TOPK", "10"))
        enable_pca_viz = os.environ.get("ENABLE_PCA_VIZ", "False") == "True"
        enable_cknna_viz = os.environ.get("ENABLE_CKNNA_VIZ", "False") == "True"

        selected_layers = getattr(self.model.get_model().config, "mm_vision_select_layer", None)
        if isinstance(selected_layers, int):
            selected_layers = [selected_layers]
        if not isinstance(selected_layers, list):
            selected_layers = list(range(len(selected_features)))
        if visual_source == "global":
            selected_layers = ["global"]

        layer_filter_env = os.environ.get("PCA_LAYER_IDS", "").strip()
        if layer_filter_env:
            layer_filter = {
                int(x.strip()) for x in layer_filter_env.split(",") if x.strip() != ""
            }
        else:
            layer_filter = None

        sample_dir = Path(pca_output_dir) / f"sample_{sample_idx:05d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        files = []
        cknna_scores = []
        patchwise_cknna = []
        for layer_id, layer_feat in zip(selected_layers, selected_features):
            if layer_filter is not None and layer_id != "global" and layer_id not in layer_filter:
                continue
            patch_feat = layer_feat[0].detach()
            if enable_pca_viz:
                sim = self._cosine_similarity_map(patch_feat, text_emb)
                save_path = sample_dir / f"layer_{layer_id}_pca_similarity.png"
                self._save_pca_figure(image_pil, layer_id, patch_feat, sim, str(save_path))
                files.append(str(save_path))
            if enable_cknna_viz:
                text_feats = text_token_embs.to(device=patch_feat.device, dtype=patch_feat.dtype)
                score = self._cknna(patch_feat, text_feats, topk=cknna_topk)
                if score is not None:
                    cknna_scores.append({"layer": layer_id, "cknna": score})
                patch_scores = self._patchwise_cknna_scores(patch_feat, text_feats, topk=cknna_topk)
                if patch_scores is not None:
                    patch_fig = sample_dir / f"layer_{layer_id}_cknna_patchmap.png"
                    self._save_patchwise_cknna_heatmap(layer_id, patch_scores, str(patch_fig))
                    files.append(str(patch_fig))
                    patchwise_cknna.append(
                        {
                            "layer": layer_id,
                            "mean_patch_cknna": float(patch_scores.mean().item()),
                            "min_patch_cknna": float(patch_scores.min().item()),
                            "max_patch_cknna": float(patch_scores.max().item()),
                        }
                    )

        if enable_cknna_viz and len(cknna_scores) > 0:
            cknna_fig = sample_dir / "cknna_layer_scores.png"
            self._save_cknna_figure(cknna_scores, str(cknna_fig))
            files.append(str(cknna_fig))
            with open(sample_dir / "cknna_scores.json", "w", encoding="utf-8") as f:
                json.dump(cknna_scores, f, ensure_ascii=False, indent=2)

        metadata = {
            "sample_idx": sample_idx,
            "prompt": messages.get("prompt", ""),
            "generated_response": generated_text,
            "num_layers_visualized": len(files),
            "cknna_scores": cknna_scores,
            "patchwise_cknna": patchwise_cknna,
            "files": files,
        }
        with open(sample_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def generate_outputs_with_pca(self, messages_list, pca_output_dir, pca_max_samples=8, sample_start_idx=0):
        results = []
        for idx, messages in enumerate(messages_list):
            global_idx = sample_start_idx + idx
            response = self.generate_output(messages)
            results.append(response)
            if global_idx < pca_max_samples:
                try:
                    self._save_sample_pca(messages, response, global_idx, pca_output_dir)
                except Exception as exc:
                    print(f"[PCA_VIZ] sample={global_idx} failed: {exc}")
        return results
    

     # # ========== 增强的调试：详细检查输入序列长度 ==========
        # input_ids_len = inputs['input_ids'].shape[1]
        
        # # 更准确地获取图片数量
        # if "images" in messages:
        #     num_images = len(messages["images"]) if isinstance(messages["images"], list) else 1
        # elif "image" in messages:
        #     num_images = 1
        # else:
        #     num_images = 0
        
        # # 获取模型的最大上下文长度
        # max_context_len = getattr(self.model.config, 'max_position_embeddings', None) or \
        #                  getattr(self.model.config, 'max_sequence_length', None) or \
        #                  getattr(self.model.config, 'tokenizer_model_max_length', None) or \
        #                  self.context_len if hasattr(self, 'context_len') else 4096
        
        # # 详细计算图片特征占用的token数量
        # image_tokens_count = 0
        # num_patches_per_image = 0
        # image_shape_info = "N/A"
        
        # if inputs['images'] is not None:
        #     try:
        #         vision_tower = self.model.get_vision_tower()
                
        #         # 获取图片的实际 shape
        #         if isinstance(inputs['images'], list):
        #             image_shape_info = f"List of {len(inputs['images'])} tensors"
        #             if len(inputs['images']) > 0:
        #                 first_img_shape = inputs['images'][0].shape if hasattr(inputs['images'][0], 'shape') else "N/A"
        #                 image_shape_info += f", first shape: {first_img_shape}"
        #         else:
        #             image_shape_info = str(inputs['images'].shape)
                
        #         # 获取 num_patches
        #         if vision_tower is not None:
        #             # 尝试多种方式获取 num_patches
        #             if hasattr(vision_tower, 'num_patches'):
        #                 num_patches_per_image = vision_tower.num_patches
        #             elif hasattr(vision_tower, 'vision_tower') and hasattr(vision_tower.vision_tower, 'num_patches'):
        #                 num_patches_per_image = vision_tower.vision_tower.num_patches
        #             else:
        #                 # 尝试从图片 shape 推断
        #                 if isinstance(inputs['images'], list) and len(inputs['images']) > 0:
        #                     img_tensor = inputs['images'][0]
        #                     if hasattr(img_tensor, 'shape') and len(img_tensor.shape) >= 2:
        #                         # 假设 shape 是 [batch, num_patches, hidden_dim] 或类似
        #                         num_patches_per_image = img_tensor.shape[1] if img_tensor.shape[1] > 0 else 0
        #                 elif hasattr(inputs['images'], 'shape'):
        #                     if len(inputs['images'].shape) >= 2:
        #                         num_patches_per_image = inputs['images'].shape[1] if inputs['images'].shape[1] > 0 else 0
                    
        #             # 计算总图片 token 数量
        #             if isinstance(inputs['images'], list):
        #                 image_tokens_count = len(inputs['images']) * num_patches_per_image
        #             else:
        #                 if inputs['images'].ndim >= 2:
        #                     # 检查是否是 batch 维度
        #                     if inputs['images'].shape[0] > 1:
        #                         image_tokens_count = inputs['images'].shape[0] * num_patches_per_image
        #                     else:
        #                         image_tokens_count = num_patches_per_image
        #                 else:
        #                     image_tokens_count = num_patches_per_image
                            
        #         else:
        #             # 如果无法获取 vision_tower，使用估算值
        #             num_patches_per_image = 1369  # 基于之前的调试输出
        #             image_tokens_count = num_images * num_patches_per_image
        #             print(f"Warning: 无法获取 vision_tower，使用估算值: {num_patches_per_image} tokens/图片")
                    
        #     except Exception as e:
        #         # 如果无法获取，使用估算值
        #         num_patches_per_image = 1369
        #         image_tokens_count = num_images * num_patches_per_image
        #         print(f"Warning: 获取图片 token 数量时出错: {e}")
        #         print(f"使用估算值: {num_patches_per_image} tokens/图片")
        
        # # 计算文本 prompt 的 token 数量（不包括图片占位符）
        # # 统计 prompt 中的 <image> token 数量
        # prompt_text = ""
        # if "prompt" in messages:
        #     prompt_text = messages["prompt"]
        
        # # 计算总输入长度
        # total_input_length = input_ids_len + image_tokens_count
        
        # # 详细打印调试信息
        # print(f"\n{'='*70}")
        # print(f"输入序列长度详细分析")
        # print(f"{'='*70}")
        # print(f"图片信息:")
        # print(f"   图片数量: {num_images}")
        # print(f"   图片 tensor shape: {image_shape_info}")
        # print(f"   每张图片的 patches 数量: {num_patches_per_image}")
        # print(f"   图片特征总 token 数量: {image_tokens_count}")
        # print(f"   平均每张图片占用: {image_tokens_count // num_images if num_images > 0 else 0} tokens")
        # print(f"")
        # print(f"文本信息:")
        # print(f"   文本 token 数量 (input_ids): {input_ids_len}")
        # if prompt_text:
        #     prompt_words = len(prompt_text.split())
        #     print(f"   Prompt 文本长度: {len(prompt_text)} 字符, ~{prompt_words} 单词")
        # print(f"")
        # print(f"总长度统计:")
        # print(f"   总输入长度: {total_input_length} tokens")
        # print(f"   模型最大上下文长度: {max_context_len} tokens")
        # print(f"   使用率: {total_input_length / max_context_len * 100:.1f}%")
        # print(f"   可用 token 空间: {max_context_len - total_input_length} tokens")
        # print(f"")
        
        # if total_input_length > max_context_len:
        #     print(f"严重警告: 超过限制 {total_input_length - max_context_len} tokens!")
        #     print(f"这可能导致模型截断输入或生成失败")
        #     print(f"建议: 减少图片数量或缩短 prompt")
        # else:
        #     print(f"未超过限制，安全")
        #     remaining_for_generation = max_context_len - total_input_length
        #     print(f"可用于生成的最大 token 数: {remaining_for_generation}")
        
        # print(f"")
        # print(f"生成参数:")
        # print(f"原始 max_new_tokens 设置: {self.max_new_tokens}")
        # print(f"{'='*70}\n")
        # # ========== 调试结束 ==========
        
        # # 使用对话模板的停止词（参考官方示例）
        # conv = conv_templates[self.conv_mode].copy()
        # stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        # keywords = [stop_str]
        
        # # # 设置停止条件
        # stopping_criteria = KeywordsStoppingCriteria(
        #     keywords,  # 使用对话模板的停止词
        #     self.tokenizer, 
        #     inputs['input_ids']
        # )
        
        # # 不调整max_new_tokens，使用原始设置，让模型自由输出
        # if total_input_length > max_context_len:
        #     print(f"警告: 输入序列超过限制，但保持 max_new_tokens={self.max_new_tokens}，让模型自由输出")
        #     print(f"如果生成失败，可能需要减少图片数量或缩短 prompt")
        