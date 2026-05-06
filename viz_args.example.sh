#!/usr/bin/env bash
# PCA / CKNNA 可视化：把变量与 python 参数并入你的 eval.sh。
# 请勿将含 API Key / 本机绝对路径的脚本推送至公开仓库。

ENABLE_PCA_VIZ="True"
ENABLE_CKNNA_VIZ="True"
PCA_MAX_SAMPLES=8
PCA_OUTPUT_SUBDIR="pca_viz"
# 空字符串表示按模型的 mm_vision_select_layer 配置
PCA_LAYER_IDS=""
# global 或 local
PCA_VISUAL_SOURCE="global"
CKNNA_TOPK=10

# 在已有的 `python eval.py ...` 调用末尾追加：
#
#   --enable_pca_viz "$ENABLE_PCA_VIZ" \
#   --enable_cknna_viz "$ENABLE_CKNNA_VIZ" \
#   --pca_max_samples "$PCA_MAX_SAMPLES" \
#   --pca_output_subdir "$PCA_OUTPUT_SUBDIR" \
#   --pca_layer_ids "$PCA_LAYER_IDS" \
#   --pca_visual_source "$PCA_VISUAL_SOURCE" \
#   --cknna_topk "$CKNNA_TOPK"
