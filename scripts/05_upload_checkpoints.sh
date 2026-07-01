#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=1
REPO="Sahibnoor1/gi-lejepa-siglip2-megabank-checkpoints"
hf repo create "$REPO" --type model --public || true
hf upload "$REPO" checkpoints/lejepa_siglip2_base_224_megabank_v1 checkpoints/lejepa_siglip2_base_224_megabank_v1 --repo-type model --exclude "last.pt"
hf upload "$REPO" checkpoints/finetune_hyperkvasir_from_lejepa_base_224_v1 checkpoints/finetune_hyperkvasir_from_lejepa_base_224_v1 --repo-type model --exclude "last.pt"
