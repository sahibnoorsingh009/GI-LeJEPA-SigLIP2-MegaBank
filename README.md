# GI-LeJEPA-SigLIP2-MegaBank

Clean implementation of original **LeJEPA + SIGReg** for GI/endoscopy self-supervised pretraining on the 1.125M-image MegaBank dataset, followed by supervised HyperKvasir 23-class fine-tuning.

This project intentionally does **not** use DINO/iBOT, EMA teacher, stop-gradient, contrastive negatives, or teacher-student distillation.

## Pipeline

1. Download `Sahibnoor1/gi-endoscopy-megabank-stage2` to `/workspace/data/gi-endoscopy-megabank-stage2`
2. Pretrain SigLIP2 image encoder with LeJEPA + SIGReg on all sharded MegaBank images
3. Fine-tune the pretrained encoder on official HyperKvasir 23-class split
4. Compare against the saved SO400M supervised baseline

## Main commands

```bash
bash scripts/00_setup.sh
bash scripts/01_download_dataset.sh
bash scripts/02_fetch_split.sh
bash scripts/03_train_lejepa_base_10k.sh
bash scripts/04_finetune_base_from_lejepa.sh
```

## Outputs

- LeJEPA checkpoints: `checkpoints/lejepa_siglip2_base_224_megabank_v1/`
- Fine-tune checkpoints: `checkpoints/finetune_hyperkvasir_from_lejepa_base_224_v1/`
- Results JSON/CSV: `results/`
