# Day 31 Capstone: Creative Studio — Generate & Understand Images

## Overview

This project brings together open-source image generation and multimodal understanding in one pipeline using `runwayml/stable-diffusion-v1-5`, `Salesforce/blip-image-captioning-base`, and `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`—with no proprietary or hosted APIs.

## Approach

1. **Text-to-Image Baseline**: Generated a 512x512 baseline image (`gen_baseline.png`) with `SEED = 42`, `guidance_scale = 7.5`, and `STEPS = 12` (CPU) / `30` (GPU).
2. **Prompt Engineering Grid**: Compared `guidance_scale = 3.0`, `guidance_scale = 12.0`, and `guidance_scale = 7.5` with `negative_prompt = "blurry, dark, lowres, deformed"` (`gen_prompt_grid.png`).
3. **Image-to-Image Editing**: Edited the baseline toward a golden-sunset autumn palette at `strength = 0.35` and `0.65` (`gen_img2img.png`).
4. **Multimodal Understanding**: Generated a free-form caption with BLIP and scored zero-shot candidate labels with CLIP.
5. **CLIP Image Search**: Built a 4-image gallery and retrieved the top match for `"somewhere warm to sit and read"` via cosine similarity.
6. **Responsible AI**: Embedded PNG provenance metadata (`gen_baseline_tagged.png`) and ran an occupation-bias probe (`"a photo of a nurse"`) scored with CLIP.

## Files

- `day31_capstone.ipynb`: Complete Jupyter notebook implementing all 7 steps and the 5-question reflection.
- `README.md`: Project summary and run instructions.

*(Note: Execution of `day31_capstone.ipynb` was stopped early on CPU due to long Stable Diffusion v1.5 model download and 11-image CPU inference runtime; run on GPU or allow sufficient CPU time to generate the four `.png` artifacts.)*

## How to Run

```bash
cd LTM-Capstone-Day-31
uv run jupyter nbconvert --to notebook --execute --inplace day31_capstone.ipynb
```
