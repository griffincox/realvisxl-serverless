# RealVisXL V5.0 — Runpod Serverless worker

Photorealistic text-to-image and reference-conditioned image-to-image generation
with **RealVisXL V5.0** (SDXL), served through the Hugging Face diffusers SDXL
pipelines. Runs on Runpod Serverless with scale-to-zero.

- Reference images are optional: 0 references = text-to-image; 1 reference =
  image-to-image guided by `strength`.
- All generation parameters are exposed per request.
- Weights are baked into the image; the worker runs fully offline.

## Security

See [AGENTS.md](AGENTS.md). Never commit secrets, credentials, images, or
personal data. Pass the Runpod key through `RUNPOD_API_KEY` or a local keychain.

## Model and license

- Weights: RealVisXL V5.0 (SG161222), fp16 single-file checkpoint, under the
  **Open RAIL++-M** license: https://huggingface.co/SG161222/RealVisXL_V5.0
- Pipeline configs are fetched from the same pinned revision at build time.

## Request

`POST https://api.runpod.ai/v2/<endpoint-id>/run` (or `/runsync?wait=570000`)
with header `Authorization: Bearer $RUNPOD_API_KEY` and body `{"input": {...}}`.

| Parameter | Default | Notes |
|---|---|---|
| `prompt` | required | Text description of the target image |
| `negative_prompt` | creator default | Text to steer away from. Default: `bad hands, bad anatomy, ugly, deformed, (face asymmetry, eyes asymmetry, deformed eyes, deformed mouth, open mouth)`; pass `""` to disable |
| `images` | none | Optional reference image: URL, base64, data URL, or `{filename, data_base64}`. At most 1 in this version |
| `width`, `height` | 1024×1024 (txt2img) or derived from the reference (img2img) | Both or neither; 64–2048, rounded to a multiple of 8 |
| `steps` | `30` | 1–100 |
| `guidance_scale` | `5.0` | 0–20 (alias: `cfg`) |
| `guidance_rescale` | `0.0` | 0–1 |
| `sampler` | `dpmpp_sde_karras` | `dpmpp_sde_karras` (DPM++ SDE Karras), `dpmpp_2m_karras` (DPM++ 2M Karras), `euler_a`, `euler`, `ddim` |
| `clip_skip` | `2` | 0–12; `0` disables |
| `strength` | `0.6` | 0–1, img2img only (how much the reference is transformed) |
| `hires_fix` | `true` | Second-pass refinement at higher resolution |
| `hires_scale` | `1.5` | 1.0–2.0, upscale factor for the refinement pass |
| `hires_steps` | `25` | 1–100, refinement steps |
| `hires_denoise` | `0.2` | 0–1, refinement denoise strength |
| `hires_sampler` | `dpmpp_2m_karras` | Sampler for the refinement pass |
| `seed` | random | 32-bit integer |
| `num_images` | `1` | 1–4 |
| `output_format` | `png` | `png`, `jpeg`, or `webp` |
| `jpeg_quality` | `95` | For jpeg/webp |
| `response_format` | `b64_json` | Only `b64_json` is supported |
| `filename` | `realvisxl` | Output name prefix |

Response: `filename`, `mime`, `size`, `sha256`, `width`, `height`,
`data_base64`, `seed`, `steps`, `guidance_scale`, `guidance_rescale`, `sampler`,
`clip_skip`, `mode` (`txt2img` or `img2img`), `references`, `negative_prompt`,
`hires_fix`, `output_format`, `generation_seconds`, and an `images` list with
the same fields for every generated image (`strength` is included for img2img;
`hires_scale`, `hires_steps`, `hires_denoise`, `hires_sampler` when hires fix
is enabled).

Defaults follow the model creator's recommendations: DPM++ SDE Karras, 30+
steps, the recommended negative prompt, and a hires-fix pass using DPM++ 2M
Karras, 25+ steps, denoise 0.2, and an upscale of 1.5x.

Example (text-to-image):

```bash
curl -sS -X POST "https://api.runpod.ai/v2/<endpoint-id>/runsync?wait=570000" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input":{"prompt":"A weathered fisherman standing on a wooden pier at sunrise, documentary photograph, 85mm lens, soft golden light, shallow depth of field.","negative_prompt":"blurry, low quality, deformed hands","width":1024,"height":1024,"steps":30,"guidance_scale":5.0,"seed":7}}'
```

Example (image-to-image): add
`"images":["<base64 or https URL>"],"strength":0.6` to the input.

## Rebuilds

Push a change to `Dockerfile` or `handler.py` on `main`; GitHub Actions builds
and pushes `ghcr.io/<owner>/realvisxl-serverless:latest` (and a commit tag).
The endpoint pulls `:latest` on a new worker.
