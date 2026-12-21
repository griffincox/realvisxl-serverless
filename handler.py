#!/usr/bin/env python3
"""Runpod Serverless worker: RealVisXL V5.0 (SDXL).

Text-to-image and optional image-to-image (reference-conditioned) generation
through the Hugging Face diffusers SDXL pipelines. Reference images are
optional: with none the model runs text-to-image; with one reference image it
runs image-to-image guided by `strength`.

All generation parameters are exposed per request. Weights are baked into the
image; the worker runs fully offline.

Model: RealVisXL V5.0 (SG161222), Open RAIL++-M license.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import random
import re
import threading
import time
import urllib.request
from typing import Any

import torch
from PIL import Image, ImageOps

MODEL_DIR = os.environ.get("REALVISXL_DIR", "/opt/models/realvisxl")
CKPT_PATH = os.environ.get(
    "REALVISXL_CKPT", os.path.join(MODEL_DIR, "RealVisXL_V5.0_fp16.safetensors")
)
CONFIG_DIR = os.environ.get("REALVISXL_CONFIG", os.path.join(MODEL_DIR, "config"))

MAX_INLINE_BYTES = 16 * 1024 * 1024
MAX_REFERENCES = 1
MIN_SIDE = 64
MAX_SIDE = 2048
MAX_REF_SIDE = 1536
MAX_NUM_IMAGES = 4

SAMPLERS = (
    "dpmpp_2m_karras",
    "dpmpp_sde_karras",
    "euler_a",
    "euler",
    "ddim",
)

DEFAULT_NEGATIVE_PROMPT = (
    "bad hands, bad anatomy, ugly, deformed, "
    "(face asymmetry, eyes asymmetry, deformed eyes, deformed mouth, open mouth)"
)

# Defaults follow the model creator's recommended generation parameters:
# DPM++ SDE Karras, 30+ steps, recommended negative prompt, and a hires-fix
# refinement pass (DPM++ 2M Karras, 25+ steps, denoise 0.1-0.3, upscale 1.1-1.5).
DEFAULTS: dict[str, Any] = {
    "steps": 30,
    "guidance_scale": 5.0,
    "guidance_rescale": 0.0,
    "sampler": "dpmpp_sde_karras",
    "clip_skip": 2,
    "strength": 0.6,
    "hires_fix": True,
    "hires_scale": 1.5,
    "hires_steps": 25,
    "hires_denoise": 0.2,
    "hires_sampler": "dpmpp_2m_karras",
    "num_images": 1,
    "output_format": "png",
    "jpeg_quality": 95,
}

_TXT2IMG = None
_IMG2IMG = None
_BASE_SCHEDULER_CONFIG: dict[str, Any] | None = None
_PIPE_LOCK = threading.Lock()
_CALL_LOCK = threading.Lock()


def _log(msg: str) -> None:
    print(f"[realvisxl-worker] {msg}", flush=True)


def _make_scheduler(name: str, config: dict[str, Any]):
    from diffusers import (
        DDIMScheduler,
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler,
    )

    cfg = dict(config)
    if name == "dpmpp_2m_karras":
        return DPMSolverMultistepScheduler.from_config(
            cfg, algorithm_type="dpmsolver++", use_karras_sigmas=True
        )
    if name == "dpmpp_sde_karras":
        return DPMSolverMultistepScheduler.from_config(
            cfg, algorithm_type="sde-dpmsolver++", use_karras_sigmas=True
        )
    if name == "euler_a":
        return EulerAncestralDiscreteScheduler.from_config(cfg)
    if name == "euler":
        return EulerDiscreteScheduler.from_config(cfg)
    if name == "ddim":
        return DDIMScheduler.from_config(cfg)
    raise ValueError(f"unsupported sampler: {name}")


def get_pipes():
    global _TXT2IMG, _IMG2IMG, _BASE_SCHEDULER_CONFIG
    if _TXT2IMG is None:
        with _PIPE_LOCK:
            if _TXT2IMG is None:
                from diffusers import (
                    StableDiffusionXLImg2ImgPipeline,
                    StableDiffusionXLPipeline,
                )

                if not os.path.isdir(MODEL_DIR):
                    raise RuntimeError(f"model directory not found: {MODEL_DIR}")
                if not os.path.exists(CKPT_PATH):
                    raise RuntimeError(f"checkpoint not found: {CKPT_PATH}")
                if not os.path.isdir(CONFIG_DIR):
                    raise RuntimeError(f"config directory not found: {CONFIG_DIR}")

                t0 = time.time()
                _log(f"loading checkpoint {CKPT_PATH}")
                pipe = StableDiffusionXLPipeline.from_single_file(
                    CKPT_PATH,
                    config=CONFIG_DIR,
                    torch_dtype=torch.float16,
                    use_safetensors=True,
                    local_files_only=True,
                )
                pipe.set_progress_bar_config(disable=True)
                pipe.to("cuda")
                # Tile VAE decode so hires passes (e.g. 1536x1536) fit on 24 GB cards.
                pipe.vae.enable_tiling()
                _BASE_SCHEDULER_CONFIG = dict(pipe.scheduler.config)
                pipe.scheduler = _make_scheduler(DEFAULTS["sampler"], _BASE_SCHEDULER_CONFIG)

                img2img = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
                img2img.set_progress_bar_config(disable=True)
                img2img.scheduler = pipe.scheduler

                _TXT2IMG = pipe
                _IMG2IMG = img2img
                _log(f"pipeline ready in {time.time() - t0:.1f}s")
    return _TXT2IMG, _IMG2IMG


def _apply_scheduler(name: str) -> None:
    assert _BASE_SCHEDULER_CONFIG is not None
    sched = _make_scheduler(name, _BASE_SCHEDULER_CONFIG)
    _TXT2IMG.scheduler = sched
    _IMG2IMG.scheduler = sched


def _get_bool(inp: dict[str, Any], key: str, default: bool) -> bool:
    v = inp.get(key, default)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    if isinstance(v, (int, float)):
        return bool(v)
    raise ValueError(f"{key} must be a boolean")


def _decode_data_url(s: str) -> bytes:
    if s.startswith("data:"):
        _, _, s = s.partition(",")
    return base64.b64decode(s)


def _load_image_bytes(item: Any, index: int) -> bytes:
    """Accept base64, data URL, dict {filename, data_base64, url}, or http(s) URL."""
    if isinstance(item, str):
        if item.startswith("http://") or item.startswith("https://"):
            req = urllib.request.Request(item, headers={"User-Agent": "realvisxl-worker/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read(MAX_INLINE_BYTES + 1)
            if len(data) > MAX_INLINE_BYTES:
                raise ValueError(f"image {index + 1} exceeds {MAX_INLINE_BYTES} bytes")
            return data
        return _decode_data_url(item)
    if isinstance(item, dict):
        if item.get("url"):
            return _load_image_bytes(item["url"], index)
        b64 = item.get("data_base64") or item.get("base64") or item.get("data")
        if not b64:
            raise ValueError(f"image {index + 1} dict needs data_base64 or url")
        return _decode_data_url(str(b64))
    raise ValueError(f"unsupported image entry at index {index}")


def _collect_image(inp: dict[str, Any]) -> Image.Image | None:
    raw: list[Any] = []
    for key in ("images", "image_base64", "images_base64", "image_urls"):
        v = inp.get(key)
        if v is None:
            continue
        raw.extend(v if isinstance(v, (list, tuple)) else [v])
    if inp.get("image") is not None:
        v = inp["image"]
        raw.extend(v if isinstance(v, (list, tuple)) else [v])
    if not raw:
        return None
    if len(raw) > MAX_REFERENCES:
        raise ValueError(
            f"at most {MAX_REFERENCES} reference image is supported (got {len(raw)})"
        )
    data = _load_image_bytes(raw[0], 0)
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
        return img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"could not decode reference image: {exc}") from exc


def _get_number(
    inp: dict[str, Any],
    key: str,
    default: float,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    v = inp.get(key, default)
    if v is None:
        v = default
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{key} must be a number")
    try:
        v = float(v)
    except ValueError as exc:
        raise ValueError(f"{key} must be a number") from exc
    if lo is not None and v < lo:
        raise ValueError(f"{key} must be >= {lo} (got {v})")
    if hi is not None and v > hi:
        raise ValueError(f"{key} must be <= {hi} (got {v})")
    return v


def _get_int(
    inp: dict[str, Any],
    key: str,
    default: int,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    v = inp.get(key, default)
    if v is None:
        v = default
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{key} must be an integer")
    try:
        v = int(v)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if lo is not None and v < lo:
        raise ValueError(f"{key} must be >= {lo} (got {v})")
    if hi is not None and v > hi:
        raise ValueError(f"{key} must be <= {hi} (got {v})")
    return v


def _round_side(v: float) -> int:
    v = max(MIN_SIDE, min(MAX_SIDE, int(round(v))))
    return max(8, int(round(v / 8) * 8))


def _get_side(inp: dict[str, Any], key: str) -> int | None:
    v = inp.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{key} must be an integer")
    try:
        v = int(v)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if v < MIN_SIDE or v > MAX_SIDE:
        raise ValueError(f"{key} must be between {MIN_SIDE} and {MAX_SIDE} (got {v})")
    return _round_side(v)


def _fit_size_from_image(img: Image.Image) -> tuple[int, int]:
    w, h = img.size
    scale = min(1.0, MAX_REF_SIDE / max(w, h))
    return _round_side(w * scale), _round_side(h * scale)


def _sanitize_name(name: str) -> str:
    name = (name or "").strip().replace("/", "_").replace("\\", "_")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return name[:120]


def _encode_image(img: Image.Image, fmt: str, quality: int) -> tuple[bytes, str]:
    buf = io.BytesIO()
    fmt = fmt.lower()
    if fmt in ("jpg", "jpeg"):
        img.save(buf, format="JPEG", quality=quality, subsampling=0)
        return buf.getvalue(), "image/jpeg"
    if fmt == "webp":
        img.save(buf, format="WEBP", quality=quality)
        return buf.getvalue(), "image/webp"
    img.save(buf, format="PNG")
    return buf.getvalue(), "image/png"


def run_job(inp: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(inp, dict):
        raise ValueError("input must be a JSON object")

    prompt = inp.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is required and must be a non-empty string")
    prompt = prompt.strip()

    negative_prompt = inp.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT)
    if negative_prompt is None:
        negative_prompt = DEFAULT_NEGATIVE_PROMPT
    if not isinstance(negative_prompt, str):
        raise ValueError("negative_prompt must be a string")
    negative_prompt = negative_prompt.strip()

    ref_image = _collect_image(inp)
    width = _get_side(inp, "width")
    height = _get_side(inp, "height")
    if (width is None) != (height is None):
        raise ValueError("pass both width and height, or neither")

    if width is None:
        if ref_image is not None:
            width, height = _fit_size_from_image(ref_image)
        else:
            width = height = 1024

    steps = _get_int(inp, "steps", inp.get("num_inference_steps", DEFAULTS["steps"]), 1, 100)
    guidance_scale = _get_number(
        inp, "guidance_scale", inp.get("cfg", DEFAULTS["guidance_scale"]), 0.0, 20.0
    )
    guidance_rescale = _get_number(
        inp, "guidance_rescale", DEFAULTS["guidance_rescale"], 0.0, 1.0
    )
    strength = _get_number(inp, "strength", DEFAULTS["strength"], 0.0, 1.0)
    hires_fix = _get_bool(inp, "hires_fix", DEFAULTS["hires_fix"])
    hires_scale = _get_number(inp, "hires_scale", DEFAULTS["hires_scale"], 1.0, 2.0)
    hires_steps = _get_int(inp, "hires_steps", DEFAULTS["hires_steps"], 1, 100)
    hires_denoise = _get_number(inp, "hires_denoise", DEFAULTS["hires_denoise"], 0.0, 1.0)
    hires_sampler = str(inp.get("hires_sampler", DEFAULTS["hires_sampler"])).strip().lower()
    if hires_sampler not in SAMPLERS:
        raise ValueError(f"hires_sampler must be one of: {', '.join(SAMPLERS)}")
    clip_skip = _get_int(inp, "clip_skip", DEFAULTS["clip_skip"], 0, 12)
    num_images = _get_int(
        inp, "num_images", inp.get("num_images_per_prompt", DEFAULTS["num_images"]), 1, MAX_NUM_IMAGES
    )
    jpeg_quality = _get_int(inp, "jpeg_quality", DEFAULTS["jpeg_quality"], 1, 100)

    sampler = str(inp.get("sampler", DEFAULTS["sampler"])).strip().lower()
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of: {', '.join(SAMPLERS)}")

    out_format = str(inp.get("output_format", DEFAULTS["output_format"])).lower().lstrip(".")
    if out_format not in ("png", "jpeg", "jpg", "webp"):
        raise ValueError("output_format must be png, jpeg or webp")
    response_format = str(inp.get("response_format", "b64_json")).lower()
    if response_format != "b64_json":
        raise ValueError("response_format must be b64_json")

    seed_v = inp.get("seed")
    if seed_v is None:
        seed = random.randrange(0, 2**32)
    else:
        if isinstance(seed_v, bool) or not isinstance(seed_v, (int, float, str)):
            raise ValueError("seed must be an integer")
        seed = int(seed_v) % (2**32)
    name = _sanitize_name(str(inp.get("filename") or inp.get("name") or "realvisxl"))

    txt2img, img2img = get_pipes()
    mode = "img2img" if ref_image is not None else "txt2img"

    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt if negative_prompt else None,
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "guidance_rescale": guidance_rescale,
        "clip_skip": clip_skip if clip_skip > 0 else None,
        "num_images_per_prompt": num_images,
        "output_type": "pil",
    }
    if ref_image is not None:
        if ref_image.size != (width, height):
            ref_image = ref_image.resize((width, height), Image.LANCZOS)
        kwargs["image"] = ref_image
        kwargs["strength"] = strength

    t0 = time.time()
    with _CALL_LOCK:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _apply_scheduler(sampler)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        kwargs["generator"] = generator
        pipe = img2img if ref_image is not None else txt2img
        with torch.inference_mode():
            out = pipe(**kwargs)

        out_images = getattr(out, "images", out)
        if isinstance(out_images, Image.Image):
            out_images = [out_images]
        else:
            out_images = [x for x in out_images if isinstance(x, Image.Image)]
        if not out_images:
            raise RuntimeError("pipeline returned no images")

        if hires_fix and hires_scale > 1.0 and hires_denoise > 0.0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _apply_scheduler(hires_sampler)
            refined: list[Image.Image] = []
            for i, img in enumerate(out_images):
                tw = _round_side(min(MAX_SIDE, img.width * hires_scale))
                th = _round_side(min(MAX_SIDE, img.height * hires_scale))
                up = img.resize((tw, th), Image.LANCZOS)
                hgen = torch.Generator(device="cpu").manual_seed((seed + 1 + i) % (2**32))
                hout = img2img(
                    prompt=prompt,
                    negative_prompt=negative_prompt if negative_prompt else None,
                    image=up,
                    strength=hires_denoise,
                    num_inference_steps=hires_steps,
                    guidance_scale=guidance_scale,
                    guidance_rescale=guidance_rescale,
                    clip_skip=clip_skip if clip_skip > 0 else None,
                    num_images_per_prompt=1,
                    output_type="pil",
                    generator=hgen,
                )
                himgs = getattr(hout, "images", hout)
                refined.append(himgs[0] if isinstance(himgs, (list, tuple)) else himgs)
            out_images = refined
    gen_seconds = round(time.time() - t0, 2)

    results = []
    for i, img in enumerate(out_images):
        data, mime = _encode_image(img, out_format, jpeg_quality)
        ext = {"image/jpeg": "jpg", "image/webp": "webp", "image/png": "png"}[mime]
        suffix = f"_{i + 1:02d}" if len(out_images) > 1 else ""
        results.append(
            {
                "filename": f"{name}{suffix}.{ext}",
                "mime": mime,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "width": img.width,
                "height": img.height,
                "data_base64": base64.b64encode(data).decode("ascii"),
            }
        )

    first = results[0]
    resp: dict[str, Any] = {
        "filename": first["filename"],
        "mime": first["mime"],
        "size": first["size"],
        "sha256": first["sha256"],
        "width": first["width"],
        "height": first["height"],
        "data_base64": first["data_base64"],
        "seed": seed,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "guidance_rescale": guidance_rescale,
        "sampler": sampler,
        "clip_skip": clip_skip,
        "mode": mode,
        "references": 1 if ref_image is not None else 0,
        "negative_prompt": negative_prompt,
        "hires_fix": hires_fix,
        "output_format": "jpeg" if first["mime"] == "image/jpeg" else out_format,
        "generation_seconds": gen_seconds,
        "images": results,
    }
    if ref_image is not None:
        resp["strength"] = strength
    if hires_fix:
        resp["hires_scale"] = hires_scale
        resp["hires_steps"] = hires_steps
        resp["hires_denoise"] = hires_denoise
        resp["hires_sampler"] = hires_sampler
    return resp


def handler(job: dict[str, Any]) -> dict[str, Any]:
    inp = job.get("input") if isinstance(job, dict) else None
    if not isinstance(inp, dict):
        raise ValueError("job['input'] must be a JSON object")
    if inp.get("ping"):
        return {"ok": True}
    return run_job(inp)


if __name__ == "__main__":
    import runpod

    _log("starting worker")
    get_pipes()
    runpod.serverless.start({"handler": handler})
