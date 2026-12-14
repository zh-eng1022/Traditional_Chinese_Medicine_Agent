"""A small HTTP inference service for LLaVA-Video-7B-Qwen2.

The model is loaded once when this process starts.  The TCM application talks
to this service over HTTP, keeping GPU-specific dependencies out of the
business API process.
"""

import asyncio
import base64
import io
import os
from contextlib import asynccontextmanager
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from PIL import Image

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model


MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", "lmms-lab/LLaVA-Video-7B-Qwen2")
MODEL_NAME = os.getenv("LOCAL_MODEL_ARCH", "llava_qwen")
CONV_MODE = os.getenv("LOCAL_MODEL_CONV_MODE", "qwen_1_5")
ATTN_IMPLEMENTATION = os.getenv("LOCAL_MODEL_ATTN", "sdpa")
LOAD_4BIT = os.getenv("LOCAL_MODEL_LOAD_4BIT", "false").lower() == "true"
LOAD_8BIT = os.getenv("LOCAL_MODEL_LOAD_8BIT", "false").lower() == "true"

tokenizer = None
model = None
image_processor = None
context_length = None
generation_lock = asyncio.Lock()


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    image_base64: Optional[str] = None
    max_new_tokens: int = Field(768, ge=1, le=2048)
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)


class GenerateResponse(BaseModel):
    text: str
    model: str


def _load_model() -> None:
    global tokenizer, model, image_processor, context_length

    tokenizer, model, image_processor, context_length = load_pretrained_model(
        MODEL_PATH,
        None,
        MODEL_NAME,
        load_4bit=LOAD_4BIT,
        load_8bit=LOAD_8BIT,
        device_map="auto",
        torch_dtype="float16",
        attn_implementation=ATTN_IMPLEMENTATION,
        multimodal=True,
    )
    model.eval()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Loading is intentionally performed once, before the service reports ready.
    await asyncio.to_thread(_load_model)
    yield


app = FastAPI(
    title="Local LLaVA/Qwen Inference Service",
    version="1.0.0",
    lifespan=lifespan,
)


def _decode_image(value: str) -> Image.Image:
    try:
        encoded = value.split(",", 1)[1] if value.startswith("data:") else value
        raw = base64.b64decode(encoded, validate=True)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise ValueError("image_base64 is not a valid image") from exc


def _generate(request: GenerateRequest) -> str:
    conversation = conv_templates[CONV_MODE].copy()
    prompt = request.prompt
    image_tensor = None
    image_sizes = None
    modalities = None

    if request.image_base64:
        image = _decode_image(request.image_base64)
        prompt = f"{DEFAULT_IMAGE_TOKEN}\n{prompt}"
        image_sizes = [image.size]
        image_tensor = process_images([image], image_processor, model.config)
        if isinstance(image_tensor, list):
            image_tensor = [item.to(model.device, dtype=torch.float16) for item in image_tensor]
        else:
            image_tensor = image_tensor.to(model.device, dtype=torch.float16)
        modalities = ["image"]

    conversation.append_message(conversation.roles[0], prompt)
    conversation.append_message(conversation.roles[1], None)
    formatted_prompt = conversation.get_prompt()
    input_ids = tokenizer_image_token(
        formatted_prompt,
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(model.device)

    generation_args = {
        "inputs": input_ids,
        "do_sample": request.temperature > 0,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "max_new_tokens": request.max_new_tokens,
        "use_cache": True,
    }
    if image_tensor is not None:
        generation_args.update(
            images=image_tensor,
            image_sizes=image_sizes,
            modalities=modalities,
        )

    with torch.inference_mode():
        output_ids = model.generate(**generation_args)
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


@app.get("/health")
async def health():
    return {
        "status": "ready" if model is not None else "loading",
        "model": MODEL_PATH,
        "quantization": "4bit" if LOAD_4BIT else "8bit" if LOAD_8BIT else "fp16",
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="model is still loading")

    # A single lock avoids overlapping generations exhausting GPU memory.
    async with generation_lock:
        try:
            text = await asyncio.to_thread(_generate, request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise HTTPException(status_code=503, detail="GPU out of memory") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"generation failed: {exc}") from exc

    return GenerateResponse(text=text, model=MODEL_PATH)
