"""Async client for the separately deployed local multimodal model service."""

import base64
import mimetypes
from pathlib import Path
from typing import Optional

import httpx

from backend.config import settings


def _encode_image(image_path: str) -> str:
    path = Path(image_path)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


async def generate_local(
    prompt: str,
    image_path: Optional[str] = None,
    max_new_tokens: int = 768,
    temperature: float = 0.1,
) -> str:
    payload = {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": 0.9,
    }
    if image_path:
        payload["image_base64"] = _encode_image(image_path)

    endpoint = f"{settings.LOCAL_MODEL_BASE_URL.rstrip('/')}/generate"
    timeout = httpx.Timeout(settings.LOCAL_MODEL_TIMEOUT)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(endpoint, json=payload)
            response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise RuntimeError("本地模型响应超时") from exc
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:500]
        raise RuntimeError(f"本地模型服务返回错误 {exc.response.status_code}: {detail}") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"无法连接本地模型服务: {exc}") from exc

    data = response.json()
    answer = data.get("text", "").strip()
    if not answer:
        raise RuntimeError("本地模型未返回有效内容")
    return answer
