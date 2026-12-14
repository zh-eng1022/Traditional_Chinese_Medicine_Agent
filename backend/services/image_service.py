from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import settings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = PROJECT_ROOT / "user_uploaded_images"
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


async def validate_and_save_image(upload: UploadFile) -> str:
    if not upload.content_type or not upload.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="只支持上传图片文件")

    image_bytes = await upload.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="上传的图片为空")
    if len(image_bytes) > settings.MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="图片大小超过限制")

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            source.verify()
        with Image.open(BytesIO(image_bytes)) as source:
            if source.format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=400, detail="仅支持 JPEG、PNG 或 WebP 图片")
            width, height = source.size
            if width * height > settings.MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="图片分辨率过高")
            normalized = ImageOps.exif_transpose(source).convert("RGB")
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            destination = UPLOAD_DIR / f"{uuid4().hex}.jpg"
            normalized.save(destination, format="JPEG", quality=92, optimize=True)
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="文件不是有效图片") from exc

    return str(destination)
