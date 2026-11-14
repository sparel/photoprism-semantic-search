"""SigLIP embedding service: one model, two routes, same 768-value space.

POST /embed/image   multipart field `file` (JPEG/PNG)  -> {"embedding": [...]}
POST /embed/text    JSON {"text": "..."}                -> {"embedding": [...]}
GET  /health                                            -> model, device, dimension

Images and text queries must go through this same model and preprocessing,
otherwise their vectors are not comparable.
"""
from io import BytesIO
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
import torch
from transformers import AutoModel, AutoProcessor

MODEL_ID = os.getenv('SIGLIP_MODEL', 'google/siglip-base-patch16-512')
MAX_UPLOAD = 20 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 60_000_000

device = 'cuda' if torch.cuda.is_available() else 'cpu'
# float32 on purpose: Pascal GPUs (GTX 10xx) have very slow fp16 arithmetic.
model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(device).eval()
processor = AutoProcessor.from_pretrained(MODEL_ID)
# config.projection_dim and text_projection.out_features do not work for SigLIP.
DIMENSION = model.config.text_config.projection_size

app = FastAPI(title='SigLIP embeddings', docs_url=None, redoc_url=None)


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def unit(features):
    features = torch.nn.functional.normalize(features.float(), dim=-1)
    return features[0].cpu().tolist()


@app.get('/health')
def health():
    return {'status': 'ok', 'model': MODEL_ID, 'device': device, 'dimension': DIMENSION}


@app.post('/embed/text')
def embed_text(body: TextRequest):
    # SigLIP was trained with max_length padding (64 tokens); match it.
    inputs = processor(text=[body.text], padding='max_length', truncation=True, return_tensors='pt').to(device)
    with torch.inference_mode():
        return {'embedding': unit(model.get_text_features(**inputs))}


@app.post('/embed/image')
async def embed_image(file: UploadFile = File(...)):
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, 'Image too large.')
    try:
        with Image.open(BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, 'Unsupported or corrupt image.') from None
    inputs = processor(images=image, return_tensors='pt').to(device)
    with torch.inference_mode():
        return {'embedding': unit(model.get_image_features(**inputs))}
