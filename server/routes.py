import logging

import msgpack
from fastapi import APIRouter, HTTPException, Request, Response

from .model_manager import ModelManager, decode_images

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/inference")
async def inference(request: Request) -> Response:
    """
    Document layout inference endpoint.

    Accepts MessagePack encoded request with:
    - image: List of JPEG-encoded image bytes (BGR format)
    - imgsz: Image size for inference (default: 800)

    Returns MessagePack encoded response with list of:
    - boxes: List of detected boxes with xyxy, conf, cls
    - names: Dict mapping class_id to label
    """
    try:
        # Parse MessagePack request
        body = await request.body()
        data = msgpack.unpackb(body, raw=False)

        image_bytes = data.get("image", [])
        imgsz = data.get("imgsz", 800)

        if not image_bytes:
            raise HTTPException(status_code=400, detail="No images provided")

        logger.debug(f"Received {len(image_bytes)} images, imgsz={imgsz}")

        # Decode images
        images = decode_images(image_bytes)

        # Run inference
        model_manager = ModelManager()
        results = model_manager.predict(images, imgsz=imgsz)

        # Return MessagePack response
        packed = msgpack.packb(results, use_bin_type=True)

        return Response(content=packed, media_type="application/msgpack")

    except HTTPException:
        raise
    except ValueError as e:
        logger.exception("Image decode error")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    return {"status": "healthy"}
