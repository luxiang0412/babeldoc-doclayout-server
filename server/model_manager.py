import logging
import threading
from typing import Any

import cv2
import numpy as np
import torch

# Allow loading YOLOv10 model weights (PyTorch 2.6+ requires explicit safe globals)
from doclayout_yolo.nn.tasks import YOLOv10DetectionModel

torch.serialization.add_safe_globals([YOLOv10DetectionModel])

from doclayout_yolo import YOLOv10

from .config import Settings

logger = logging.getLogger(__name__)


class ModelManager:
    """Singleton model manager for DocLayout-YOLO inference."""

    _instance: "ModelManager | None" = None
    _lock = threading.Lock()

    def __new__(cls, *args: Any, **kwargs: Any) -> "ModelManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, settings: Settings | None = None) -> None:
        if hasattr(self, "_initialized") and self._initialized:
            return

        self._initialized = True
        self._model: YOLOv10 | None = None
        self._settings = settings
        self._inference_lock = threading.Lock()

    def load_model(self, settings: Settings) -> None:
        """Load the YOLOv10 model."""
        self._settings = settings
        logger.info(f"Loading model from {settings.model_path}")
        logger.info(f"Using device: {settings.device}")

        self._model = YOLOv10(settings.model_path)

        # Warmup with a dummy image
        logger.info("Warming up model...")
        dummy_image = np.zeros((800, 800, 3), dtype=np.uint8)
        self._model.predict(
            dummy_image,
            imgsz=800,
            conf=settings.conf_threshold,
            device=settings.device,
            verbose=False,
        )
        logger.info("Model loaded and warmed up successfully")

    @property
    def model(self) -> YOLOv10:
        """Get the loaded model."""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self._model

    @property
    def inference_lock(self) -> threading.Lock:
        """Get the inference lock for thread-safe GPU access."""
        return self._inference_lock

    def predict(
        self, images: list[np.ndarray], imgsz: int = 800
    ) -> list[dict[str, Any]]:
        """
        Run inference on a list of images.

        Args:
            images: List of BGR numpy arrays
            imgsz: Image size for inference

        Returns:
            List of prediction results, each containing 'boxes' and 'names'
        """
        if self._settings is None:
            raise RuntimeError("Settings not configured")

        with self._inference_lock:
            results = self.model.predict(
                images,
                imgsz=imgsz,
                conf=self._settings.conf_threshold,
                device=self._settings.device,
                verbose=False,
            )

        # Format results for response
        formatted_results = []
        for result in results:
            boxes = []
            for i in range(len(result.boxes)):
                box = result.boxes[i]
                boxes.append(
                    {
                        "xyxy": box.xyxy[0].cpu().numpy().tolist(),
                        "conf": float(box.conf[0].cpu().numpy()),
                        "cls": int(box.cls[0].cpu().numpy()),
                    }
                )
            # Convert names dict keys to strings for MessagePack compatibility
            names = {str(k): v for k, v in result.names.items()}
            formatted_results.append(
                {
                    "boxes": boxes,
                    "names": names,
                }
            )

        return formatted_results


def decode_images(image_bytes_list: list[bytes]) -> list[np.ndarray]:
    """
    Decode JPEG bytes to numpy arrays.

    Args:
        image_bytes_list: List of JPEG-encoded image bytes

    Returns:
        List of BGR numpy arrays
    """
    images = []
    for img_bytes in image_bytes_list:
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image")
        images.append(img)
    return images
