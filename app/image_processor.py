from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import io
import uuid
from .config import UPLOAD_DIR, PROCESSED_DIR


class ImageProcessorBase(ABC):
    @abstractmethod
    def process(self, image_path: Path, params: Dict[str, Any]) -> Path:
        pass


class BasicImageProcessor(ImageProcessorBase):
    def process(self, image_path: Path, params: Dict[str, Any]) -> Path:
        repair_intensity = params.get("repair_intensity", 0.5)
        sharpness = params.get("sharpness", 0.5)
        brightness = params.get("brightness", 1.0)
        contrast = params.get("contrast", 1.0)
        denoise_level = params.get("denoise_level", 0.3)
        scratch_removal = params.get("scratch_removal", 0.0)
        watermark_removal = params.get("watermark_removal", 0.0)
        
        img = Image.open(image_path)
        if img.mode == "RGBA":
            img = img.convert("RGB")
        
        if denoise_level > 0:
            radius = int(denoise_level * 3) + 1
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        
        if sharpness > 0:
            enhancer = ImageEnhance.Sharpness(img)
            img = enhancer.enhance(1 + sharpness * 2)
        
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(brightness)
        
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(contrast)
        
        if repair_intensity > 0.5:
            img = ImageOps.autocontrast(img)
        
        if scratch_removal > 0 or watermark_removal > 0:
            img = img.filter(ImageFilter.MedianFilter(size=3))
        
        output_filename = f"processed_{uuid.uuid4().hex}.jpg"
        output_path = PROCESSED_DIR / output_filename
        img.save(output_path, "JPEG", quality=95)
        
        return output_path


class AIImageProcessor(ImageProcessorBase):
    def __init__(self):
        self.ai_model_available = False
        self._check_ai_model()
    
    def _check_ai_model(self):
        pass
    
    def process(self, image_path: Path, params: Dict[str, Any]) -> Path:
        if self.ai_model_available:
            return self._process_with_ai(image_path, params)
        else:
            basic_processor = BasicImageProcessor()
            return basic_processor.process(image_path, params)
    
    def _process_with_ai(self, image_path: Path, params: Dict[str, Any]) -> Path:
        pass


def get_processor(use_ai: bool = False) -> ImageProcessorBase:
    if use_ai:
        return AIImageProcessor()
    return BasicImageProcessor()


def process_image(image_path: Path, params: Dict[str, Any], use_ai: bool = False) -> Path:
    processor = get_processor(use_ai)
    return processor.process(image_path, params)
