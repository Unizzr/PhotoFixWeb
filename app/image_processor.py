from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import io
import uuid
import numpy as np
from .config import UPLOAD_DIR, PROCESSED_DIR

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("警告: OpenCV未安装，将使用基础图像处理模式")


class ImageProcessorBase(ABC):
    @abstractmethod
    def process(self, image_path: Path, params: Dict[str, Any]) -> Path:
        pass


class EnhancedImageProcessor(ImageProcessorBase):
    def __init__(self):
        self.use_cv2 = CV2_AVAILABLE
    
    def pil_to_cv2(self, pil_image):
        if pil_image.mode == 'RGB':
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        elif pil_image.mode == 'RGBA':
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGBA2BGR)
        elif pil_image.mode == 'L':
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_GRAY2BGR)
        return np.array(pil_image)
    
    def cv2_to_pil(self, cv2_image):
        if len(cv2_image.shape) == 3:
            return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))
        return Image.fromarray(cv2_image)
    
    def process(self, image_path: Path, params: Dict[str, Any]) -> Path:
        repair_intensity = params.get("repair_intensity", 0.5)
        sharpness = params.get("sharpness", 0.5)
        brightness = params.get("brightness", 1.0)
        contrast = params.get("contrast", 1.0)
        denoise_level = params.get("denoise_level", 0.3)
        scratch_removal = params.get("scratch_removal", 0.0)
        watermark_removal = params.get("watermark_removal", 0.0)
        
        img = Image.open(image_path)
        original_mode = img.mode
        
        if original_mode == "RGBA":
            img = img.convert("RGB")
        elif original_mode == "L":
            img = img.convert("RGB")
        
        if self.use_cv2 and (denoise_level > 0 or scratch_removal > 0 or watermark_removal > 0 or sharpness > 0 or repair_intensity > 0.3):
            img = self._process_with_cv2(img, {
                "repair_intensity": repair_intensity,
                "sharpness": sharpness,
                "denoise_level": denoise_level,
                "scratch_removal": scratch_removal,
                "watermark_removal": watermark_removal,
                "brightness": brightness,
                "contrast": contrast
            })
        else:
            img = self._process_with_pil(img, {
                "repair_intensity": repair_intensity,
                "sharpness": sharpness,
                "denoise_level": denoise_level,
                "scratch_removal": scratch_removal,
                "watermark_removal": watermark_removal,
                "brightness": brightness,
                "contrast": contrast
            })
        
        output_filename = f"processed_{uuid.uuid4().hex}.jpg"
        output_path = PROCESSED_DIR / output_filename
        img.save(output_path, "JPEG", quality=95)
        
        return output_path
    
    def _process_with_cv2(self, pil_img, params):
        cv2_img = self.pil_to_cv2(pil_img)
        h, w = cv2_img.shape[:2]
        
        denoise_level = params["denoise_level"]
        sharpness = params["sharpness"]
        repair_intensity = params["repair_intensity"]
        scratch_removal = params["scratch_removal"]
        watermark_removal = params["watermark_removal"]
        brightness = params["brightness"]
        contrast = params["contrast"]
        
        if denoise_level > 0:
            h_val = int(5 + denoise_level * 15)
            template_window_size = 7
            search_window_size = 21
            
            if len(cv2_img.shape) == 3:
                cv2_img = cv2.fastNlMeansDenoisingColored(
                    cv2_img, None, h_val, h_val, 
                    template_window_size, search_window_size
                )
            else:
                cv2_img = cv2.fastNlMeansDenoising(
                    cv2_img, None, h_val,
                    template_window_size, search_window_size
                )
        
        if scratch_removal > 0 or watermark_removal > 0:
            removal_intensity = max(scratch_removal, watermark_removal)
            mask = self._create_defect_mask(cv2_img, removal_intensity)
            
            if mask is not None and np.any(mask > 0):
                inpaint_radius = int(3 + removal_intensity * 10)
                cv2_img = cv2.inpaint(cv2_img, mask, inpaint_radius, cv2.INPAINT_TELEA)
        
        if sharpness > 0:
            cv2_img = self._apply_unsharp_mask(cv2_img, sharpness)
        
        if repair_intensity > 0.3:
            intensity = (repair_intensity - 0.3) * 1.428
            
            if intensity > 0.3:
                lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                clahe_clip = 2.0 + intensity * 4.0
                tile_size = max(2, int(8 - intensity * 6))
                clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(tile_size, tile_size))
                l = clahe.apply(l)
                
                lab = cv2.merge((l, a, b))
                cv2_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if brightness != 1.0 or contrast != 1.0:
            alpha = contrast
            beta = (brightness - 1.0) * 50
            cv2_img = cv2.convertScaleAbs(cv2_img, alpha=alpha, beta=beta)
        
        return self.cv2_to_pil(cv2_img)
    
    def _create_defect_mask(self, cv2_img, intensity):
        if intensity <= 0:
            return None
        
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        kernel_size = int(3 + intensity * 10)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        blur = cv2.medianBlur(gray, kernel_size)
        diff = cv2.absdiff(gray, blur)
        
        threshold = int(20 - intensity * 15)
        threshold = max(5, threshold)
        _, binary = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(binary, kernel, iterations=int(intensity * 3) + 1)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        min_area = int(50 * intensity)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                cv2.drawContours(mask, [contour], 0, 255, -1)
        
        return mask
    
    def _apply_unsharp_mask(self, cv2_img, sharpness):
        if sharpness <= 0:
            return cv2_img
        
        gaussian_sigma = 1.0 + sharpness
        amount = 0.5 + sharpness * 2.5
        
        blurred = cv2.GaussianBlur(cv2_img, (0, 0), gaussian_sigma)
        
        sharpened = cv2.addWeighted(cv2_img, 1 + amount, blurred, -amount, 0)
        
        return sharpened
    
    def _process_with_pil(self, pil_img, params):
        repair_intensity = params["repair_intensity"]
        sharpness = params["sharpness"]
        brightness = params["brightness"]
        contrast = params["contrast"]
        denoise_level = params["denoise_level"]
        scratch_removal = params["scratch_removal"]
        watermark_removal = params["watermark_removal"]
        
        if denoise_level > 0:
            radius = int(denoise_level * 2)
            if radius > 0:
                pil_img = pil_img.filter(ImageFilter.MedianFilter(size=radius * 2 + 1))
        
        if sharpness > 0:
            enhancer = ImageEnhance.Sharpness(pil_img)
            pil_img = enhancer.enhance(1 + sharpness * 3)
        
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(pil_img)
            pil_img = enhancer.enhance(brightness)
        
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(pil_img)
            pil_img = enhancer.enhance(contrast)
        
        if repair_intensity > 0.5:
            pil_img = ImageOps.autocontrast(pil_img)
            enhancer = ImageEnhance.Color(pil_img)
            pil_img = enhancer.enhance(1 + repair_intensity * 0.5)
        
        if scratch_removal > 0 or watermark_removal > 0:
            pil_img = pil_img.filter(ImageFilter.MedianFilter(size=5))
        
        return pil_img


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
            basic_processor = EnhancedImageProcessor()
            return basic_processor.process(image_path, params)
    
    def _process_with_ai(self, image_path: Path, params: Dict[str, Any]) -> Path:
        pass


def get_processor(use_ai: bool = False) -> ImageProcessorBase:
    if use_ai:
        return AIImageProcessor()
    return EnhancedImageProcessor()


def process_image(image_path: Path, params: Dict[str, Any], use_ai: bool = False) -> Path:
    processor = get_processor(use_ai)
    return processor.process(image_path, params)
