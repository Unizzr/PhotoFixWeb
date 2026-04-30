from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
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


class AdvancedImageProcessor(ImageProcessorBase):
    def __init__(self):
        self.use_cv2 = CV2_AVAILABLE
    
    def pil_to_cv2(self, pil_image: Image.Image) -> np.ndarray:
        if pil_image.mode == 'RGB':
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        elif pil_image.mode == 'RGBA':
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGBA2BGR)
        elif pil_image.mode == 'L':
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_GRAY2BGR)
        return np.array(pil_image)
    
    def cv2_to_pil(self, cv2_image: np.ndarray) -> Image.Image:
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
        
        if self.use_cv2:
            img = self._advanced_process(img, {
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
    
    def _advanced_process(self, pil_img: Image.Image, params: Dict[str, Any]) -> Image.Image:
        cv2_img = self.pil_to_cv2(pil_img)
        h, w = cv2_img.shape[:2]
        
        denoise_level = params["denoise_level"]
        sharpness = params["sharpness"]
        repair_intensity = params["repair_intensity"]
        scratch_removal = params["scratch_removal"]
        watermark_removal = params["watermark_removal"]
        brightness = params["brightness"]
        contrast = params["contrast"]
        
        has_any_defect = scratch_removal > 0 or watermark_removal > 0 or denoise_level > 0
        
        if repair_intensity > 0.2:
            cv2_img = self._enhance_old_photo(cv2_img, repair_intensity)
        
        if has_any_defect:
            cv2_img = self._remove_defects_advanced(
                cv2_img, 
                denoise_level, 
                scratch_removal, 
                watermark_removal
            )
        
        if brightness != 1.0 or contrast != 1.0:
            alpha = contrast
            beta = (brightness - 1.0) * 50
            cv2_img = cv2.convertScaleAbs(cv2_img, alpha=alpha, beta=beta)
        
        if sharpness > 0:
            cv2_img = self._advanced_sharpen(cv2_img, sharpness)
        
        if repair_intensity > 0.5:
            cv2_img = self._final_enhancement(cv2_img, repair_intensity)
        
        return self.cv2_to_pil(cv2_img)
    
    def _enhance_old_photo(self, cv2_img: np.ndarray, intensity: float) -> np.ndarray:
        lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe_clip = 1.5 + intensity * 4.0
        tile_size = max(2, int(10 - intensity * 7))
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(tile_size, tile_size))
        l = clahe.apply(l)
        
        lab = cv2.merge((l, a, b))
        cv2_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if intensity > 0.4:
            cv2_img = self._color_correction(cv2_img, intensity)
        
        return cv2_img
    
    def _color_correction(self, cv2_img: np.ndarray, intensity: float) -> np.ndarray:
        result = cv2_img.astype(np.float32)
        
        b, g, r = cv2.split(result)
        
        avg_b = np.mean(b)
        avg_g = np.mean(g)
        avg_r = np.mean(r)
        
        avg_gray = (avg_b + avg_g + avg_r) / 3
        
        if intensity > 0.5:
            factor = intensity * 0.5
            
            if avg_b > avg_r * 1.1:
                b_factor = avg_gray / avg_b if avg_b > 0 else 1.0
                b = b * (1 + (b_factor - 1) * factor)
            
            if avg_r < avg_g * 0.9:
                r_factor = avg_gray / avg_r if avg_r > 0 else 1.0
                r = r * (1 + (r_factor - 1) * factor)
        
        result = cv2.merge((b, g, r))
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def _remove_defects_advanced(
        self, 
        cv2_img: np.ndarray, 
        denoise_level: float,
        scratch_removal: float,
        watermark_removal: float
    ) -> np.ndarray:
        h, w = cv2_img.shape[:2]
        
        mask = np.zeros((h, w), dtype=np.uint8)
        
        if denoise_level > 0:
            if denoise_level > 0.3:
                h_val = int(3 + denoise_level * 12)
                template_window = 7
                search_window = 21
                
                if h > 600 or w > 600:
                    scale = 1.0
                    if max(h, w) > 1200:
                        scale = 800 / max(h, w)
                        small_img = cv2.resize(cv2_img, None, fx=scale, fy=scale)
                        denoised_small = cv2.fastNlMeansDenoisingColored(
                            small_img, None, h_val, h_val, 
                            template_window, search_window
                        )
                        cv2_img = cv2.resize(denoised_small, (w, h))
                    else:
                        cv2_img = cv2.fastNlMeansDenoisingColored(
                            cv2_img, None, h_val, h_val, 
                            template_window, search_window
                        )
                else:
                    cv2_img = cv2.bilateralFilter(cv2_img, 9, 50 * denoise_level, 50 * denoise_level)
        
        if scratch_removal > 0 or watermark_removal > 0:
            if scratch_removal > 0:
                scratch_mask = self._detect_scratches(cv2_img, scratch_removal)
                if scratch_mask is not None:
                    mask = cv2.bitwise_or(mask, scratch_mask)
            
            if watermark_removal > 0:
                watermark_mask = self._detect_watermark(cv2_img, watermark_removal)
                if watermark_mask is not None:
                    mask = cv2.bitwise_or(mask, watermark_mask)
            
            if np.any(mask > 0):
                kernel = np.ones((3, 3), np.uint8)
                mask = cv2.dilate(mask, kernel, iterations=1)
                
                inpaint_radius = max(3, int(5 + max(scratch_removal, watermark_removal) * 10))
                
                if max(scratch_removal, watermark_removal) > 0.5:
                    cv2_img = cv2.inpaint(cv2_img, mask, inpaint_radius, cv2.INPAINT_TELEA)
                    
                    if max(scratch_removal, watermark_removal) > 0.7:
                        refined_mask = cv2.erode(mask, kernel, iterations=1)
                        if np.any(refined_mask > 0):
                            cv2_img = cv2.inpaint(cv2_img, refined_mask, inpaint_radius // 2, cv2.INPAINT_NS)
                else:
                    cv2_img = cv2.inpaint(cv2_img, mask, inpaint_radius, cv2.INPAINT_TELEA)
        
        return cv2_img
    
    def _detect_scratches(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        if intensity <= 0:
            return None
        
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        kernel_h = np.ones((1, max(3, int(15 * intensity))), np.uint8)
        kernel_v = np.ones((max(3, int(15 * intensity)), 1), np.uint8)
        
        dilated_h = cv2.dilate(edges, kernel_h, iterations=1)
        dilated_v = cv2.dilate(edges, kernel_v, iterations=1)
        
        lines_h = cv2.erode(dilated_h, kernel_h, iterations=1)
        lines_v = cv2.erode(dilated_v, kernel_v, iterations=1)
        
        line_mask = cv2.bitwise_or(lines_h, lines_v)
        
        blur = cv2.medianBlur(gray, int(5 + intensity * 10) | 1)
        diff = cv2.absdiff(gray, blur)
        
        threshold = max(10, int(30 - intensity * 20))
        _, binary_diff = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        
        kernel = np.ones((2, 2), np.uint8)
        binary_diff = cv2.dilate(binary_diff, kernel, iterations=int(intensity * 2))
        
        combined_mask = cv2.bitwise_or(line_mask, binary_diff)
        
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        min_area = max(10, int(50 * intensity))
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = max(cw, ch) / max(1, min(cw, ch))
                
                if aspect_ratio > 1.5 or area > min_area * 3:
                    cv2.drawContours(mask, [contour], 0, 255, -1)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_watermark(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        if intensity <= 0:
            return None
        
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag = cv2.magnitude(sobelx, sobely)
        sobel_mag = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian = cv2.normalize(laplacian, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        threshold = max(20, int(80 - intensity * 50))
        _, binary_edge = cv2.threshold(sobel_mag, threshold, 255, cv2.THRESH_BINARY)
        _, binary_lap = cv2.threshold(laplacian, threshold // 2, 255, cv2.THRESH_BINARY)
        
        combined_edges = cv2.bitwise_or(binary_edge, binary_lap)
        
        kernel_size = max(1, int(3 + intensity * 5))
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        dilated = cv2.dilate(combined_edges, kernel, iterations=2)
        closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)
        
        if intensity > 0.3:
            lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            l_blur = cv2.GaussianBlur(l, (int(15 + intensity * 20) | 1, 0), 0)
            l_diff = cv2.absdiff(l, l_blur)
            
            l_threshold = max(5, int(25 - intensity * 15))
            _, l_binary = cv2.threshold(l_diff, l_threshold, 255, cv2.THRESH_BINARY)
            
            closed = cv2.bitwise_or(closed, l_binary)
        
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        min_area = max(20, int(100 * intensity))
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area > min_area:
                x, y, cw, ch = cv2.boundingRect(contour)
                
                if cw > 10 and ch > 10:
                    extend = int(2 + intensity * 5)
                    x = max(0, x - extend)
                    y = max(0, y - extend)
                    cw = min(w - x, cw + extend * 2)
                    ch = min(h - y, ch + extend * 2)
                    
                    mask[y:y+ch, x:x+cw] = 255
                    
                    cv2.drawContours(mask, [contour], 0, 255, -1)
        
        if intensity > 0.5:
            text_mask = self._detect_text_regions(cv2_img, intensity)
            if text_mask is not None:
                mask = cv2.bitwise_or(mask, text_mask)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_text_regions(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel_h = np.ones((1, 20), np.uint8)
        dilated = cv2.dilate(binary, kernel_h, iterations=1)
        eroded = cv2.erode(dilated, kernel_h, iterations=1)
        
        contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            aspect_ratio = cw / max(1, ch)
            area = cv2.contourArea(contour)
            
            if aspect_ratio > 1.5 and aspect_ratio < 30 and ch > 5 and ch < 100:
                extend = int(3 + intensity * 5)
                x = max(0, x - extend)
                y = max(0, y - extend)
                cw = min(w - x, cw + extend * 2)
                ch = min(h - y, ch + extend * 2)
                
                mask[y:y+ch, x:x+cw] = 255
        
        return mask if np.any(mask > 0) else None
    
    def _advanced_sharpen(self, cv2_img: np.ndarray, intensity: float) -> np.ndarray:
        if intensity <= 0:
            return cv2_img
        
        if intensity < 0.3:
            kernel = np.array([
                [-1, -1, -1],
                [-1,  9, -1],
                [-1, -1, -1]
            ]) * (0.3 + intensity * 0.7)
            sharpened = cv2.filter2D(cv2_img, -1, kernel)
            return cv2.addWeighted(cv2_img, 0.7, sharpened, 0.3, 0)
        else:
            sigma = 1.0 + intensity * 1.5
            amount = 0.8 + intensity * 2.0
            
            blurred = cv2.GaussianBlur(cv2_img, (0, 0), sigma)
            
            sharpened = cv2.addWeighted(cv2_img, 1 + amount, blurred, -amount, 0)
            
            if intensity > 0.7:
                lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                l_blur = cv2.GaussianBlur(l, (0, 0), sigma / 2)
                l_sharp = cv2.addWeighted(l, 1 + amount * 0.5, l_blur, -amount * 0.5, 0)
                
                lab = cv2.merge((l_sharp, a, b))
                sharpened = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
            return sharpened
    
    def _final_enhancement(self, cv2_img: np.ndarray, intensity: float) -> np.ndarray:
        lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        l = cv2.normalize(l, None, 0, 255, cv2.NORM_MINMAX)
        
        l = l.astype(np.float32)
        gamma = 1.0 - intensity * 0.2
        l = ((l / 255.0) ** gamma) * 255.0
        l = np.clip(l, 0, 255).astype(np.uint8)
        
        lab = cv2.merge((l, a, b))
        cv2_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if intensity > 0.6:
            saturation = 1.0 + intensity * 0.3
            hsv = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2HSV).astype(np.float32)
            h, s, v = cv2.split(hsv)
            s = s * saturation
            s = np.clip(s, 0, 255)
            hsv = cv2.merge((h, s, v))
            cv2_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        return cv2_img
    
    def _process_with_pil(self, pil_img: Image.Image, params: Dict[str, Any]) -> Image.Image:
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
        
        if scratch_removal > 0 or watermark_removal > 0:
            pil_img = pil_img.filter(ImageFilter.MedianFilter(size=5))
            if max(scratch_removal, watermark_removal) > 0.5:
                pil_img = pil_img.filter(ImageFilter.MedianFilter(size=7))
        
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
            basic_processor = AdvancedImageProcessor()
            return basic_processor.process(image_path, params)
    
    def _process_with_ai(self, image_path: Path, params: Dict[str, Any]) -> Path:
        pass


def get_processor(use_ai: bool = False) -> ImageProcessorBase:
    if use_ai:
        return AIImageProcessor()
    return AdvancedImageProcessor()


def process_image(image_path: Path, params: Dict[str, Any], use_ai: bool = False) -> Path:
    processor = get_processor(use_ai)
    return processor.process(image_path, params)
