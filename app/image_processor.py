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

LAMA_AVAILABLE = False
lama_model = None

try:
    from lama_cleaner.model_manager import ModelManager
    from lama_cleaner.schema import Config, HDStrategy
    LAMA_AVAILABLE = True
    print("LaMa图像修复模型可用")
except ImportError:
    print("提示: LaMa模型未安装，将使用传统OpenCV算法。可运行 'pip install lama-cleaner' 安装AI模型")


class ImageProcessorBase(ABC):
    @abstractmethod
    def process(self, image_path: Path, params: Dict[str, Any]) -> Path:
        pass


class LaMaInpainter:
    _instance = None
    _model = None
    _device = None
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def __init__(self):
        self.model = None
        self.device = self._get_device()
        self._initialized = False
    
    def _get_device(self) -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        except ImportError:
            return "cpu"
    
    def _load_model(self):
        if self._initialized:
            return self.model is not None
        
        if not LAMA_AVAILABLE:
            self._initialized = True
            return False
        
        try:
            print(f"正在初始化LaMa模型 (设备: {self.device})...")
            
            config = Config(
                hd_strategy=HDStrategy.CROP,
                hd_strategy_crop_margin=128,
                hd_strategy_crop_trigger_size=800,
                hd_strategy_resize_limit=1024,
            )
            
            self.model = ModelManager(name="lama", device=self.device)
            self._initialized = True
            print("LaMa模型初始化成功!")
            return True
            
        except Exception as e:
            print(f"LaMa模型初始化失败: {e}")
            self._initialized = True
            return False
    
    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        if not self._load_model():
            return None
        
        try:
            if image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            
            if len(mask.shape) == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            
            _, mask_binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            
            if not np.any(mask_binary > 0):
                return image
            
            h, w = image.shape[:2]
            max_size = 1536
            scale = 1.0
            
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                new_w = int(w * scale)
                new_h = int(h * scale)
                image_resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                mask_resized = cv2.resize(mask_binary, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            else:
                image_resized = image.copy()
                mask_resized = mask_binary.copy()
            
            image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
            
            config = Config(
                hd_strategy=HDStrategy.CROP,
                hd_strategy_crop_margin=128,
                hd_strategy_crop_trigger_size=800,
                hd_strategy_resize_limit=1024,
            )
            
            result_rgb = self.model(image_rgb, mask_resized, config)
            
            result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
            
            if scale != 1.0:
                result_bgr = cv2.resize(result_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
            
            kernel = np.ones((3, 3), np.uint8)
            mask_dilated = cv2.dilate(mask_binary, kernel, iterations=2)
            mask_blurred = cv2.GaussianBlur(mask_dilated.astype(np.float32), (21, 21), 0) / 255.0
            
            if len(mask_blurred.shape) == 2:
                mask_blurred = np.stack([mask_blurred, mask_blurred, mask_blurred], axis=2)
            
            result_blended = result_bgr.astype(np.float32) * mask_blurred + \
                            image.astype(np.float32) * (1 - mask_blurred)
            result_blended = np.clip(result_blended, 0, 255).astype(np.uint8)
            
            return result_blended
            
        except Exception as e:
            print(f"LaMa修复失败: {e}")
            return None


class AdvancedImageProcessor(ImageProcessorBase):
    def __init__(self):
        self.use_cv2 = CV2_AVAILABLE
        self.lama_inpainter = LaMaInpainter.get_instance() if LAMA_AVAILABLE else None
    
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
        original_cv2 = self.pil_to_cv2(pil_img)
        cv2_img = original_cv2.copy()
        h, w = cv2_img.shape[:2]
        
        denoise_level = params["denoise_level"]
        sharpness = params["sharpness"]
        repair_intensity = params["repair_intensity"]
        scratch_removal = params["scratch_removal"]
        watermark_removal = params["watermark_removal"]
        brightness = params["brightness"]
        contrast = params["contrast"]
        
        has_defect_removal = scratch_removal > 0 or watermark_removal > 0
        
        defect_mask = None
        if has_defect_removal:
            defect_mask = self._detect_all_defects(cv2_img, scratch_removal, watermark_removal)
        
        if denoise_level > 0:
            cv2_img = self._advanced_denoise_with_detail_preservation(cv2_img, denoise_level)
        
        if repair_intensity > 0.2:
            cv2_img = self._enhance_old_photo(cv2_img, repair_intensity)
        
        if defect_mask is not None and np.any(defect_mask > 0):
            use_lama = LAMA_AVAILABLE and max(scratch_removal, watermark_removal) > 0.3
            
            if use_lama:
                lama_result = self.lama_inpainter.inpaint(cv2_img, defect_mask)
                if lama_result is not None:
                    cv2_img = lama_result
                else:
                    cv2_img = self._inpaint_traditional(cv2_img, defect_mask, original_cv2, 
                                                       max(scratch_removal, watermark_removal))
            else:
                cv2_img = self._inpaint_traditional(cv2_img, defect_mask, original_cv2, 
                                                   max(scratch_removal, watermark_removal))
        
        if brightness != 1.0 or contrast != 1.0:
            cv2_img = self._adjust_brightness_contrast(cv2_img, brightness, contrast)
        
        if sharpness > 0:
            cv2_img = self._intelligent_unsharp_mask(cv2_img, sharpness, denoise_level)
        
        if repair_intensity > 0.5:
            cv2_img = self._final_enhancement(cv2_img, repair_intensity)
        
        return self.cv2_to_pil(cv2_img)
    
    def _detect_all_defects(self, cv2_img: np.ndarray, scratch_intensity: float, watermark_intensity: float) -> Optional[np.ndarray]:
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        if scratch_intensity > 0:
            scratch_mask = self._detect_scratches_and_stains(cv2_img, scratch_intensity)
            if scratch_mask is not None:
                mask = cv2.bitwise_or(mask, scratch_mask)
        
        if watermark_intensity > 0:
            watermark_mask = self._detect_watermark_comprehensive(cv2_img, watermark_intensity)
            if watermark_mask is not None:
                mask = cv2.bitwise_or(mask, watermark_mask)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_scratches_and_stains(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        if intensity <= 0:
            return None
        
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        for kernel_size in [21, 31, 51]:
            blur = cv2.medianBlur(gray, kernel_size)
            diff = cv2.absdiff(gray, blur)
            
            threshold = max(5, int(25 - intensity * 15))
            _, binary = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
            
            kernel_h = np.ones((1, max(5, int(20 * intensity))), np.uint8)
            kernel_v = np.ones((max(5, int(20 * intensity)), 1), np.uint8)
            
            lines_h = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_h)
            lines_v = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_v)
            
            line_mask = cv2.bitwise_or(lines_h, lines_v)
            mask = cv2.bitwise_or(mask, line_mask)
        
        edges = cv2.Canny(gray, 20, 80, apertureSize=3)
        
        min_line_length = max(30, int(60 * intensity))
        max_line_gap = max(10, int(20 * intensity))
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, 
                                 minLineLength=min_line_length, maxLineGap=max_line_gap)
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                line_length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                if line_length > min_line_length:
                    thickness = max(2, int(4 + intensity * 4))
                    cv2.line(mask, (x1, y1), (x2, y2), 255, thickness)
        
        stain_mask = self._detect_stains(gray, intensity)
        if stain_mask is not None:
            mask = cv2.bitwise_or(mask, stain_mask)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        min_area = max(15, int(40 * intensity))
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                x, y, cw, ch = cv2.boundingRect(contour)
                extend = int(3 + intensity * 5)
                x = max(0, x - extend)
                y = max(0, y - extend)
                cw = min(w - x, cw + extend * 2)
                ch = min(h - y, ch + extend * 2)
                cv2.rectangle(mask, (x, y), (x + cw, y + ch), 255, -1)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_stains(self, gray: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        for win_size in [31, 51, 71]:
            if win_size % 2 == 0:
                win_size += 1
            
            local_mean = cv2.blur(gray.astype(np.float32), (win_size, win_size))
            local_std = self._compute_local_std(gray, window_size=win_size)
            
            std_normalized = cv2.normalize(local_std, None, 0, 255, cv2.NORM_MINMAX)
            
            std_threshold = max(15, int(60 - intensity * 40))
            _, low_std_mask = cv2.threshold(std_normalized, std_threshold, 255, cv2.THRESH_BINARY_INV)
            
            gray_float = gray.astype(np.float32)
            dark_regions = np.where(gray_float < local_mean - (10 + intensity * 10), 255, 0).astype(np.uint8)
            light_regions = np.where(gray_float > local_mean + (10 + intensity * 10), 255, 0).astype(np.uint8)
            
            abnormal_regions = cv2.bitwise_or(dark_regions, light_regions)
            combined = cv2.bitwise_and(abnormal_regions, low_std_mask)
            
            kernel = np.ones((5, 5), np.uint8)
            combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
            combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
            
            mask = cv2.bitwise_or(mask, combined)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_watermark_comprehensive(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        if intensity <= 0:
            return None
        
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        for blur_size in [31, 51, 71]:
            actual_blur = blur_size + int(intensity * 30)
            if actual_blur % 2 == 0:
                actual_blur += 1
            
            l_blur = cv2.GaussianBlur(l, (actual_blur, actual_blur), 0)
            l_diff = cv2.absdiff(l, l_blur)
            
            l_threshold = max(3, int(18 - intensity * 12))
            _, l_binary = cv2.threshold(l_diff, l_threshold, 255, cv2.THRESH_BINARY)
            
            mask = cv2.bitwise_or(mask, l_binary)
        
        sobelx = cv2.Sobel(l, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(l, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag = cv2.magnitude(sobelx, sobely)
        sobel_mag = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        edge_threshold = max(12, int(50 - intensity * 35))
        _, edge_binary = cv2.threshold(sobel_mag, edge_threshold, 255, cv2.THRESH_BINARY)
        
        kernel_size = max(2, int(4 + intensity * 6))
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        edge_dilated = cv2.dilate(edge_binary, kernel, iterations=2)
        edge_closed = cv2.morphologyEx(edge_dilated, cv2.MORPH_CLOSE, kernel)
        
        mask = cv2.bitwise_or(mask, edge_closed)
        
        for win_size in [15, 25, 35]:
            std_map = self._compute_local_std(gray, window_size=win_size + int(intensity * 10))
            std_normalized = cv2.normalize(std_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            
            std_threshold = max(8, int(40 - intensity * 30))
            _, std_binary = cv2.threshold(std_normalized, std_threshold, 255, cv2.THRESH_BINARY_INV)
            
            mask = cv2.bitwise_or(mask, std_binary)
        
        text_mask = self._detect_text_improved(cv2_img, intensity)
        if text_mask is not None:
            mask = cv2.bitwise_or(mask, text_mask)
        
        logo_mask = self._detect_logo_regions(cv2_img, intensity)
        if logo_mask is not None:
            mask = cv2.bitwise_or(mask, logo_mask)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        min_area = max(25, int(100 * intensity))
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area > min_area:
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = max(cw, ch) / max(1, min(cw, ch))
                
                if aspect_ratio > 1.1 or area > min_area * 2:
                    extend = int(4 + intensity * 7)
                    x = max(0, x - extend)
                    y = max(0, y - extend)
                    cw = min(w - x, cw + extend * 2)
                    ch = min(h - y, ch + extend * 2)
                    
                    cv2.rectangle(mask, (x, y), (x + cw, y + ch), 255, -1)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_text_improved(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, binary_inv_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        for block_size in [11, 21, 31]:
            if block_size % 2 == 0:
                block_size += 1
            
            binary_adaptive = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, block_size, 2
            )
            binary_adaptive_inv = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, block_size, 2
            )
            
            for binary in [binary_otsu, binary_inv_otsu, binary_adaptive, binary_adaptive_inv]:
                kernel_h = np.ones((1, max(20, int(30 * intensity))), np.uint8)
                kernel_v = np.ones((max(3, int(5 * intensity)), 1), np.uint8)
                
                dilated = cv2.dilate(binary, kernel_h, iterations=1)
                eroded = cv2.erode(dilated, kernel_h, iterations=1)
                
                dilated_v = cv2.dilate(eroded, kernel_v, iterations=1)
                
                contours, _ = cv2.findContours(dilated_v, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    x, y, cw, ch = cv2.boundingRect(contour)
                    aspect_ratio = cw / max(1, ch)
                    area = cv2.contourArea(contour)
                    
                    if (aspect_ratio > 1.2 and aspect_ratio < 60 and 
                        ch > 3 and ch < 200 and 
                        area > max(15, int(40 * intensity))):
                        extend = int(5 + intensity * 7)
                        x = max(0, x - extend)
                        y = max(0, y - extend)
                        cw = min(w - x, cw + extend * 2)
                        ch = min(h - y, ch + extend * 2)
                        
                        cv2.rectangle(mask, (x, y), (x + cw, y + ch), 255, -1)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_logo_regions(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        for win_size in [15, 25, 35, 45]:
            if win_size % 2 == 0:
                win_size += 1
            
            local_mean = cv2.blur(gray.astype(np.float32), (win_size, win_size))
            local_diff = np.abs(gray.astype(np.float32) - local_mean)
            
            threshold = max(4, int(12 - intensity * 8))
            _, binary = cv2.threshold(local_diff, threshold, 255, cv2.THRESH_BINARY)
            
            kernel = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            min_area = max(20, int(50 * intensity))
            max_area = max(500, int(1500 * intensity))
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if min_area < area < max_area:
                    x, y, cw, ch = cv2.boundingRect(contour)
                    
                    aspect_ratio = max(cw, ch) / max(1, min(cw, ch))
                    
                    if aspect_ratio < 10:
                        extend = int(3 + intensity * 5)
                        x = max(0, x - extend)
                        y = max(0, y - extend)
                        cw = min(w - x, cw + extend * 2)
                        ch = min(h - y, ch + extend * 2)
                        cv2.rectangle(mask, (x, y), (x + cw, y + ch), 255, -1)
        
        return mask if np.any(mask > 0) else None
    
    def _compute_local_std(self, gray: np.ndarray, window_size: int) -> np.ndarray:
        if window_size % 2 == 0:
            window_size += 1
        
        mean = cv2.blur(gray.astype(np.float32), (window_size, window_size))
        mean_sq = cv2.blur((gray.astype(np.float32) ** 2), (window_size, window_size))
        std = np.sqrt(np.maximum(mean_sq - mean ** 2, 0))
        
        return std
    
    def _inpaint_traditional(
        self, 
        cv2_img: np.ndarray, 
        mask: np.ndarray, 
        original: np.ndarray,
        intensity: float
    ) -> np.ndarray:
        h, w = cv2_img.shape[:2]
        
        kernel = np.ones((3, 3), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel, iterations=int(2 + intensity))
        
        result = cv2_img.copy()
        
        inpaint_radius = max(5, int(8 + intensity * 20))
        
        result_telea = cv2.inpaint(result, mask_dilated, inpaint_radius, cv2.INPAINT_TELEA)
        
        if intensity > 0.3:
            result_ns = cv2.inpaint(result, mask_dilated, max(3, inpaint_radius // 2), cv2.INPAINT_NS)
            result = cv2.addWeighted(result_telea, 0.55, result_ns, 0.45, 0)
        else:
            result = result_telea
        
        result = self._blend_inpainted_regions(result, cv2_img, mask_dilated, intensity)
        
        result = self._texture_match_inpainted(result, original, mask_dilated, intensity)
        
        return result
    
    def _blend_inpainted_regions(
        self, 
        inpainted: np.ndarray, 
        original: np.ndarray, 
        mask: np.ndarray, 
        intensity: float
    ) -> np.ndarray:
        blur_size = max(9, int(21 + intensity * 25))
        if blur_size % 2 == 0:
            blur_size += 1
        
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_float = mask_3ch.astype(np.float32) / 255.0
        
        mask_blurred = cv2.GaussianBlur(mask_float, (blur_size, blur_size), 0)
        
        blended = inpainted.astype(np.float32) * mask_blurred + original.astype(np.float32) * (1 - mask_blurred)
        blended = np.clip(blended, 0, 255).astype(np.uint8)
        
        return blended
    
    def _texture_match_inpainted(
        self, 
        inpainted: np.ndarray, 
        original: np.ndarray, 
        mask: np.ndarray, 
        intensity: float
    ) -> np.ndarray:
        if intensity < 0.5:
            return inpainted
        
        kernel = np.ones((5, 5), np.uint8)
        mask_eroded = cv2.erode(mask, kernel, iterations=2)
        
        if not np.any(mask_eroded > 0):
            return inpainted
        
        lab_inpainted = cv2.cvtColor(inpainted, cv2.COLOR_BGR2LAB)
        lab_original = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
        
        l_inpainted, a_inpainted, b_inpainted = cv2.split(lab_inpainted)
        l_original, a_original, b_original = cv2.split(lab_original)
        
        for i in range(3):
            window_size = 15 + i * 10
            if window_size % 2 == 0:
                window_size += 1
            
            local_mean_original = cv2.blur(l_original.astype(np.float32), (window_size, window_size))
            local_std_original = self._compute_local_std(l_original, window_size=window_size)
            
            local_mean_inpainted = cv2.blur(l_inpainted.astype(np.float32), (window_size, window_size))
            local_std_inpainted = self._compute_local_std(l_inpainted, window_size=window_size)
            
            std_ratio = np.where(local_std_inpainted > 1, local_std_original / local_std_inpainted, 1.0)
            mean_diff = local_mean_original - local_mean_inpainted
            
            l_inpainted_float = l_inpainted.astype(np.float32)
            l_inpainted_float = (l_inpainted_float - local_mean_inpainted) * std_ratio + local_mean_original + mean_diff * 0.3
            l_inpainted = np.clip(l_inpainted_float, 0, 255).astype(np.uint8)
        
        mask_3ch = cv2.cvtColor(mask_eroded, cv2.COLOR_GRAY2BGR)
        mask_float = mask_3ch.astype(np.float32) / 255.0
        
        lab_adjusted = cv2.merge((l_inpainted, a_inpainted, b_inpainted))
        adjusted_bgr = cv2.cvtColor(lab_adjusted, cv2.COLOR_LAB2BGR)
        
        blur_size = 15
        mask_blurred = cv2.GaussianBlur(mask_float, (blur_size, blur_size), 0)
        
        result = adjusted_bgr.astype(np.float32) * mask_blurred + inpainted.astype(np.float32) * (1 - mask_blurred)
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def _advanced_denoise_with_detail_preservation(self, cv2_img: np.ndarray, denoise_level: float) -> np.ndarray:
        h, w = cv2_img.shape[:2]
        
        if denoise_level < 0.15:
            return cv2.bilateralFilter(cv2_img, 5, 25 * denoise_level, 25 * denoise_level)
        
        h_val = int(2 + denoise_level * 10)
        template_window = 7
        search_window = 21
        
        if max(h, w) > 600:
            scale = 700 / max(h, w)
            small_img = cv2.resize(cv2_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            
            denoised_small = cv2.fastNlMeansDenoisingColored(
                small_img, None, h_val, h_val, template_window, search_window
            )
            
            denoised = cv2.resize(denoised_small, (w, h), interpolation=cv2.INTER_CUBIC)
        else:
            denoised = cv2.fastNlMeansDenoisingColored(
                cv2_img, None, h_val, h_val, template_window, search_window
            )
        
        if denoise_level > 0.3:
            denoised = self._recover_details(cv2_img, denoised, denoise_level)
        
        return denoised
    
    def _recover_details(self, original: np.ndarray, denoised: np.ndarray, denoise_level: float) -> np.ndarray:
        lab_original = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
        lab_denoised = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        
        l_original, a_original, b_original = cv2.split(lab_original)
        l_denoised, a_denoised, b_denoised = cv2.split(lab_denoised)
        
        gray = l_original
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_mag = cv2.magnitude(sobelx, sobely)
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_abs = np.abs(laplacian)
        
        combined = edge_mag + laplacian_abs * 0.3
        
        threshold = max(15, int(60 - denoise_level * 35))
        _, detail_mask = cv2.threshold(combined, threshold, 255, cv2.THRESH_BINARY)
        
        kernel = np.ones((3, 3), np.uint8)
        detail_mask = cv2.dilate(detail_mask.astype(np.uint8), kernel, iterations=1)
        
        detail_mask_float = detail_mask.astype(np.float32) / 255.0
        
        blur_size = 11
        detail_mask_blurred = cv2.GaussianBlur(detail_mask_float, (blur_size, blur_size), 0)
        
        detail_mask_3ch = np.stack([detail_mask_blurred, detail_mask_blurred, detail_mask_blurred], axis=2)
        
        blend_factor = 0.25 + denoise_level * 0.2
        
        original_float = original.astype(np.float32)
        denoised_float = denoised.astype(np.float32)
        
        result = denoised_float * (1 - detail_mask_3ch * blend_factor) + \
                 original_float * (detail_mask_3ch * blend_factor)
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def _intelligent_unsharp_mask(self, cv2_img: np.ndarray, sharpness: float, denoise_level: float) -> np.ndarray:
        if sharpness <= 0:
            return cv2_img
        
        h, w = cv2_img.shape[:2]
        
        if sharpness < 0.25:
            kernel = np.array([
                [-1, -1, -1],
                [-1,  9, -1],
                [-1, -1, -1]
            ]) * (0.25 + sharpness * 0.75)
            sharpened = cv2.filter2D(cv2_img, -1, kernel)
            return cv2.addWeighted(cv2_img, 0.75, sharpened, 0.25, 0)
        
        sigma = 0.8 + sharpness * 1.0
        amount = 0.4 + sharpness * 1.2
        
        blurred = cv2.GaussianBlur(cv2_img, (0, 0), sigma)
        
        sharpened = cv2.addWeighted(cv2_img, 1 + amount, blurred, -amount, 0)
        
        edge_mask = self._extract_edge_mask_for_sharpen(cv2_img, sharpness)
        
        if edge_mask is not None and np.any(edge_mask > 0):
            edge_mask_float = edge_mask.astype(np.float32) / 255.0
            edge_mask_3ch = np.stack([edge_mask_float, edge_mask_float, edge_mask_float], axis=2)
            
            blur_size = 7
            edge_mask_blurred = cv2.GaussianBlur(edge_mask_3ch, (blur_size, blur_size), 0)
            
            edge_enhanced = self._sharpen_edges_only(cv2_img, sharpness)
            
            sharpened_float = sharpened.astype(np.float32)
            edge_enhanced_float = edge_enhanced.astype(np.float32)
            
            sharpened = sharpened_float * (1 - edge_mask_blurred * 0.25) + \
                       edge_enhanced_float * (edge_mask_blurred * 0.25)
            sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        
        if sharpness > 0.5:
            lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            l_blur = cv2.GaussianBlur(l, (0, 0), sigma / 2)
            l_sharp = cv2.addWeighted(l, 1 + amount * 0.35, l_blur, -amount * 0.35, 0)
            
            lab = cv2.merge((l_sharp, a, b))
            sharpened = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if denoise_level > 0.2:
            noise_mask = self._detect_noise_areas(cv2_img, denoise_level)
            if noise_mask is not None and np.any(noise_mask > 0):
                noise_mask_float = noise_mask.astype(np.float32) / 255.0
                noise_mask_3ch = np.stack([noise_mask_float, noise_mask_float, noise_mask_float], axis=2)
                
                blur_size = 9
                noise_mask_blurred = cv2.GaussianBlur(noise_mask_3ch, (blur_size, blur_size), 0)
                
                original_float = cv2_img.astype(np.float32)
                sharpened_float = sharpened.astype(np.float32)
                
                reduce_factor = 0.4 + denoise_level * 0.3
                
                blended = sharpened_float * (1 - noise_mask_blurred * reduce_factor) + \
                         original_float * (noise_mask_blurred * reduce_factor)
                sharpened = np.clip(blended, 0, 255).astype(np.uint8)
        
        return sharpened
    
    def _extract_edge_mask_for_sharpen(self, cv2_img: np.ndarray, sharpness: float) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_mag = cv2.magnitude(sobelx, sobely)
        
        threshold = max(25, int(80 - sharpness * 45))
        _, mask = cv2.threshold(edge_mag, threshold, 255, cv2.THRESH_BINARY)
        
        return mask.astype(np.uint8) if np.any(mask > 0) else None
    
    def _sharpen_edges_only(self, cv2_img: np.ndarray, sharpness: float) -> np.ndarray:
        lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        sigma = 1.2
        amount = 0.8 + sharpness
        
        l_blur = cv2.GaussianBlur(l, (0, 0), sigma)
        l_sharp = cv2.addWeighted(l, 1 + amount, l_blur, -amount, 0)
        
        lab = cv2.merge((l_sharp, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def _detect_noise_areas(self, cv2_img: np.ndarray, denoise_level: float) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        local_std = self._compute_local_std(gray, window_size=13)
        local_std = cv2.normalize(local_std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        threshold = max(25, int(70 - denoise_level * 35))
        _, noise_mask = cv2.threshold(local_std, threshold, 255, cv2.THRESH_BINARY)
        
        return noise_mask if np.any(noise_mask > 0) else None
    
    def _adjust_brightness_contrast(self, cv2_img: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
        if brightness == 1.0 and contrast == 1.0:
            return cv2_img
        
        lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        l = l.astype(np.float32)
        
        if contrast != 1.0:
            l_mean = np.mean(l)
            l = (l - l_mean) * contrast + l_mean
        
        if brightness != 1.0:
            l = l * brightness
        
        l = np.clip(l, 0, 255).astype(np.uint8)
        
        lab = cv2.merge((l, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def _enhance_old_photo(self, cv2_img: np.ndarray, intensity: float) -> np.ndarray:
        lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe_clip = 0.8 + intensity * 2.5
        tile_size = max(2, int(12 - intensity * 7))
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(tile_size, tile_size))
        l = clahe.apply(l)
        
        lab = cv2.merge((l, a, b))
        cv2_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if intensity > 0.35:
            cv2_img = self._color_correction_improved(cv2_img, intensity)
        
        return cv2_img
    
    def _color_correction_improved(self, cv2_img: np.ndarray, intensity: float) -> np.ndarray:
        result = cv2_img.astype(np.float32)
        
        b, g, r = cv2.split(result)
        
        avg_b = np.mean(b)
        avg_g = np.mean(g)
        avg_r = np.mean(r)
        
        avg_gray = (avg_b + avg_g + avg_r) / 3
        
        if intensity > 0.4:
            factor = intensity * 0.55
            
            if avg_b > avg_r * 1.12:
                b_factor = avg_gray / avg_b if avg_b > 0 else 1.0
                b = b * (1 + (b_factor - 1) * factor)
            
            if avg_r < avg_g * 0.88:
                r_factor = avg_gray / avg_r if avg_r > 0 else 1.0
                r = r * (1 + (r_factor - 1) * factor)
        
        result = cv2.merge((b, g, r))
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def _final_enhancement(self, cv2_img: np.ndarray, intensity: float) -> np.ndarray:
        lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        l = cv2.normalize(l, None, 0, 255, cv2.NORM_MINMAX)
        
        l = l.astype(np.float32)
        gamma = 1.0 - intensity * 0.12
        l = ((l / 255.0) ** gamma) * 255.0
        l = np.clip(l, 0, 255).astype(np.uint8)
        
        lab = cv2.merge((l, a, b))
        cv2_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if intensity > 0.55:
            saturation = 1.0 + intensity * 0.2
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
            pil_img = enhancer.enhance(1 + sharpness * 2.0)
        
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(pil_img)
            pil_img = enhancer.enhance(brightness)
        
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(pil_img)
            pil_img = enhancer.enhance(contrast)
        
        if repair_intensity > 0.5:
            pil_img = ImageOps.autocontrast(pil_img)
            enhancer = ImageEnhance.Color(pil_img)
            pil_img = enhancer.enhance(1 + repair_intensity * 0.35)
        
        return pil_img


class AIImageProcessor(ImageProcessorBase):
    def __init__(self):
        self.ai_model_available = LAMA_AVAILABLE
        self._check_ai_model()
    
    def _check_ai_model(self):
        pass
    
    def process(self, image_path: Path, params: Dict[str, Any]) -> Path:
        basic_processor = AdvancedImageProcessor()
        return basic_processor.process(image_path, params)


def get_processor(use_ai: bool = False) -> ImageProcessorBase:
    return AdvancedImageProcessor()


def process_image(image_path: Path, params: Dict[str, Any], use_ai: bool = False) -> Path:
    processor = get_processor(use_ai)
    return processor.process(image_path, params)
