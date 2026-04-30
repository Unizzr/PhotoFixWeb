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
        
        has_defect_removal = scratch_removal > 0 or watermark_removal > 0
        
        if has_defect_removal:
            defect_mask = self._detect_all_defects(cv2_img, scratch_removal, watermark_removal)
            if defect_mask is not None and np.any(defect_mask > 0):
                cv2_img = self._inpaint_with_detail_preservation(cv2_img, defect_mask, max(scratch_removal, watermark_removal))
        
        if denoise_level > 0:
            cv2_img = self._advanced_denoise(cv2_img, denoise_level)
        
        if repair_intensity > 0.2:
            cv2_img = self._enhance_old_photo(cv2_img, repair_intensity)
        
        if brightness != 1.0 or contrast != 1.0:
            cv2_img = self._adjust_brightness_contrast(cv2_img, brightness, contrast)
        
        if sharpness > 0:
            cv2_img = self._intelligent_sharpen(cv2_img, sharpness, denoise_level)
        
        if repair_intensity > 0.5:
            cv2_img = self._final_enhancement(cv2_img, repair_intensity)
        
        return self.cv2_to_pil(cv2_img)
    
    def _detect_all_defects(self, cv2_img: np.ndarray, scratch_intensity: float, watermark_intensity: float) -> Optional[np.ndarray]:
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        if scratch_intensity > 0:
            scratch_mask = self._detect_scratches_advanced(cv2_img, scratch_intensity)
            if scratch_mask is not None:
                mask = cv2.bitwise_or(mask, scratch_mask)
        
        if watermark_intensity > 0:
            watermark_mask = self._detect_watermark_advanced(cv2_img, watermark_intensity)
            if watermark_mask is not None:
                mask = cv2.bitwise_or(mask, watermark_mask)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_scratches_advanced(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        if intensity <= 0:
            return None
        
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        blur = cv2.medianBlur(gray, 21)
        diff = cv2.absdiff(gray, blur)
        
        threshold = max(5, int(30 - intensity * 20))
        _, binary = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        
        kernel_h = np.ones((1, max(3, int(15 * intensity))), np.uint8)
        kernel_v = np.ones((max(3, int(15 * intensity)), 1), np.uint8)
        
        lines_h = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_h)
        lines_v = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_v)
        
        line_mask = cv2.bitwise_or(lines_h, lines_v)
        
        edges = cv2.Canny(gray, 30, 100, apertureSize=3)
        
        min_line_length = max(20, int(50 * intensity))
        max_line_gap = max(5, int(15 * intensity))
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, 
                                 minLineLength=min_line_length, maxLineGap=max_line_gap)
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                line_length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                if line_length > min_line_length:
                    thickness = max(1, int(3 + intensity * 3))
                    cv2.line(mask, (x1, y1), (x2, y2), 255, thickness)
        
        mask = cv2.bitwise_or(mask, line_mask)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        min_area = max(10, int(30 * intensity))
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                x, y, cw, ch = cv2.boundingRect(contour)
                extend = int(2 + intensity * 4)
                x = max(0, x - extend)
                y = max(0, y - extend)
                cw = min(w - x, cw + extend * 2)
                ch = min(h - y, ch + extend * 2)
                cv2.rectangle(mask, (x, y), (x + cw, y + ch), 255, -1)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_watermark_advanced(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        if intensity <= 0:
            return None
        
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        l_blur_large = cv2.GaussianBlur(l, (int(31 + intensity * 30) | 1, 0), 0)
        l_diff_large = cv2.absdiff(l, l_blur_large)
        
        l_threshold = max(3, int(20 - intensity * 15))
        _, l_binary_large = cv2.threshold(l_diff_large, l_threshold, 255, cv2.THRESH_BINARY)
        
        sobelx = cv2.Sobel(l, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(l, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag = cv2.magnitude(sobelx, sobely)
        sobel_mag = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        edge_threshold = max(15, int(60 - intensity * 40))
        _, edge_binary = cv2.threshold(sobel_mag, edge_threshold, 255, cv2.THRESH_BINARY)
        
        kernel_size = max(2, int(3 + intensity * 5))
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        edge_dilated = cv2.dilate(edge_binary, kernel, iterations=2)
        edge_closed = cv2.morphologyEx(edge_dilated, cv2.MORPH_CLOSE, kernel)
        
        combined = cv2.bitwise_or(l_binary_large, edge_closed)
        
        std_map = self._compute_local_std(gray, window_size=max(5, int(15 + intensity * 10)))
        std_normalized = cv2.normalize(std_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        std_threshold = max(10, int(50 - intensity * 35))
        _, std_binary = cv2.threshold(std_normalized, std_threshold, 255, cv2.THRESH_BINARY_INV)
        
        combined = cv2.bitwise_or(combined, std_binary)
        
        text_mask = self._detect_text_regions_advanced(cv2_img, intensity)
        if text_mask is not None:
            combined = cv2.bitwise_or(combined, text_mask)
        
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        min_area = max(20, int(80 * intensity))
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area > min_area:
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = max(cw, ch) / max(1, min(cw, ch))
                
                if aspect_ratio > 1.2 or area > min_area * 2:
                    extend = int(3 + intensity * 6)
                    x = max(0, x - extend)
                    y = max(0, y - extend)
                    cw = min(w - x, cw + extend * 2)
                    ch = min(h - y, ch + extend * 2)
                    
                    cv2.rectangle(mask, (x, y), (x + cw, y + ch), 255, -1)
                    cv2.drawContours(mask, [contour], 0, 255, -1)
        
        if intensity > 0.5:
            small_mask = self._detect_small_watermarks(gray, intensity)
            if small_mask is not None:
                mask = cv2.bitwise_or(mask, small_mask)
        
        return mask if np.any(mask > 0) else None
    
    def _compute_local_std(self, gray: np.ndarray, window_size: int) -> np.ndarray:
        if window_size % 2 == 0:
            window_size += 1
        
        mean = cv2.blur(gray.astype(np.float32), (window_size, window_size))
        mean_sq = cv2.blur((gray.astype(np.float32) ** 2), (window_size, window_size))
        std = np.sqrt(mean_sq - mean ** 2)
        
        return std
    
    def _detect_text_regions_advanced(self, cv2_img: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        h, w = cv2_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, binary_inv_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        for binary in [binary_otsu, binary_inv_otsu]:
            kernel_h = np.ones((1, max(15, int(25 * intensity))), np.uint8)
            kernel_v = np.ones((max(3, int(5 * intensity)), 1), np.uint8)
            
            dilated = cv2.dilate(binary, kernel_h, iterations=1)
            eroded = cv2.erode(dilated, kernel_h, iterations=1)
            
            dilated_v = cv2.dilate(eroded, kernel_v, iterations=1)
            
            contours, _ = cv2.findContours(dilated_v, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = cw / max(1, ch)
                area = cv2.contourArea(contour)
                
                if (aspect_ratio > 1.5 and aspect_ratio < 50 and 
                    ch > 4 and ch < 150 and 
                    area > max(20, int(50 * intensity))):
                    extend = int(4 + intensity * 6)
                    x = max(0, x - extend)
                    y = max(0, y - extend)
                    cw = min(w - x, cw + extend * 2)
                    ch = min(h - y, ch + extend * 2)
                    
                    cv2.rectangle(mask, (x, y), (x + cw, y + ch), 255, -1)
        
        return mask if np.any(mask > 0) else None
    
    def _detect_small_watermarks(self, gray: np.ndarray, intensity: float) -> Optional[np.ndarray]:
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        for win_size in [15, 25, 35]:
            if win_size % 2 == 0:
                win_size += 1
            
            local_mean = cv2.blur(gray.astype(np.float32), (win_size, win_size))
            local_diff = np.abs(gray.astype(np.float32) - local_mean)
            
            threshold = max(5, int(15 - intensity * 10))
            _, binary = cv2.threshold(local_diff, threshold, 255, cv2.THRESH_BINARY)
            
            kernel = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            min_area = max(10, int(30 * intensity))
            max_area = max(200, int(500 * intensity))
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if min_area < area < max_area:
                    x, y, cw, ch = cv2.boundingRect(contour)
                    extend = int(2 + intensity * 3)
                    x = max(0, x - extend)
                    y = max(0, y - extend)
                    cw = min(w - x, cw + extend * 2)
                    ch = min(h - y, ch + extend * 2)
                    cv2.rectangle(mask, (x, y), (x + cw, y + ch), 255, -1)
        
        return mask if np.any(mask > 0) else None
    
    def _inpaint_with_detail_preservation(self, cv2_img: np.ndarray, mask: np.ndarray, intensity: float) -> np.ndarray:
        h, w = cv2_img.shape[:2]
        
        kernel = np.ones((3, 3), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel, iterations=int(1 + intensity))
        
        inpaint_radius = max(3, int(5 + intensity * 15))
        
        result = cv2.inpaint(cv2_img, mask_dilated, inpaint_radius, cv2.INPAINT_TELEA)
        
        if intensity > 0.5:
            result_ns = cv2.inpaint(cv2_img, mask_dilated, inpaint_radius // 2, cv2.INPAINT_NS)
            result = cv2.addWeighted(result, 0.6, result_ns, 0.4, 0)
        
        if intensity > 0.3:
            mask_3ch = cv2.cvtColor(mask_dilated, cv2.COLOR_GRAY2BGR)
            result = self._blend_edges_smoothly(result, cv2_img, mask_3ch, intensity)
        
        return result
    
    def _blend_edges_smoothly(self, inpainted: np.ndarray, original: np.ndarray, mask: np.ndarray, intensity: float) -> np.ndarray:
        blur_size = max(5, int(15 + intensity * 20))
        if blur_size % 2 == 0:
            blur_size += 1
        
        mask_float = mask.astype(np.float32) / 255.0
        mask_blurred = cv2.GaussianBlur(mask_float, (blur_size, blur_size), 0)
        
        blended = inpainted.astype(np.float32) * mask_blurred + original.astype(np.float32) * (1 - mask_blurred)
        blended = np.clip(blended, 0, 255).astype(np.uint8)
        
        return blended
    
    def _advanced_denoise(self, cv2_img: np.ndarray, denoise_level: float) -> np.ndarray:
        h, w = cv2_img.shape[:2]
        
        if denoise_level < 0.2:
            return cv2.bilateralFilter(cv2_img, 5, 30 * denoise_level, 30 * denoise_level)
        
        h_val = int(3 + denoise_level * 12)
        template_window = 7
        search_window = 21
        
        if max(h, w) > 800:
            scale = 800 / max(h, w)
            small_img = cv2.resize(cv2_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            
            denoised_small = cv2.fastNlMeansDenoisingColored(
                small_img, None, h_val, h_val, template_window, search_window
            )
            
            denoised = cv2.resize(denoised_small, (w, h), interpolation=cv2.INTER_CUBIC)
            
            if denoise_level > 0.5:
                detail_mask = self._extract_detail_mask(cv2_img, denoise_level)
                denoised = self._preserve_details(cv2_img, denoised, detail_mask)
            
            return denoised
        else:
            denoised = cv2.fastNlMeansDenoisingColored(
                cv2_img, None, h_val, h_val, template_window, search_window
            )
            
            if denoise_level > 0.5:
                detail_mask = self._extract_detail_mask(cv2_img, denoise_level)
                denoised = self._preserve_details(cv2_img, denoised, detail_mask)
            
            return denoised
    
    def _extract_detail_mask(self, original: np.ndarray, denoise_level: float) -> np.ndarray:
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_mag = cv2.magnitude(sobelx, sobely)
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_abs = np.abs(laplacian)
        
        combined = edge_mag + laplacian_abs * 0.5
        
        threshold = max(20, int(80 - denoise_level * 40))
        _, mask = cv2.threshold(combined, threshold, 255, cv2.THRESH_BINARY)
        
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        
        return mask
    
    def _preserve_details(self, original: np.ndarray, denoised: np.ndarray, detail_mask: np.ndarray) -> np.ndarray:
        mask_3ch = cv2.cvtColor(detail_mask, cv2.COLOR_GRAY2BGR)
        
        mask_float = mask_3ch.astype(np.float32) / 255.0
        
        blur_size = 11
        mask_blurred = cv2.GaussianBlur(mask_float, (blur_size, blur_size), 0)
        
        blend_factor = 0.3
        
        result = denoised.astype(np.float32) * (1 - mask_blurred * blend_factor) + \
                 original.astype(np.float32) * (mask_blurred * blend_factor)
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def _intelligent_sharpen(self, cv2_img: np.ndarray, sharpness: float, denoise_level: float) -> np.ndarray:
        if sharpness <= 0:
            return cv2_img
        
        h, w = cv2_img.shape[:2]
        
        if sharpness < 0.3:
            kernel = np.array([
                [-1, -1, -1],
                [-1,  9, -1],
                [-1, -1, -1]
            ]) * (0.3 + sharpness * 0.7)
            sharpened = cv2.filter2D(cv2_img, -1, kernel)
            return cv2.addWeighted(cv2_img, 0.7, sharpened, 0.3, 0)
        
        sigma = 1.0 + sharpness * 1.2
        amount = 0.5 + sharpness * 1.5
        
        blurred = cv2.GaussianBlur(cv2_img, (0, 0), sigma)
        
        sharpened = cv2.addWeighted(cv2_img, 1 + amount, blurred, -amount, 0)
        
        edge_mask = self._extract_edge_mask(cv2_img, sharpness)
        
        if edge_mask is not None and np.any(edge_mask > 0):
            edge_mask_3ch = cv2.cvtColor(edge_mask, cv2.COLOR_GRAY2BGR)
            mask_float = edge_mask_3ch.astype(np.float32) / 255.0
            
            blur_size = 7
            mask_blurred = cv2.GaussianBlur(mask_float, (blur_size, blur_size), 0)
            
            edge_enhanced = self._enhance_edges_only(cv2_img, sharpness)
            
            sharpened = sharpened.astype(np.float32) * (1 - mask_blurred * 0.3) + \
                       edge_enhanced.astype(np.float32) * (mask_blurred * 0.3)
            sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        
        if sharpness > 0.6:
            lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            l_blur = cv2.GaussianBlur(l, (0, 0), sigma / 2)
            l_sharp = cv2.addWeighted(l, 1 + amount * 0.4, l_blur, -amount * 0.4, 0)
            
            lab = cv2.merge((l_sharp, a, b))
            sharpened = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if denoise_level > 0.3:
            noise_mask = self._detect_noise_regions(cv2_img, denoise_level)
            if noise_mask is not None and np.any(noise_mask > 0):
                noise_mask_3ch = cv2.cvtColor(noise_mask, cv2.COLOR_GRAY2BGR)
                noise_mask_float = noise_mask_3ch.astype(np.float32) / 255.0
                
                original_float = cv2_img.astype(np.float32)
                sharpened_float = sharpened.astype(np.float32)
                
                blended = sharpened_float * (1 - noise_mask_float * 0.5) + \
                         original_float * (noise_mask_float * 0.5)
                sharpened = np.clip(blended, 0, 255).astype(np.uint8)
        
        return sharpened
    
    def _extract_edge_mask(self, cv2_img: np.ndarray, sharpness: float) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_mag = cv2.magnitude(sobelx, sobely)
        
        threshold = max(30, int(100 - sharpness * 50))
        _, mask = cv2.threshold(edge_mag, threshold, 255, cv2.THRESH_BINARY)
        
        return mask.astype(np.uint8) if np.any(mask > 0) else None
    
    def _enhance_edges_only(self, cv2_img: np.ndarray, sharpness: float) -> np.ndarray:
        lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        sigma = 1.5
        amount = 1.0 + sharpness
        
        l_blur = cv2.GaussianBlur(l, (0, 0), sigma)
        l_sharp = cv2.addWeighted(l, 1 + amount, l_blur, -amount, 0)
        
        lab = cv2.merge((l_sharp, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def _detect_noise_regions(self, cv2_img: np.ndarray, denoise_level: float) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        
        local_std = self._compute_local_std(gray, window_size=15)
        local_std = cv2.normalize(local_std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        threshold = max(30, int(80 - denoise_level * 40))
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
        
        clahe_clip = 1.0 + intensity * 3.0
        tile_size = max(2, int(10 - intensity * 6))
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
            factor = intensity * 0.6
            
            if avg_b > avg_r * 1.15:
                b_factor = avg_gray / avg_b if avg_b > 0 else 1.0
                b = b * (1 + (b_factor - 1) * factor)
            
            if avg_r < avg_g * 0.85:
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
        gamma = 1.0 - intensity * 0.15
        l = ((l / 255.0) ** gamma) * 255.0
        l = np.clip(l, 0, 255).astype(np.uint8)
        
        lab = cv2.merge((l, a, b))
        cv2_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if intensity > 0.6:
            saturation = 1.0 + intensity * 0.25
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
            pil_img = enhancer.enhance(1 + sharpness * 2.5)
        
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(pil_img)
            pil_img = enhancer.enhance(brightness)
        
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(pil_img)
            pil_img = enhancer.enhance(contrast)
        
        if repair_intensity > 0.5:
            pil_img = ImageOps.autocontrast(pil_img)
            enhancer = ImageEnhance.Color(pil_img)
            pil_img = enhancer.enhance(1 + repair_intensity * 0.4)
        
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
