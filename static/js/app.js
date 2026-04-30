const AppState = {
    currentFileId: null,
    originalFileName: null,
    originalImageUrl: null,
    processedImageUrl: null,
    downloadUrl: null,
    isProcessing: false,
    currentView: 'compare',
    autoRepair: false,
    debounceTimer: null,
    debounceDelay: 800,
    lastParams: {},
    hasProcessed: false
};

const elements = {
    uploadSection: document.getElementById('uploadSection'),
    editorSection: document.getElementById('editorSection'),
    uploadArea: document.getElementById('uploadArea'),
    fileInput: document.getElementById('fileInput'),
    originalImage: document.getElementById('originalImage'),
    processedImage: document.getElementById('processedImage'),
    singleImage: document.getElementById('singleImage'),
    compareView: document.getElementById('compareView'),
    singleView: document.getElementById('singleView'),
    compareDivider: document.getElementById('compareDivider'),
    viewButtons: document.querySelectorAll('.view-btn'),
    processBtn: document.getElementById('processBtn'),
    resetBtn: document.getElementById('resetBtn'),
    uploadNewBtn: document.getElementById('uploadNewBtn'),
    downloadBtn: document.getElementById('downloadBtn'),
    downloadSection: document.getElementById('downloadSection'),
    loadingOverlay: document.getElementById('loadingOverlay'),
    loadingText: document.getElementById('loadingText'),
    toast: document.getElementById('toast'),
    fileName: document.getElementById('fileName'),
    processedPlaceholder: document.getElementById('processedPlaceholder'),
    processingOverlay: document.getElementById('processingOverlay'),
    step1: document.getElementById('step1'),
    step2: document.getElementById('step2'),
    step3: document.getElementById('step3'),
    step4: document.getElementById('step4')
};

const sliderConfig = {
    repairIntensity: { defaultValue: 0.5, displayId: 'repairIntensityValue', label: '修复强度' },
    sharpness: { defaultValue: 0.5, displayId: 'sharpnessValue', label: '清晰度' },
    brightness: { defaultValue: 1.0, displayId: 'brightnessValue', label: '亮度' },
    contrast: { defaultValue: 1.0, displayId: 'contrastValue', label: '对比度' },
    denoise: { defaultValue: 0.3, displayId: 'denoiseValue', label: '降噪程度' },
    scratchRemoval: { defaultValue: 0, displayId: 'scratchRemovalValue', label: '划痕去除' },
    watermarkRemoval: { defaultValue: 0, displayId: 'watermarkRemovalValue', label: '水印消除' }
};

function init() {
    setupDragAndDrop();
    setupSliderListeners();
    setupButtonListeners();
    setupViewToggle();
    setupImageErrorHandling();
}

function setupDragAndDrop() {
    const area = elements.uploadArea;
    
    area.addEventListener('click', () => {
        elements.fileInput.click();
    });

    area.addEventListener('dragover', (e) => {
        e.preventDefault();
        area.classList.add('drag-over');
    });

    area.addEventListener('dragleave', (e) => {
        e.preventDefault();
        area.classList.remove('drag-over');
    });

    area.addEventListener('drop', (e) => {
        e.preventDefault();
        area.classList.remove('drag-over');
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });

    elements.fileInput.addEventListener('change', (e) => {
        const files = e.target.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });
}

async function handleFileSelect(file) {
    if (!file.type.startsWith('image/')) {
        showToast('请选择图片文件', 'error');
        return;
    }

    const maxSize = 50 * 1024 * 1024;
    if (file.size > maxSize) {
        showToast('文件大小超过50MB限制', 'error');
        return;
    }

    showLoading('正在上传图片...');

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || '上传失败');
        }

        AppState.currentFileId = result.file_id;
        AppState.originalFileName = result.filename;
        AppState.originalImageUrl = result.original_url;
        AppState.processedImageUrl = null;
        AppState.downloadUrl = null;
        AppState.lastParams = getCurrentParams();
        AppState.hasProcessed = false;

        elements.fileName.textContent = `文件名: ${file.name}`;
        elements.originalImage.src = AppState.originalImageUrl;
        
        resetProcessedState();

        elements.downloadSection.style.display = 'none';
        elements.processBtn.disabled = false;

        showEditor();
        hideLoading();
        showToast('图片上传成功！调整参数后点击"开始修复"', 'success');

    } catch (error) {
        hideLoading();
        showToast(error.message || '上传失败，请重试', 'error');
    }
}

function resetProcessedState() {
    elements.processedImage.src = '';
    elements.processedPlaceholder.classList.remove('hidden');
    elements.processingOverlay.style.display = 'none';
    
    resetProcessingSteps();
}

function resetProcessingSteps() {
    [elements.step1, elements.step2, elements.step3, elements.step4].forEach(step => {
        step.classList.remove('active', 'completed');
    });
}

function animateProcessingSteps() {
    resetProcessingSteps();
    
    const steps = [elements.step1, elements.step2, elements.step3, elements.step4];
    let currentStep = 0;
    
    const interval = setInterval(() => {
        if (!AppState.isProcessing) {
            clearInterval(interval);
            return;
        }
        
        if (currentStep > 0) {
            steps[currentStep - 1].classList.remove('active');
            steps[currentStep - 1].classList.add('completed');
        }
        
        if (currentStep < steps.length) {
            steps[currentStep].classList.add('active');
            currentStep++;
        } else {
            currentStep = 0;
            resetProcessingSteps();
        }
    }, 800);
}

function setupSliderListeners() {
    Object.keys(sliderConfig).forEach(key => {
        const slider = document.getElementById(key);
        const config = sliderConfig[key];
        const display = document.getElementById(config.displayId);

        if (slider && display) {
            slider.addEventListener('input', () => {
                const value = parseFloat(slider.value);
                display.textContent = value.toFixed(1);
                display.classList.add('param-changed');
                setTimeout(() => display.classList.remove('param-changed'), 300);
                
                if (AppState.currentFileId && !AppState.isProcessing) {
                    if (AppState.autoRepair) {
                        debounceProcess();
                    }
                }
            });
            
            slider.addEventListener('change', () => {
                if (AppState.currentFileId && !AppState.autoRepair) {
                    const currentParams = getCurrentParams();
                    if (haveParamsChanged(currentParams, AppState.lastParams)) {
                        if (AppState.hasProcessed) {
                            showToast('参数已调整，点击"开始修复"应用新效果', 'info');
                        }
                    }
                }
            });
        }
    });
}

function getCurrentParams() {
    const params = {};
    Object.keys(sliderConfig).forEach(key => {
        const slider = document.getElementById(key);
        if (slider) {
            params[key] = parseFloat(slider.value);
        }
    });
    return params;
}

function haveParamsChanged(params1, params2) {
    const keys = Object.keys({...params1, ...params2});
    for (const key of keys) {
        if (params1[key] !== params2[key]) {
            return true;
        }
    }
    return false;
}

function debounceProcess() {
    if (AppState.debounceTimer) {
        clearTimeout(AppState.debounceTimer);
    }
    
    AppState.debounceTimer = setTimeout(() => {
        if (AppState.currentFileId && !AppState.isProcessing) {
            processImage();
        }
    }, AppState.debounceDelay);
}

function setupButtonListeners() {
    elements.processBtn.addEventListener('click', () => {
        if (AppState.currentFileId) {
            processImage();
        }
    });
    elements.resetBtn.addEventListener('click', resetParameters);
    elements.uploadNewBtn.addEventListener('click', showUpload);
    elements.downloadBtn.addEventListener('click', downloadImage);
}

async function processImage() {
    if (AppState.isProcessing || !AppState.currentFileId) {
        return;
    }

    AppState.isProcessing = true;
    AppState.lastParams = getCurrentParams();
    AppState.hasProcessed = true;
    
    elements.processBtn.disabled = true;
    elements.processBtn.textContent = '修复中...';
    
    elements.processedPlaceholder.classList.add('hidden');
    elements.processingOverlay.style.display = 'flex';
    animateProcessingSteps();

    try {
        const formData = new FormData();
        formData.append('file_id', AppState.currentFileId);
        formData.append('original_filename', AppState.originalFileName || 'photo');
        
        Object.keys(sliderConfig).forEach(key => {
            const slider = document.getElementById(key);
            if (slider) {
                formData.append(key, slider.value);
            }
        });

        const response = await fetch('/api/process', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || '处理失败');
        }

        AppState.processedImageUrl = result.processed_url;
        AppState.downloadUrl = result.download_url;

        elements.processedImage.src = AppState.processedImageUrl;
        elements.singleImage.src = AppState.processedImageUrl;
        elements.downloadSection.style.display = 'flex';

        elements.processingOverlay.style.display = 'none';
        elements.processedPlaceholder.classList.add('hidden');

        if (AppState.currentView !== 'compare') {
            AppState.currentView = 'compare';
            updateView();
            
            elements.viewButtons.forEach(btn => {
                btn.classList.remove('active');
                if (btn.dataset.view === 'compare') {
                    btn.classList.add('active');
                }
            });
        }

        showToast('图片修复完成！可拖动滑块对比效果', 'success');

    } catch (error) {
        elements.processingOverlay.style.display = 'none';
        if (!AppState.processedImageUrl) {
            elements.processedPlaceholder.classList.remove('hidden');
        }
        showToast(error.message || '处理失败，请重试', 'error');
    } finally {
        AppState.isProcessing = false;
        elements.processBtn.disabled = false;
        elements.processBtn.textContent = '开始修复';
        resetProcessingSteps();
    }
}

function setupImageErrorHandling() {
    const images = [
        elements.originalImage,
        elements.processedImage,
        elements.singleImage
    ];
    
    images.forEach(img => {
        if (img) {
            img.addEventListener('error', (e) => {
                console.error('图片加载失败:', e.target.src);
            });
        }
    });
}

function resetParameters() {
    Object.keys(sliderConfig).forEach(key => {
        const config = sliderConfig[key];
        const slider = document.getElementById(key);
        const display = document.getElementById(config.displayId);

        if (slider && display) {
            slider.value = config.defaultValue;
            display.textContent = config.defaultValue.toFixed(1);
        }
    });

    showToast('参数已重置', 'success');
}

function setupViewToggle() {
    elements.viewButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            elements.viewButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            AppState.currentView = btn.dataset.view;
            updateView();
        });
    });
}

function updateView() {
    switch (AppState.currentView) {
        case 'compare':
            elements.compareView.style.display = 'flex';
            elements.singleView.style.display = 'none';
            break;
        case 'original':
            elements.compareView.style.display = 'none';
            elements.singleView.style.display = 'flex';
            elements.singleImage.src = AppState.originalImageUrl;
            break;
        case 'processed':
            elements.compareView.style.display = 'none';
            elements.singleView.style.display = 'flex';
            if (AppState.processedImageUrl) {
                elements.singleImage.src = AppState.processedImageUrl;
            } else {
                elements.singleImage.src = AppState.originalImageUrl;
                showToast('请先点击"开始修复"', 'error');
            }
            break;
    }
}

function showEditor() {
    elements.uploadSection.style.display = 'none';
    elements.editorSection.style.display = 'block';
}

function showUpload() {
    elements.editorSection.style.display = 'none';
    elements.uploadSection.style.display = 'flex';
    elements.fileInput.value = '';
    
    if (AppState.debounceTimer) {
        clearTimeout(AppState.debounceTimer);
        AppState.debounceTimer = null;
    }
}

function downloadImage() {
    if (!AppState.downloadUrl) {
        showToast('没有可下载的图片，请先修复', 'error');
        return;
    }

    const link = document.createElement('a');
    const originalName = AppState.originalFileName || 'photo';
    const baseName = originalName.substring(0, originalName.lastIndexOf('.')) || originalName;
    link.href = AppState.downloadUrl + `?original_name=${encodeURIComponent(baseName + '_repaired.jpg')}`;
    link.download = baseName + '_repaired.jpg';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);

    showToast('开始下载...', 'success');
}

function showLoading(text) {
    elements.loadingText.textContent = text;
    elements.loadingOverlay.style.display = 'flex';
}

function hideLoading() {
    elements.loadingOverlay.style.display = 'none';
}

function showToast(message, type = 'info') {
    const toast = elements.toast;
    toast.textContent = message;
    toast.className = 'toast';
    
    if (type === 'success') {
        toast.classList.add('success');
    } else if (type === 'error') {
        toast.classList.add('error');
    }
    
    toast.classList.add('show');
    
    setTimeout(() => {
        toast.classList.remove('show');
    }, 4000);
}

document.addEventListener('DOMContentLoaded', init);
