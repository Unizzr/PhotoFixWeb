const AppState = {
    currentFileId: null,
    originalFileName: null,
    originalImageUrl: null,
    processedImageUrl: null,
    downloadUrl: null,
    isProcessing: false,
    currentView: 'compare'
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
    fileName: document.getElementById('fileName')
};

const sliderConfig = {
    repairIntensity: { defaultValue: 0.5, displayId: 'repairIntensityValue' },
    sharpness: { defaultValue: 0.5, displayId: 'sharpnessValue' },
    brightness: { defaultValue: 1.0, displayId: 'brightnessValue' },
    contrast: { defaultValue: 1.0, displayId: 'contrastValue' },
    denoise: { defaultValue: 0.3, displayId: 'denoiseValue' },
    scratchRemoval: { defaultValue: 0, displayId: 'scratchRemovalValue' },
    watermarkRemoval: { defaultValue: 0, displayId: 'watermarkRemovalValue' }
};

function init() {
    setupDragAndDrop();
    setupSliderListeners();
    setupButtonListeners();
    setupViewToggle();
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

        elements.fileName.textContent = `文件名: ${file.name}`;
        elements.originalImage.src = AppState.originalImageUrl;
        elements.processedImage.src = '';
        elements.singleImage.src = AppState.originalImageUrl;

        elements.downloadSection.style.display = 'none';
        elements.processBtn.disabled = false;

        showEditor();
        hideLoading();
        showToast('图片上传成功！', 'success');

    } catch (error) {
        hideLoading();
        showToast(error.message || '上传失败，请重试', 'error');
    }
}

function setupSliderListeners() {
    Object.keys(sliderConfig).forEach(key => {
        const slider = document.getElementById(key);
        const config = sliderConfig[key];
        const display = document.getElementById(config.displayId);

        if (slider && display) {
            slider.addEventListener('input', () => {
                display.textContent = parseFloat(slider.value).toFixed(1);
            });
        }
    });
}

function setupButtonListeners() {
    elements.processBtn.addEventListener('click', processImage);
    elements.resetBtn.addEventListener('click', resetParameters);
    elements.uploadNewBtn.addEventListener('click', showUpload);
    elements.downloadBtn.addEventListener('click', downloadImage);
}

async function processImage() {
    if (AppState.isProcessing || !AppState.currentFileId) {
        return;
    }

    AppState.isProcessing = true;
    elements.processBtn.disabled = true;
    showLoading('正在修复图片...');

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

        AppState.currentView = 'compare';
        updateView();

        hideLoading();
        showToast('图片修复完成！', 'success');

    } catch (error) {
        hideLoading();
        showToast(error.message || '处理失败，请重试', 'error');
    } finally {
        AppState.isProcessing = false;
        elements.processBtn.disabled = false;
    }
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
                showToast('请先修复图片', 'error');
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
}

function downloadImage() {
    if (!AppState.downloadUrl) {
        showToast('没有可下载的图片', 'error');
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
    }, 3000);
}

document.addEventListener('DOMContentLoaded', init);
