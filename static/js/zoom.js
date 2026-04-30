const ImageZoom = {
    currentZoom: 1,
    minZoom: 0.5,
    maxZoom: 3,
    zoomStep: 0.1,
    isPanning: false,
    lastX: 0,
    lastY: 0,
    translateX: 0,
    translateY: 0,
    
    zoomInBtn: null,
    zoomOutBtn: null,
    zoomResetBtn: null,
    zoomLevelDisplay: null,
    imageContainers: [],
    
    init() {
        this.zoomInBtn = document.getElementById('zoomIn');
        this.zoomOutBtn = document.getElementById('zoomOut');
        this.zoomResetBtn = document.getElementById('zoomReset');
        this.zoomLevelDisplay = document.getElementById('zoomLevel');
        
        this.imageContainers = [
            { container: document.getElementById('originalContainer'), image: document.getElementById('originalImage') },
            { container: document.getElementById('processedContainer'), image: document.getElementById('processedImage') },
            { container: document.getElementById('singleContainer'), image: document.getElementById('singleImage') }
        ];
        
        this.setupEventListeners();
        this.updateZoomDisplay();
    },
    
    setupEventListeners() {
        if (this.zoomInBtn) {
            this.zoomInBtn.addEventListener('click', () => this.zoomIn());
        }
        
        if (this.zoomOutBtn) {
            this.zoomOutBtn.addEventListener('click', () => this.zoomOut());
        }
        
        if (this.zoomResetBtn) {
            this.zoomResetBtn.addEventListener('click', () => this.resetZoom());
        }
        
        this.imageContainers.forEach(({ container, image }) => {
            if (container) {
                container.addEventListener('wheel', (e) => this.handleWheel(e, image));
                
                container.addEventListener('mousedown', (e) => this.startPan(e));
                container.addEventListener('mousemove', (e) => this.pan(e));
                container.addEventListener('mouseup', () => this.endPan());
                container.addEventListener('mouseleave', () => this.endPan());
                
                container.addEventListener('touchstart', (e) => this.handleTouchStart(e));
                container.addEventListener('touchmove', (e) => this.handleTouchMove(e));
                container.addEventListener('touchend', () => this.endPan());
            }
        });
        
        document.addEventListener('keydown', (e) => {
            if (e.key === '+' || e.key === '=') {
                if (e.ctrlKey || e.metaKey) {
                    e.preventDefault();
                    this.zoomIn();
                }
            } else if (e.key === '-') {
                if (e.ctrlKey || e.metaKey) {
                    e.preventDefault();
                    this.zoomOut();
                }
            } else if (e.key === '0') {
                if (e.ctrlKey || e.metaKey) {
                    e.preventDefault();
                    this.resetZoom();
                }
            }
        });
    },
    
    handleWheel(e, targetImage) {
        e.preventDefault();
        
        const delta = e.deltaY > 0 ? -this.zoomStep : this.zoomStep;
        const newZoom = Math.max(this.minZoom, Math.min(this.maxZoom, this.currentZoom + delta));
        
        if (newZoom !== this.currentZoom) {
            this.setZoom(newZoom);
        }
    },
    
    startPan(e) {
        if (this.currentZoom <= 1) return;
        
        const isTouch = e.touches && e.touches.length > 0;
        this.isPanning = true;
        this.lastX = isTouch ? e.touches[0].clientX : e.clientX;
        this.lastY = isTouch ? e.touches[0].clientY : e.clientY;
        
        document.body.style.cursor = 'grabbing';
    },
    
    pan(e) {
        if (!this.isPanning) return;
        
        const isTouch = e.touches && e.touches.length > 0;
        const currentX = isTouch ? e.touches[0].clientX : e.clientX;
        const currentY = isTouch ? e.touches[0].clientY : e.clientY;
        
        const deltaX = currentX - this.lastX;
        const deltaY = currentY - this.lastY;
        
        this.translateX += deltaX;
        this.translateY += deltaY;
        
        this.applyTransform();
        
        this.lastX = currentX;
        this.lastY = currentY;
    },
    
    endPan() {
        this.isPanning = false;
        document.body.style.cursor = 'default';
    },
    
    handleTouchStart(e) {
        if (e.touches.length === 1) {
            this.startPan(e);
        }
    },
    
    handleTouchMove(e) {
        if (e.touches.length === 1) {
            this.pan(e);
        }
    },
    
    zoomIn() {
        const newZoom = Math.min(this.maxZoom, this.currentZoom + this.zoomStep);
        this.setZoom(newZoom);
    },
    
    zoomOut() {
        const newZoom = Math.max(this.minZoom, this.currentZoom - this.zoomStep);
        this.setZoom(newZoom);
    },
    
    resetZoom() {
        this.setZoom(1);
        this.translateX = 0;
        this.translateY = 0;
        this.applyTransform();
    },
    
    setZoom(zoomLevel) {
        if (zoomLevel < this.minZoom || zoomLevel > this.maxZoom) {
            zoomLevel = Math.max(this.minZoom, Math.min(this.maxZoom, zoomLevel));
        }
        
        this.currentZoom = zoomLevel;
        
        if (this.currentZoom <= 1) {
            this.translateX = 0;
            this.translateY = 0;
        }
        
        this.applyTransform();
        this.updateZoomDisplay();
    },
    
    applyTransform() {
        this.imageContainers.forEach(({ image }) => {
            if (image) {
                const scale = this.currentZoom;
                const x = this.translateX;
                const y = this.translateY;
                
                image.style.transform = `scale(${scale}) translate(${x}px, ${y}px)`;
                image.style.transformOrigin = 'center center';
            }
        });
    },
    
    updateZoomDisplay() {
        if (this.zoomLevelDisplay) {
            this.zoomLevelDisplay.textContent = `${Math.round(this.currentZoom * 100)}%`;
        }
    }
};

document.addEventListener('DOMContentLoaded', () => {
    ImageZoom.init();
});
