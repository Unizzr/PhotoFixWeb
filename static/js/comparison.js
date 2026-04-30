const ComparisonSlider = {
    isDragging: false,
    divider: null,
    compareView: null,
    initialPosition: 0.5,
    
    init() {
        this.divider = document.getElementById('compareDivider');
        this.compareView = document.getElementById('compareView');
        
        if (!this.divider || !this.compareView) {
            return;
        }
        
        this.setupEventListeners();
        this.setPosition(this.initialPosition);
    },
    
    setupEventListeners() {
        this.divider.addEventListener('mousedown', (e) => {
            e.preventDefault();
            this.isDragging = true;
            this.divider.style.cursor = 'ew-resize';
            document.body.style.cursor = 'ew-resize';
        });
        
        document.addEventListener('mousemove', (e) => {
            if (!this.isDragging) return;
            this.handleMove(e.clientX);
        });
        
        document.addEventListener('mouseup', () => {
            this.isDragging = false;
            this.divider.style.cursor = 'ew-resize';
            document.body.style.cursor = 'default';
        });
        
        this.divider.addEventListener('touchstart', (e) => {
            e.preventDefault();
            this.isDragging = true;
            const touch = e.touches[0];
            this.lastTouchX = touch.clientX;
        });
        
        document.addEventListener('touchmove', (e) => {
            if (!this.isDragging) return;
            const touch = e.touches[0];
            this.handleMove(touch.clientX);
        });
        
        document.addEventListener('touchend', () => {
            this.isDragging = false;
        });
        
        this.compareView.addEventListener('click', (e) => {
            if (e.target === this.divider || this.divider.contains(e.target)) {
                return;
            }
            const rect = this.compareView.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const position = x / rect.width;
            this.setPosition(position);
        });
    },
    
    handleMove(clientX) {
        const rect = this.compareView.getBoundingClientRect();
        const x = clientX - rect.left;
        const position = Math.max(0, Math.min(1, x / rect.width));
        this.setPosition(position);
    },
    
    setPosition(position) {
        if (position < 0 || position > 1) {
            position = Math.max(0, Math.min(1, position));
        }
        
        const percent = position * 100;
        this.divider.style.left = `${percent}%`;
        
        const originalWrapper = document.querySelector('.original-wrapper');
        const processedWrapper = document.querySelector('.processed-wrapper');
        
        if (originalWrapper && processedWrapper) {
            originalWrapper.style.flex = `${position}`;
            processedWrapper.style.flex = `${1 - position}`;
        }
    }
};

document.addEventListener('DOMContentLoaded', () => {
    ComparisonSlider.init();
});
