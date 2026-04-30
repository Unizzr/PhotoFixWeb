from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import uuid
import os
from typing import Optional
from .config import UPLOAD_DIR, PROCESSED_DIR, STATIC_DIR, BASE_DIR, ALLOWED_EXTENSIONS, MAX_FILE_SIZE
from .image_processor import process_image


app = FastAPI(
    title="PhotoFix Web - AI图片修复工具",
    description="本地离线运行的AI图片修复Web应用",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def get_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse(content="<h1>请运行应用初始化脚本</h1>", status_code=500)
    return FileResponse(str(index_path))


@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="没有选择文件")
    
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式。支持的格式: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    file_content = await file.read()
    if len(file_content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"文件大小超过限制。最大支持: {MAX_FILE_SIZE // (1024*1024)}MB"
        )
    
    file_id = uuid.uuid4().hex
    saved_filename = f"{file_id}{file_ext}"
    saved_path = UPLOAD_DIR / saved_filename
    
    with open(saved_path, "wb") as f:
        f.write(file_content)
    
    return JSONResponse({
        "success": True,
        "file_id": file_id,
        "filename": file.filename,
        "original_url": f"/api/original/{file_id}{file_ext}"
    })


@app.get("/api/original/{filename}")
async def get_original_image(filename: str):
    file_path = UPLOAD_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(str(file_path))


@app.post("/api/process")
async def process_uploaded_image(
    file_id: str = Form(...),
    original_filename: str = Form(...),
    repair_intensity: float = Form(0.5),
    sharpness: float = Form(0.5),
    brightness: float = Form(1.0),
    contrast: float = Form(1.0),
    denoise_level: float = Form(0.3),
    scratch_removal: float = Form(0.0),
    watermark_removal: float = Form(0.0)
):
    original_path = None
    for ext in ALLOWED_EXTENSIONS:
        check_path = UPLOAD_DIR / f"{file_id}{ext}"
        if check_path.exists():
            original_path = check_path
            break
    
    if not original_path:
        raise HTTPException(status_code=404, detail="原图不存在，请重新上传")
    
    params = {
        "repair_intensity": repair_intensity,
        "sharpness": sharpness,
        "brightness": brightness,
        "contrast": contrast,
        "denoise_level": denoise_level,
        "scratch_removal": scratch_removal,
        "watermark_removal": watermark_removal
    }
    
    try:
        processed_path = process_image(original_path, params)
        processed_filename = processed_path.name
        
        return JSONResponse({
            "success": True,
            "processed_url": f"/api/processed/{processed_filename}",
            "download_url": f"/api/download/{processed_filename}",
            "original_name": original_filename
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")


@app.get("/api/processed/{filename}")
async def get_processed_image(filename: str):
    file_path = PROCESSED_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(str(file_path))


@app.get("/api/download/{filename}")
async def download_processed_image(filename: str, original_name: Optional[str] = None):
    file_path = PROCESSED_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    
    download_name = original_name or "repaired_photo.jpg"
    if not download_name.lower().endswith(('.jpg', '.jpeg')):
        download_name = f"{Path(download_name).stem}_repaired.jpg"
    
    return FileResponse(
        str(file_path),
        media_type="image/jpeg",
        filename=download_name
    )


@app.get("/api/health")
async def health_check():
    return JSONResponse({"status": "ok", "message": "服务运行正常"})


def cleanup_old_files():
    import time
    now = time.time()
    max_age = 3600
    
    for directory in [UPLOAD_DIR, PROCESSED_DIR]:
        if directory.exists():
            for file_path in directory.iterdir():
                if file_path.is_file():
                    if now - file_path.stat().st_mtime > max_age:
                        try:
                            file_path.unlink()
                        except:
                            pass


@app.on_event("startup")
async def startup_event():
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(STATIC_DIR, exist_ok=True)
    cleanup_old_files()
