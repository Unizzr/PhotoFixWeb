# PhotoFix Web - AI图片修复工具

一个本地离线运行的AI图片修复Web应用，提供老照片修复、模糊变清晰、划痕去除、水印消除等功能，所有处理均在本地完成，保护您的隐私安全。

## 功能特性

- **老照片修复**：恢复老旧、褪色的照片
- **模糊变清晰**：增强图片清晰度和细节
- **划痕去除**：修复老照片的划痕和折痕
- **水印消除**：去除图片中的文字和水印
- **本地离线**：所有处理均在本地完成，无需上传到云端
- **隐私保护**：图片仅存储在您的本地设备
- **实时预览**：修复前后对比视图，支持拖拽对比
- **参数调节**：丰富的可调节参数，满足不同需求
- **多格式支持**：支持 JPG、PNG、GIF、BMP、WebP 格式

## 技术栈

- **后端**：FastAPI 0.109.0
- **前端**：纯 HTML/CSS/JavaScript
- **图像处理**：Pillow 10.2.0
- **服务器**：Uvicorn 0.27.0

## 快速开始

### 环境要求

- Python 3.8+
- pip 包管理器

### Windows 系统

1. 双击运行 `start.bat` 脚本
2. 脚本会自动检查Python环境、安装依赖并启动服务
3. 打开浏览器访问 http://localhost:8000

### 手动安装

```bash
# 1. 克隆或下载项目
cd PhotoFixWeb

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动服务
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 4. 打开浏览器访问
# http://localhost:8000
```

## 项目结构

```
PhotoFixWeb/
├── app/                    # 后端代码
│   ├── __init__.py
│   ├── config.py          # 配置文件
│   ├── image_processor.py # 图像处理核心
│   └── main.py            # FastAPI主入口
├── static/                 # 前端静态文件
│   ├── css/
│   │   └── style.css      # 样式文件
│   ├── js/
│   │   ├── app.js         # 主应用逻辑
│   │   ├── comparison.js  # 对比视图逻辑
│   │   └── zoom.js        # 缩放功能
│   └── index.html         # 主页面
├── uploads/               # 上传文件存储目录
├── processed/             # 处理后文件存储目录
├── requirements.txt       # Python依赖列表
├── start.bat             # Windows启动脚本
└── README.md             # 项目说明文档
```

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 主页 |
| `/api/upload` | POST | 上传图片 |
| `/api/process` | POST | 处理图片 |
| `/api/original/{filename}` | GET | 获取原始图片 |
| `/api/processed/{filename}` | GET | 获取处理后图片 |
| `/api/download/{filename}` | GET | 下载处理后图片 |
| `/api/health` | GET | 健康检查 |

## 配置说明

在 `app/config.py` 中可以修改以下配置：

- `MAX_FILE_SIZE`：最大文件大小（默认 50MB）
- `ALLOWED_EXTENSIONS`：允许的图片格式
- `UPLOAD_DIR`：上传文件存储目录
- `PROCESSED_DIR`：处理后文件存储目录

## 可调节参数

| 参数 | 默认值 | 范围 | 说明 |
|------|--------|------|------|
| 修复强度 | 0.5 | 0-1 | 控制整体修复效果的强度 |
| 清晰度 | 0.5 | 0-1 | 增强图片边缘细节 |
| 降噪程度 | 0.3 | 0-1 | 去除照片噪点和颗粒 |
| 亮度 | 1.0 | 0.5-1.5 | 调整图片明暗度 |
| 对比度 | 1.0 | 0.5-2.0 | 增强明暗层次 |
| 划痕去除 | 0.0 | 0-1 | 修复老照片的划痕和折痕 |
| 水印消除 | 0.0 | 0-1 | 去除文字和水印 |

## 注意事项

1. **文件大小限制**：单张图片最大支持 50MB
2. **临时文件**：上传的图片会保存 1 小时后自动清理
3. **本地处理**：所有图像处理均在本地完成，无需联网
4. **AI模型**：当前版本使用基础图像处理算法，AI模型支持已预留接口

## 开发说明

如需扩展功能，可以在 `app/image_processor.py` 中添加新的处理器：

```python
from .image_processor import ImageProcessorBase

class CustomProcessor(ImageProcessorBase):
    def process(self, image_path, params):
        # 实现自定义处理逻辑
        pass
```

## 许可证

本项目仅供学习和个人使用。

## 联系方式

如有问题或建议，欢迎提交 Issue。
