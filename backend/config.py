"""
配置文件
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

# 数据目录
DATA_DIR = os.path.join(ROOT_DIR, "data")
NOVELS_DIR = os.path.join(DATA_DIR, "novels")
VECTOR_STORE_DIR = os.path.join(DATA_DIR, "vector_store")

# 模型目录（用于存放下载的模型）
MODELS_DIR = os.path.join(ROOT_DIR, "models")

# 确保目录存在
os.makedirs(NOVELS_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# 模型配置
# MODEL_PATH = "Qwen/Qwen2.5-0.5B-Instruct"  # 本地Qwen LLM模型路径
MODEL_PATH = "D:\\models\\Qwen2.5-0.5B-Instruct"

# Embedding模型配置
# 选项1: 使用HuggingFace模型ID（首次会下载）
# EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"  # 修改为你的本地路径
# 选项2: 使用本地路径（推荐）
EMBEDDING_MODEL = "D:\\models\\Qwen3-Embedding-0.6B" 

# Embedding模型本地缓存路径（如果使用HuggingFace下载）
EMBEDDING_CACHE_DIR = os.path.join(MODELS_DIR, "embedding_cache")

# 文本分块配置
CHUNK_SIZE = 500  # 每块字符数
CHUNK_OVERLAP = 100  # 重叠字符数

# 检索配置
TOP_K = 5  # 检索top-k个相关文档片段

# 生成配置
MAX_NEW_TOKENS = 512  # 最大生成token数
TEMPERATURE = 0.7  # 生成温度
TOP_P = 0.9  # nucleus sampling参数

# Flask配置
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
DEBUG = True

# 上传文件配置
MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50MB
ALLOWED_EXTENSIONS = {'txt'}

AUTHOR = "LJX" 