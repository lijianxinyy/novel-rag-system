# 快速开始指南

## 🚀 快速安装和运行

### 1. 环境准备

#### 系统要求
- Python 3.8+
- 至少 8GB RAM
- （推荐）NVIDIA GPU with CUDA支持

#### 创建虚拟环境
```bash
# Linux/Mac
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 2. 安装依赖

```bash
cd backend
pip install -r requirements.txt
```

**注意**：首次安装可能需要较长时间，因为需要下载transformers、torch等大型依赖包。

### 3. 配置模型路径

编辑 `backend/config.py`，确保模型路径正确：

```python
# 修改为你的本地模型路径
MODEL_PATH = "Qwen/Qwen2.5-0.5B-Instruct"  
# 或者绝对路径
# MODEL_PATH = "/home/user/models/Qwen2.5-0.5B-Instruct"
```

### 4. 准备小说文件

将你的小说文件（TXT格式，UTF-8编码）放入 `data/novels/` 目录：

```bash
# 从项目根目录
mkdir -p data/novels
cp your_novel.txt data/novels/
```

**推荐小说格式**：
- 编码：UTF-8
- 大小：建议不超过10MB（大文件会自动分批处理）
- 格式：纯文本，章节使用"第X章"标识

### 5. 启动服务

```bash
cd backend
python app.py
```

看到以下输出说明启动成功：

```
============================================================
小说RAG系统启动中...
前端访问地址: http://0.0.0.0:5000
API文档: http://0.0.0.0:5000/api/status
============================================================

正在加载模型: Qwen/Qwen2.5-0.5B-Instruct
使用设备: cuda
模型加载完成！
正在加载嵌入模型: 
嵌入模型加载完成！
```

### 6. 访问前端

打开浏览器访问：`http://localhost:5000`

或者直接打开 `frontend/index.html` 文件。

## 📖 使用流程

### 步骤1：上传小说

1. 点击"上传小说"按钮
2. 选择TXT格式的小说文件
3. 等待处理完成（会显示文档统计信息）

**处理时间参考**：
- 1MB文件：约30-60秒
- 5MB文件：约2-5分钟
- 依赖于硬件性能

### 步骤2：开始提问

在输入框输入问题，支持以下类型：

#### 查找类问题
```
- 主角叫什么名字？
- 第三章讲了什么？
- 在哪一章出现了XX情节？
```

#### 分析类问题
```
- 分析主角和配角的关系
- 这个情节有什么深层含义？
- 作者为什么要这样安排？
```

#### 归纳类问题
```
- 归纳前五章的主要内容
- 总结主角的性格特点
- 概括小说的情节发展
```

#### 总结类问题
```
- 这本小说的主题是什么？
- 作者想表达什么思想？
- 这本书的核心价值观是什么？
```

### 步骤3：查看回答

系统会显示：
- **答案内容**：基于小说内容的综合回答
- **问题类型**：自动识别的问题类型
- **推理过程**：系统的思考步骤
- **参考片段**：答案的来源片段

## 🔧 常见问题排查

### Q1: 模型加载失败

**错误信息**：`OSError: Can't load tokenizer for 'Qwen/Qwen2.5-0.5B-Instruct'`

**解决方法**：
1. 确认模型文件夹存在且路径正确
2. 检查config.py中的MODEL_PATH配置
3. 确保模型文件完整（包含config.json, tokenizer.json等）

### Q2: 内存不足

**错误信息**：`CUDA out of memory` 或 `MemoryError`

**解决方法**：
1. 减小CHUNK_SIZE（在config.py中）
2. 减少TOP_K检索数量
3. 使用CPU模式（自动降级）
4. 关闭其他占用内存的程序

### Q3: 中文乱码

**解决方法**：
1. 确保小说文件为UTF-8编码
2. 如果是GBK编码，系统会自动尝试转换
3. 可使用记事本另存为UTF-8编码

### Q4: 回答质量不佳

**优化建议**：
1. 增加TOP_K值（获取更多上下文）
2. 调整TEMPERATURE（降低温度使回答更确定）
3. 使用更大的Qwen模型（如Qwen2.5-7B）
4. 优化小说文本格式（清晰的章节划分）

### Q5: API连接失败

**错误信息**：`Failed to fetch`

**解决方法**：
1. 确认后端服务已启动
2. 检查端口5000是否被占用
3. 尝试修改config.py中的FLASK_PORT
4. 检查防火墙设置

## 💡 高级使用技巧

### 1. 批量处理多个小说

```python
# 在backend目录创建批量处理脚本
from services import DocumentProcessor, VectorStore

processor = DocumentProcessor()
vector_store = VectorStore()

novels = ['novel1.txt', 'novel2.txt', 'novel3.txt']
all_chunks = []

for novel in novels:
    chunks = processor.process_novel(f'../data/novels/{novel}')
    all_chunks.extend(chunks)

vector_store.build_index(all_chunks)
vector_store.save()
```

### 2. 调整生成参数

在 `backend/config.py` 中调整：

```python
# 更长的回答
MAX_NEW_TOKENS = 1024

# 更有创造性
TEMPERATURE = 0.9

# 更确定性
TEMPERATURE = 0.3

# 更多样性
TOP_P = 0.95
```

### 3. 使用更强大的模型

```python
# config.py
MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"  # 更大更准确
```

### 4. 持久化向量存储

向量存储会自动保存到 `data/vector_store/`，下次启动时可以直接加载：

```python
# 在routes/api.py中已实现
vector_store.load()  # 加载已有索引
```

## 📊 性能优化

### CPU优化
```python
# 使用更小的batch size
# 在document_processor.py中减小chunk_size
CHUNK_SIZE = 300
```

### GPU优化
```python
# 安装GPU版本的faiss
pip install faiss-gpu

# 使用半精度（FP16）
# 模型会自动使用torch.float16
```

### 网络优化
```python
# 预下载嵌入模型
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
model.save('local_embedding_model')

# 然后修改config.py
EMBEDDING_MODEL = 'local_embedding_model'
```

## 🎯 下一步

1. **尝试不同类型的问题**：测试系统对各类问题的理解能力
2. **上传不同风格的小说**：看看系统在不同类型文本上的表现
3. **调整参数优化**：根据实际效果调整配置参数
4. **扩展功能**：参考代码添加自定义功能

## 📚 更多资源

- [LangGraph官方文档](https://langchain-ai.github.io/langgraph/)
- [Qwen模型介绍](https://github.com/QwenLM/Qwen)
- [FAISS使用指南](https://github.com/facebookresearch/faiss)

祝使用愉快！🎉
