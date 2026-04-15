# 小说RAG知识问答系统

基于LangGraph和本地Qwen模型的小说智能问答系统，支持查找、分析、归纳、总结功能。
本系统实现了最小硬件需求，仅需8GB内存和4GB显存即可运行。也可以完全脱机运行，向量化20万字小说仅需10分钟，70万字小说仅需30分钟。
本系统提供给各位AI爱好者学习和使用，也可作为工具使用，也可再此基础上扩展开发，欢迎提交Pull Request或报告问题。

## 项目结构

```
novel-rag-system/
├── backend/
│   ├── app.py                 # Flask应用入口
│   ├── config.py              # 配置文件
│   ├── models/
│   │   ├── __init__.py
│   │   └── llm_model.py       # LLM模型封装
│   ├── services/
│   │   ├── __init__.py
│   │   ├── document_processor.py  # 文档处理服务
│   │   ├── vector_store.py    # 向量存储服务
│   │   └── rag_graph.py       # LangGraph RAG流程
│   ├── routes/
│   │   ├── __init__.py
│   │   └── api.py             # API路由
│   └── requirements.txt       # Python依赖
├── frontend/
│   └── index.html             # 前端页面
├── data/
│   └── novels/                # 存放小说文件
└── README.md                  # 项目说明
```

## 功能特性

1. **文档解析**: 支持TXT格式小说文件上传和解析
2. **向量化存储**: 使用FAISS进行高效向量检索
3. **智能问答**: 基于LangGraph的多步骤推理流程
4. **多种能力**:
   - 查找：精确定位小说中的相关内容
   - 分析：深入分析人物、情节关系
   - 归纳：总结章节要点
   - 总结：概括全书主题思想

## 技术栈

### 后端
- **LangGraph**: 工作流编排
- **LangChain**: RAG框架
- **Transformers**: 本地模型加载
- **FAISS**: 向量检索
- **Flask**: Web框架
- **Sentence-Transformers**: 文本嵌入

### 前端
- **HTML/CSS/JavaScript**: 原生前端
- **Fetch API**: 异步请求

## 安装步骤

### 1. 环境准备

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
cd backend
pip install -r requirements.txt
```

### 2. 模型配置

确保本地有以下模型：
- `Qwen/Qwen2.5-0.5B-Instruct`: (基础LLM模型)放在项目同级目录或指定路径
- `Qwen/Qwen3-Embedding-0.6B`: (嵌入模型)放在项目同级目录或指定路径

### 3. 准备小说文件

将小说文件（TXT格式，UTF-8编码）放入 `data/novels/` 目录

### 4. 启动服务

```bash
cd backend
python app.py
```

服务将在 `http://localhost:5000` 启动

### 5. 访问前端

在浏览器打开 `frontend/index.html` 或访问 `http://localhost:5000`

## 使用指南

### 1. 上传小说
- 点击"上传小说"按钮
- 选择TXT格式的小说文件
- 等待系统处理和向量化

### 2. 提问
在输入框中输入问题，系统支持以下类型的问题：

**查找类**：
- "主角叫什么名字？"
- "第三章讲了什么？"

**分析类**：
- "分析主角和配角的关系"
- "这个情节有什么深层含义？"

**归纳类**：
- "归纳前五章的主要内容"
- "总结主角的性格特点"

**总结类**：
- "这本小说的主题是什么？"
- "作者想表达什么思想？"

### 3. 查看回答
系统会：
1. 检索相关内容
2. 进行多步推理
3. 生成综合答案
4. 显示参考片段

## API接口

### 上传小说
```
POST /api/upload
Content-Type: multipart/form-data

Response:
{
  "status": "success",
  "message": "小说上传成功",
  "filename": "novel.txt",
  "chunks": 120
}
```

### 问答
```
POST /api/query
Content-Type: application/json

Request:
{
  "question": "主角是谁？"
}

Response:
{
  "answer": "根据小说内容...",
  "sources": ["相关片段1", "相关片段2"],
  "reasoning_steps": ["步骤1", "步骤2"]
}
```

## LangGraph工作流

系统使用LangGraph实现以下工作流：

```
开始
  ↓
问题分析（判断问题类型）
  ↓
向量检索（获取相关内容）
  ↓
内容过滤（筛选最相关片段）
  ↓
推理生成（根据问题类型生成答案）
  ↓
答案优化（改善表述）
  ↓
结束
```

## 配置说明

### config.py 配置项

```python
# 模型路径
MODEL_PATH = "Qwen/Qwen2.5-0.5B-Instruct"

# 文本分块参数
CHUNK_SIZE = 500          # 每块字符数
CHUNK_OVERLAP = 50        # 重叠字符数

# 检索参数
TOP_K = 5                 # 检索top-k个相关片段

# 生成参数
MAX_NEW_TOKENS = 512      # 最大生成token数
TEMPERATURE = 0.7         # 生成温度
```

## 性能优化建议

1. **GPU加速**: 如有GPU，模型会自动使用CUDA
2. **批量处理**: 大文件会自动分批处理
3. **缓存机制**: 向量存储支持持久化，避免重复计算
4. **模型量化**: 可使用4-bit量化减少显存占用

## 常见问题

### Q: 模型加载失败？
A: 确保模型路径正确，或在config.py中修改MODEL_PATH

### Q: 内存不足？
A: 减小CHUNK_SIZE或使用模型量化

### Q: 回答质量不佳？
A: 调整TOP_K增加检索片段数，或使用更大的Qwen模型

### Q: 中文乱码？
A: 确保小说文件为UTF-8编码

### Q: 千问模型断网本地运行失败
A: 千问模型在联网运行时会下载json配置文件，但是将模型手动下载至本地后并不会带有这个文件，导致本地运行失败。需要先联网下载配置文件，再手动将配置文件复制到本地模型目录。通常是这四个json配置文件：
- `config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `vocab.json`
将这四个文件复制到本地模型目录后，即可在本地运行。

## 扩展功能

### 添加新的问题类型
在 `services/rag_graph.py` 中的 `classify_question()` 函数添加新类型判断

### 使用其他模型
修改 `config.py` 中的 `MODEL_PATH` 和 `EMBEDDING_MODEL`

### 支持更多文件格式
在 `services/document_processor.py` 中添加新的解析器

### 许可证
MIT License
