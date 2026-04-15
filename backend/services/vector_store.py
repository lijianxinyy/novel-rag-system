"""
向量存储服务
使用FAISS进行向量存储和检索
支持Qwen3-Embedding模型
"""
import os
import pickle
from typing import List, Dict, Tuple
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
import faiss
import config
from functools import lru_cache


class VectorStore:
    """向量存储类"""
    
    def __init__(self, embedding_model: str = config.EMBEDDING_MODEL):
        """
        初始化向量存储
        
        Args:
            embedding_model: 嵌入模型名称或路径
        """
        print(f"正在加载嵌入模型: {embedding_model}")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {self.device}")
        
        # 检测是否支持BFloat16
        self.use_bf16 = False
        if self.device == "cuda":
            # 检查CUDA是否支持BFloat16
            try:
                if torch.cuda.is_bf16_supported():
                    self.use_bf16 = True
                    print("检测到BFloat16支持")
            except:
                pass
        
        torch_dtype = torch.float16
        # 确定使用的数据类型
        # if self.use_bf16:
        #     torch_dtype = torch.bfloat16
        #     print("使用数据类型: BFloat16")
        # elif self.device == "cuda":
        #     torch_dtype = torch.float16
        #     print("使用数据类型: Float16 (半精度)")
        # else:
        #     torch_dtype = torch.float32
        #     print("使用数据类型: Float32 (全精度)")
        
        # 加载Qwen3-Embedding模型
        cache_dir = config.EMBEDDING_CACHE_DIR if hasattr(config, 'EMBEDDING_CACHE_DIR') else None

        # 强制使用本地模式加载
        # import os
        # os.environ['TRANSFORMERS_OFFLINE'] = '1'
        # os.environ['HF_DATASETS_OFFLINE'] = '1'
        # os.environ['HF_HUB_OFFLINE'] = '1'  # 完全禁用Hugging Face Hub访问
        # os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'  # 禁用遥测

        # local_path = r"D:\code\myrag\version-3\novel-rag-system\models\embedding_cache\models--Qwen--Qwen3-Embedding-0.6B"

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                embedding_model,
                trust_remote_code=True,
                cache_dir=cache_dir
                # local_files_only=True,  # 只使用本地文件
            )
            
            try:
                self.model = AutoModel.from_pretrained(
                    embedding_model,
                    trust_remote_code=True,
                    cache_dir=cache_dir,
                    dtype=torch_dtype
                    # local_files_only=True  # 只使用本地文件
                ).to(self.device)
            except Exception as e:
                print(f"使用{torch_dtype}加载失败，尝试使用Float32...")
                # 如果加载失败，强制使用Float32
                self.model = AutoModel.from_pretrained(
                    embedding_model,
                    trust_remote_code=True,
                    cache_dir=cache_dir,
                    dtype=torch.float32
                    # local_files_only=True  # 只使用本地文件
                ).to(self.device)
                print("已使用Float32成功加载模型")
        except Exception as e:
            print(f"模型加载失败: {e}")
            print("请确保模型文件已正确下载到本地路径")
            raise
        
        self.model.eval()
        
        # 获取嵌入维度（Qwen3-Embedding-0.6B是896维）
        self.dimension = self.model.config.hidden_size
        
        # FAISS索引
        self.index = None
        self.chunks = []  # 存储原始文本块
        
        print(f"嵌入模型加载完成！维度: {self.dimension}")
    
    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        创建文本嵌入（使用Qwen3-Embedding）
        
        Args:
            texts: 文本列表
            
        Returns:
            嵌入向量数组
        """
        embeddings = []
        
        # 批处理以节省内存
        batch_size = 32
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                ).to(self.device)
                
                # 获取embeddings
                outputs = self.model(**inputs)
                
                # 使用CLS token的输出或者平均池化
                # Qwen3-Embedding使用最后一层的CLS token
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                
                embeddings.append(batch_embeddings)
                
                if i % 100 == 0 and i > 0:
                    print(f"已处理 {i}/{len(texts)} 个文本")
        
        embeddings = np.vstack(embeddings)
        
        # 归一化（用于余弦相似度）
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)
        
        return embeddings
    
    def build_index(self, chunks: List[Dict[str, any]]):
        """
        构建向量索引
        
        Args:
            chunks: 文本块列表
        """
        if not chunks:
            raise ValueError("文本块列表不能为空")
        
        print(f"正在为 {len(chunks)} 个文本块创建嵌入...")
        
        # 提取文本
        texts = [chunk["text"] for chunk in chunks]
        
        # 创建嵌入
        embeddings = self.create_embeddings(texts)
        
        # 创建FAISS索引（使用内积，因为向量已归一化）
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings.astype('float32'))
        
        # 存储原始文本块
        self.chunks = chunks
        
        print(f"索引构建完成！共 {self.index.ntotal} 个向量")
    
    def search(
        self,
        query: str,
        top_k: int = config.TOP_K
    ) -> List[Tuple[Dict[str, any], float]]:
        """
        搜索相关文本块
        
        Args:
            query: 查询文本
            top_k: 返回top-k个结果
            
        Returns:
            [(chunk, score), ...] 列表
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # 创建查询嵌入
        query_embedding = self.create_embeddings([query])
        
        # 搜索
        scores, indices = self.index.search(
            query_embedding.astype('float32'),
            min(top_k, self.index.ntotal)
        )
        
        # 组装结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def save(self, save_dir: str = config.VECTOR_STORE_DIR):
        """
        保存向量存储
        
        Args:
            save_dir: 保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存FAISS索引
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(save_dir, "faiss.index"))
        
        # 保存文本块
        with open(os.path.join(save_dir, "chunks.pkl"), 'wb') as f:
            pickle.dump(self.chunks, f)
        
        print(f"向量存储已保存到: {save_dir}")
    
    def load(self, save_dir: str = config.VECTOR_STORE_DIR) -> bool:
        """
        加载向量存储
        
        Args:
            save_dir: 保存目录
            
        Returns:
            是否加载成功
        """
        index_path = os.path.join(save_dir, "faiss.index")
        chunks_path = os.path.join(save_dir, "chunks.pkl")
        
        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            return False
        
        try:
            # 加载FAISS索引
            self.index = faiss.read_index(index_path)
            
            # 加载文本块
            with open(chunks_path, 'rb') as f:
                self.chunks = pickle.load(f)
            
            print(f"向量存储已从 {save_dir} 加载")
            return True
        except Exception as e:
            print(f"加载向量存储失败: {e}")
            return False
    
    def clear(self):
        """清空向量存储"""
        self.index = None
        self.chunks = []
        print("向量存储已清空")
    
    def get_statistics(self) -> Dict:
        """
        获取统计信息
        
        Returns:
            统计信息字典
        """
        return {
            "total_vectors": self.index.ntotal if self.index else 0,
            "dimension": self.dimension,
            "total_chunks": len(self.chunks)
        }


# 全局向量存储实例
_vector_store_instance = None


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """获取全局向量存储实例"""
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStore()
    return _vector_store_instance