"""
文档处理服务
负责小说文本的加载、分块等预处理
"""
import re
from typing import List, Dict
import config


class DocumentProcessor:
    """文档处理器"""
    
    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP
    ):
        """
        初始化文档处理器
        
        Args:
            chunk_size: 每块字符数
            chunk_overlap: 重叠字符数
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_novel(self, file_path: str) -> str:
        """
        加载小说文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            小说文本内容
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return content
        except UnicodeDecodeError:
            # 尝试其他编码
            try:
                with open(file_path, 'r', encoding='gbk') as f:
                    content = f.read()
                return content
            except:
                raise ValueError("无法读取文件，请确保文件编码为UTF-8或GBK")
    
    def clean_text(self, text: str) -> str:
        """
        清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # # 移除多余空白
        # text = re.sub(r'\s+', ' ', text)
        # # 移除特殊字符但保留中文标点
        # text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？；：""''（）、]', '', text)
        
        # 统一换行
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # 保留换行，只压缩行内空白
        text = re.sub(r'[ \t]+', ' ', text)

        # 去掉每行首尾空白，但保留空行结构
        text = '\n'.join(line.strip() for line in text.split('\n'))

        # 移除特殊字符，但保留换行和常见中文标点
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？；：""''（）、\n]', '', text)

        # 压缩连续空行
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def split_by_chapter(self, text: str) -> List[Dict[str, str]]:
        """
        按章节分割文本
        
        Args:
            text: 小说文本
            
        Returns:
            章节列表，每个元素为 {"chapter": "章节名", "content": "内容"}
        """
        # 常见章节标题模式
        # chapter_patterns = [
        #     r'第[一二三四五六七八九十百千\d]+章[^\n]*',
        #     r'第[一二三四五六七八九十百千\d]+回[^\n]*',
        #     r'Chapter\s+\d+[^\n]*',
        #     r'[一二三四五六七八九十百千\d]+\.[^\n]{0,30}\n'
        # ]
        chapter_patterns = [
            r'(?m)^第[一二三四五六七八九十百千万零两\d]+章[^\n]*$',
            r'(?m)^第[一二三四五六七八九十百千万零两\d]+回[^\n]*$',
            r'(?mi)^chapter\s+\d+[^\n]*$',
            r'(?m)^[一二三四五六七八九十百千万零两\d]+\.[^\n]{0,30}$'
        ]

        
        # 尝试匹配章节
        chapters = []
        for pattern in chapter_patterns:
            matches = list(re.finditer(pattern, text, re.IGNORECASE))
            if len(matches) > 3:  # 至少有3个章节才认为是有效的
                for i, match in enumerate(matches):
                    chapter_title = match.group(0).strip()
                    start = match.end()
                    end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                    chapter_content = text[start:end].strip()
                    
                    if chapter_content:
                        chapters.append({
                            "chapter": chapter_title,
                            "content": chapter_content
                        })
                break
        
        # 如果没有找到章节，将整个文本作为一章
        if not chapters:
            chapters = [{"chapter": "全文", "content": text}]
        
        return chapters
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict[str, any]]:
        """
        将文本分块
        
        Args:
            text: 文本内容
            metadata: 元数据（如章节信息）
            
        Returns:
            文本块列表，每个元素为 {"text": "内容", "metadata": {...}}
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # 尝试在句子边界处分割
            if end < len(text):
                # 查找最近的句号、问号、感叹号
                for i in range(end, max(start, end - 100), -1):
                    if text[i] in '。！？.!?\n':
                        end = i + 1
                        break
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk_metadata = metadata.copy() if metadata else {}
                chunk_metadata['start_index'] = start
                chunk_metadata['end_index'] = end
                
                chunks.append({
                    "text": chunk_text,
                    "metadata": chunk_metadata
                })
            
            # start = end - self.chunk_overlap if end < len(text) else end
            if end < len(text):
                min_next_start = max(0, end - self.chunk_overlap)
                next_start = min_next_start
                for i in range(min_next_start, min(end, min_next_start + 50)):
                    if text[i] in '。！？.!?\n':
                        next_start = i + 1
                        break
                start = min(next_start, end)
            else:
                start = end

        
        return chunks
    
    def process_novel(self, file_path: str) -> List[Dict[str, any]]:
        """
        处理整个小说文件
        
        Args:
            file_path: 小说文件路径
            
        Returns:
            处理后的文本块列表
        """
        # 加载文本
        text = self.load_novel(file_path)
        
        # 清理文本
        text = self.clean_text(text)
        
        # 按章节分割
        chapters = self.split_by_chapter(text)
        
        # 对每个章节进行分块
        all_chunks = []
        for chapter_info in chapters:
            chapter_chunks = self.chunk_text(
                chapter_info["content"],
                metadata={"chapter": chapter_info["chapter"]}
            )
            all_chunks.extend(chapter_chunks)
        
        return all_chunks
    
    def get_statistics(self, chunks: List[Dict[str, any]]) -> Dict:
        """
        获取文档统计信息
        
        Args:
            chunks: 文本块列表
            
        Returns:
            统计信息字典
        """
        total_chars = sum(len(chunk["text"]) for chunk in chunks)
        chapters = set(chunk["metadata"].get("chapter", "未知") for chunk in chunks)
        
        return {
            "total_chunks": len(chunks),
            "total_characters": total_chars,
            "chapters": len(chapters),
            "avg_chunk_size": total_chars // len(chunks) if chunks else 0
        }
