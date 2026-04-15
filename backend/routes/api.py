"""
API路由
"""
import os
from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
import config
from services import DocumentProcessor, VectorStore, RAGGraph
from services.vector_store import get_vector_store
from services.rag_graph import get_rag_graph

api_bp = Blueprint('api', __name__)

# 全局实例
document_processor = DocumentProcessor()


def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS


@api_bp.route('/upload', methods=['POST'])
def upload_novel():
    """
    上传小说文件
    """
    try:
        # 检查文件
        if 'file' not in request.files:
            return jsonify({
                'status': 'error',
                'message': '没有上传文件'
            }), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({
                'status': 'error',
                'message': '文件名为空'
            }), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                'status': 'error',
                'message': '只支持TXT格式文件'
            }), 400
        
        # 保存文件
        filename = secure_filename(file.filename)
        filepath = os.path.join(config.NOVELS_DIR, filename)
        file.save(filepath)
        
        # 处理文档
        print(f"正在处理文件: {filename}")
        chunks = document_processor.process_novel(filepath)
        
        # 获取统计信息
        stats = document_processor.get_statistics(chunks)
        
        # 构建向量索引
        vector_store = get_vector_store()
        vector_store.clear()  # 清空旧数据
        vector_store.build_index(chunks)
        
        # 保存向量存储
        vector_store.save()
        
        return jsonify({
            'status': 'success',
            'message': '小说上传并处理成功',
            'filename': filename,
            'statistics': stats
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'处理失败: {str(e)}'
        }), 500


@api_bp.route('/query', methods=['POST'])
def query():
    """
    查询接口
    """
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({
                'status': 'error',
                'message': '缺少question参数'
            }), 400
        
        question = data['question']
        session_id = data.get('session_id', 'default')
        
        # 检查向量存储是否已初始化
        vector_store = get_vector_store()
        # 新增：当向量存储未初始化时，尝试自动加载
        if vector_store.index is None or vector_store.index.ntotal == 0:
            print("向量存储未初始化，尝试自动加载...")
            load_success = vector_store.load()
            if not load_success:
                return jsonify({
                    'status': 'error',
                    'message': '请先上传小说文件'
                }), 400
            print("向量存储自动加载成功！")
        
        # 执行查询
        rag_graph = get_rag_graph()
        result = rag_graph.query(question, session_id=session_id)
        
        return jsonify({
            'status': 'success',
            'data': result,
            'session_id': session_id
        })

    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'查询失败: {str(e)}'
        }), 500


@api_bp.route('/status', methods=['GET'])
def status():
    """
    获取系统状态
    """
    try:
        vector_store = get_vector_store()
        stats = vector_store.get_statistics()
        
        return jsonify({
            'status': 'success',
            'data': {
                'ready': stats['total_vectors'] > 0,
                'statistics': stats
            }
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'获取状态失败: {str(e)}'
        }), 500


@api_bp.route('/clear', methods=['POST'])
def clear():
    """
    清空向量存储
    """
    try:
        vector_store = get_vector_store()
        vector_store.clear()
        
        return jsonify({
            'status': 'success',
            'message': '向量存储已清空'
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'清空失败: {str(e)}'
        }), 500


@api_bp.route('/load', methods=['POST'])
def load():
    """
    加载已保存的向量存储
    """
    try:
        vector_store = get_vector_store()
        success = vector_store.load()
        
        if success:
            stats = vector_store.get_statistics()
            return jsonify({
                'status': 'success',
                'message': '向量存储加载成功',
                'statistics': stats
            })
        else:
            return jsonify({
                'status': 'error',
                'message': '没有找到保存的向量存储，请先上传小说文件'
            }), 400
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'加载失败: {str(e)}'
        }), 500