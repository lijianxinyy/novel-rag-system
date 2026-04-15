"""
Flask应用入口
"""
from flask import Flask, send_from_directory
from flask_cors import CORS
import config
from routes import api_bp
import os


def create_app():
    """创建Flask应用"""
    app = Flask(__name__)
    
    # 配置
    app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH
    
    # 启用CORS
    CORS(app)
    
    # 注册蓝图
    app.register_blueprint(api_bp, url_prefix='/api')
    
    # 静态文件路由（前端）
    @app.route('/')
    def index():
        """返回前端页面"""
        frontend_dir = os.path.join(config.ROOT_DIR, 'frontend')
        return send_from_directory(frontend_dir, 'index.html')
    
    @app.route('/health')
    def health():
        """健康检查"""
        return {'status': 'ok', 'message': '服务运行正常'}
    
    return app


if __name__ == '__main__':
    app = create_app()
    print(f"\n{'='*60}")
    print(f"小说RAG系统启动中...")
    print(f"前端访问地址: http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    print(f"API文档: http://{config.FLASK_HOST}:{config.FLASK_PORT}/api/status")

    # 预加载向量库
    from services.vector_store import get_vector_store
    vector_store = get_vector_store()
    try:
        if vector_store.load():
            print("向量库预加载成功！")
        else:
            print("向量库预加载失败，请上传小说文件")
    except Exception as e:
        print(f"预加载出错: {e}")

    print(f"{'='*60}\n")
    
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.DEBUG
    )
