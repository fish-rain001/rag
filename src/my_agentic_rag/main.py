r"""
============================================================
Agentic RAG 入口（支持直接运行和作为库调用）

直接运行:
  cd my_agentic_rag
  python src\my_agentic_rag\main.py

作为库调用:
  from my_agentic_rag.main import main
  main()
============================================================
"""
import sys
from pathlib import Path

# 确保项目根目录在 Python 路径中
_PROJECT_ROOT = str(Path(__file__).parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from .vectorstore import get_vectorstore, set_data_dir, reset_vectorstore
    from .rag_graph import run_rag
except ImportError:
    from my_agentic_rag.vectorstore import get_vectorstore, set_data_dir, reset_vectorstore
    from my_agentic_rag.rag_graph import run_rag


def initialize_vectorstore(data_dir: str = None, force: bool = False):
    """初始化向量数据库（首次运行或 force=True 时才真正入库）"""
    print("=" * 60)
    print("初始化向量数据库")
    print("=" * 60)

    if data_dir is None:
        data_dir = str(Path(_PROJECT_ROOT) / "data")

    print(f"数据目录: {data_dir}")
    set_data_dir(data_dir)

    # 检查 Milvus 中是否已有数据
    try:
        from .milvus_client import get_milvus_client
    except ImportError:
        from my_agentic_rag.milvus_client import get_milvus_client

    client = get_milvus_client()
    collection = client.get_collection()

    if collection.num_entities > 0 and not force:
        print(f"向量库已有 {collection.num_entities} 条数据，跳过入库")
        print("如需重新入库，输入 'reset' 命令")
        # 标记 vectorstore 已就绪（否则 retrieve() 会触发自动初始化）
        get_vectorstore()._initialized = True
        print("初始化完成！\n")
        return

    # 清空旧数据并重新入库
    if force:
        client.clear_collection()

    vectorstore = get_vectorstore()
    vectorstore.initialize(data_dir)

    print("初始化完成！\n")


def chat_loop():
    """交互式问答循环"""
    print("=" * 60)
    print("Agentic RAG 问答系统")
    print("=" * 60)
    print("输入问题进行咨询，或输入 'quit' 退出")
    print("输入 'reset' 重新初始化向量数据库")
    print("=" * 60)

    while True:
        try:
            question = input("\n你: ").strip()

            if not question:
                continue

            if question.lower() == "quit":
                print("再见！")
                break

            if question.lower() == "reset":
                reset_vectorstore()
                initialize_vectorstore(force=True)
                continue

            # 运行 RAG
            print("\n正在思考...")
            result = run_rag(question)

            print("\n" + "=" * 60)
            print("答案:")
            print("=" * 60)
            print(result["answer"])
            print("=" * 60)

            if result["relevant_docs"]:
                print(f"\n参考了 {len(result['relevant_docs'])} 个文档:")
                for i, doc in enumerate(result["relevant_docs"], 1):
                    source = doc["metadata"].get("source", "unknown")
                    print(f"  {i}. {source}")

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}")
            import traceback
            traceback.print_exc()


def main():
    """主函数"""
    initialize_vectorstore()
    chat_loop()


if __name__ == "__main__":
    main()
