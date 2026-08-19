"""
============================================================
RAG 系统评估脚本（基于 RAGAS）

功能：
  1. 加载黄金测试集 (tests/golden_test_set.json)
  2. 对每个问题运行完整 RAG 流程
  3. 计算 RAGAS 三维度指标：
     - Faithfulness（忠实度）：答案有没有脱离检索到的文档乱编
     - Answer Relevancy（答案相关性）：答没答到点上
     - Context Relevancy（上下文相关性）：搜到的文档是否聚焦
     - Context Recall（上下文召回率）：标准答案里的信息有没有被搜到
  4. 输出诊断矩阵，定位问题是出在检索还是生成

使用方法：
  python tests/evaluate.py

前置条件：
  pip install ragas
  （已在项目根目录 pyproject.toml 的依赖中）
============================================================
"""

import json
import math
import sys
from pathlib import Path
from typing import List, Dict, Any

# 添加 src 到 Python 路径
_PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from my_agentic_rag.rag_graph import run_rag
from my_agentic_rag.vectorstore import get_vectorstore, set_data_dir, reset_vectorstore


def _ensure_vectorstore_ready():
    """确保向量库已初始化（跳过入库如果已有数据）"""
    data_dir = str(_PROJECT_ROOT / "data")
    set_data_dir(data_dir)

    from my_agentic_rag.milvus_client import get_milvus_client
    client = get_milvus_client()
    collection = client.get_collection()

    if collection.num_entities == 0:
        print("向量库为空，正在初始化...")
        reset_vectorstore()
        vs = get_vectorstore()
        vs.initialize(data_dir)
    else:
        print(f"向量库已有 {collection.num_entities} 条数据，跳过入库")
        get_vectorstore()._initialized = True


# ================================================================
# 1. 加载测试集
# ================================================================
def load_test_set(path: Path) -> List[Dict[str, Any]]:
    """加载黄金测试集，过滤掉示例数据"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = data.get("test_cases", [])
    # 过滤掉示例问题（以"（示例）"开头的）
    real_cases = [c for c in cases if not c["question"].startswith("（示例）")]
    return real_cases


# ================================================================
# 2. 运行 RAG 并收集结果
# ================================================================
def run_evaluation(test_cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    对每条测试用例运行 RAG 流程

    返回 Ragas 需要的格式：每条包含
      - user_input: 用户问题
      - response: RAG 生成的答案
      - retrieved_contexts: 检索到的文档内容列表
      - reference: 标准答案
    """
    results = []
    for i, case in enumerate(test_cases):
        question = case["question"]
        ground_truth = case["ground_truth"]
        print(f"\n[{i+1}/{len(test_cases)}] 评估: {question[:60]}...")

        rag_result = run_rag(question)

        # 提取检索到的文档文本
        contexts = [doc["content"] for doc in rag_result.get("relevant_docs", [])]

        results.append({
            "user_input": question,
            "response": rag_result["answer"],
            "retrieved_contexts": contexts,
            "reference": ground_truth,
        })

        print(f"  答案: {rag_result['answer'][:80]}...")
        print(f"  检索到 {len(contexts)} 个相关文档")

    return results


# ================================================================
# 3. 计算 RAGAS 指标
# ================================================================
def compute_ragas_metrics(eval_results: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    计算 RAGAS 四个核心指标

    Faithfulness（忠实度）：
      - 把答案拆成声明，逐条验证是否被检索文档支持
      - 高 → 没有幻觉；低 → 答案在编造
      - 局限：文档本身错误时，忠实复述错误信息也会得高分

    Answer Relevancy（答案相关性）：
      - 让 LLM 看着答案反向猜问题，比较反向问题与原问题的相似度
      - 高 → 答到点上了；低 → 答非所问

    Context Relevancy（上下文相关性）：
      - LLM 从检索文档中挑出有用的句子，计算有用句占比
      - 高 → 检索精准；低 → 检索拉了一堆无关内容

    Context Recall（上下文召回率）：
      - 标准答案里的每句话能否在检索文档中找到依据
      - 高 → 搜全了；低 → 漏了关键信息
      - 这个指标需要 reference（标准答案）
    """
    try:
        from ragas import evaluate, EvaluationDataset, SingleTurnSample
        from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall
        from ragas.llms import LangchainLLMWrapper
    except ImportError:
        print("\n❌ 请先安装 ragas: pip install ragas")
        sys.exit(1)

    # 用项目自己的 LLM 和 Embedding 做裁判
    from my_agentic_rag import config as rag_config
    from langchain_anthropic import ChatAnthropic
    from langchain_huggingface import HuggingFaceEmbeddings

    eval_llm = LangchainLLMWrapper(ChatAnthropic(
        model=rag_config.MODEL_ID,
        api_key=rag_config.ANTHROPIC_API_KEY,
        base_url=rag_config.ANTHROPIC_BASE_URL,
        temperature=0,
        max_tokens=4096,  # 增加 token 上限，防止长文档评估被截断
    ))
    eval_embeddings = HuggingFaceEmbeddings(
        model_name=rag_config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # 构建 Ragas 评估数据集
    samples = []
    for r in eval_results:
        sample = SingleTurnSample(
            user_input=r["user_input"],
            response=r["response"],
            retrieved_contexts=r["retrieved_contexts"] if r["retrieved_contexts"] else ["（无检索结果）"],
            reference=r["reference"],
        )
        samples.append(sample)

    dataset = EvaluationDataset(samples=samples)

    print("\n正在计算 RAGAS 指标（使用 DeepSeek 做裁判，请等待）...")
    result = evaluate(
        dataset=dataset,
        llm=eval_llm,
        embeddings=eval_embeddings,
        metrics=[
            AnswerRelevancy(),    # 不看上下文，只看答案是否切题
            ContextPrecision(),   # 只看检索是否精准
            ContextRecall(),      # 看标准答案信息是否被搜到
            # Faithfulness(),     # 太重，DeepSeek 频繁截断，换更强的模型再开
        ],
    )

    # RAGAS EvaluationResult 转 dict（scores 是 [{metric:val}, ...] 列表）
    try:
        scores = {}
        for item in result.scores if hasattr(result, 'scores') else []:
            scores.update({k: float(v) for k, v in item.items()})
        if not scores:
            scores = {k: float(v) for k, v in dict(result).items()}
    except Exception:
        scores = {}
    print(f"   原始分数: {scores}")
    return {
        "faithfulness": scores.get("faithfulness", 0),
        "answer_relevancy": scores.get("answer_relevancy", 0),
        "context_precision": scores.get("context_precision", 0),
        "context_recall": scores.get("context_recall", 0),
    }


# ================================================================
# 4. 诊断矩阵
# ================================================================
def print_diagnosis(metrics: Dict[str, float]) -> None:
    """
    根据 RAGAS 指标输出诊断建议

    诊断逻辑（来自视频 2 的分层诊断矩阵）：
      - Context Recall 低 + Faithfulness 正常 → 检索问题（没搜全）
      - Context Recall 正常 + Faithfulness 低 → 生成问题（幻觉）
      - Context Precision 低 → 检索精度差（杂音多）
      - Answer Relevancy 低 → 没答到点上（需要更好的 prompt 或 LLM）
    """
    import math
    print("\n" + "=" * 60)
    print("📊 RAGAS 评估报告")
    print("=" * 60)
    label_map = {
        "faithfulness": "忠实度 (Faithfulness)",
        "answer_relevancy": "答案相关性 (Answer Relevancy)",
        "context_precision": "检索精度 (Context Precision)",
        "context_recall": "检索召回 (Context Recall)",
    }
    for key, value in metrics.items():
        label = label_map.get(key, key)
        if math.isnan(value) or value is None:
            bar = "?" * 20
            print(f"  {label:<30s}: {bar} N/A（数据不足无法计算）")
        else:
            bar = "█" * int(value * 20) + "░" * (20 - int(value * 20))
            print(f"  {label:<30s}: {bar} {value:.3f}")

    import math
    print("\n🔍 诊断建议：")
    suggestions = []

    if not math.isnan(metrics.get("context_recall", 0)) and metrics["context_recall"] < 0.6:
        suggestions.append("⚠️  Context Recall 偏低 → 检索没搜全")
        suggestions.append("   → 检查：分块大小/重叠、embedding 模型、top_k 值")
        suggestions.append("   → 尝试：增加 HyDE/Step-back 权重、调大候选池")
    if not math.isnan(metrics.get("faithfulness", 0)) and metrics["faithfulness"] < 0.7:
        suggestions.append("⚠️  Faithfulness 偏低 → 答案有幻觉")
        suggestions.append("   → 检查：生成 prompt 是否强调'只根据上下文回答'")
        suggestions.append("   → 尝试：降低 LLM temperature、增加上下文过滤")
    if not math.isnan(metrics.get("context_precision", 0)) and metrics["context_precision"] < 0.6:
        suggestions.append("⚠️  Context Precision 偏低 → 检索杂音多")
        suggestions.append("   → 检查：Reranker 是否正常工作、语义校验阈值")
        suggestions.append("   → 尝试：提高 Rerank top_k、降低候选池大小")
    if not math.isnan(metrics.get("answer_relevancy", 0)) and metrics["answer_relevancy"] < 0.7:
        suggestions.append("⚠️  Answer Relevancy 偏低 → 答非所问")
        suggestions.append("   → 检查：生成 prompt 是否清晰、上下文是否有用")
        suggestions.append("   → 尝试：优化 GENERATE_PROMPT、切换更强的 LLM")

    if not suggestions:
        suggestions.append("✅ 所有指标正常，系统运行良好！")

    for s in suggestions:
        print(s)
    print("=" * 60)


# ================================================================
# 对比模式：传统 RAG vs Agentic RAG
# ================================================================
def _run_comparison(test_cases: list, categories: dict) -> None:
    """
    跑两轮：baseline（仅路径1）vs agentic（四路全开），输出对比报告
    """
    import json

    print(f"\n{'='*60}")
    print("🔬 传统 RAG vs Agentic RAG 对比评测")
    print(f"{'='*60}")

    # 第一轮：传统 RAG（baseline=True，仅原始查询）
    print("\n--- 传统 RAG（仅原始查询检索）---")
    baseline_results = []
    for i, case in enumerate(test_cases):
        q = case["question"]
        rag_result = run_rag(q, baseline=True)
        baseline_results.append({
            "user_input": q,
            "response": rag_result["answer"],
            "retrieved_contexts": [d["content"] for d in rag_result.get("relevant_docs", [])],
            "reference": case["ground_truth"],
            "category": case.get("category", ""),
            "n_docs": len(rag_result.get("relevant_docs", [])),
        })

    print(f"\n--- Agentic RAG（四路检索全开）---")
    agentic_results = []
    for i, case in enumerate(test_cases):
        q = case["question"]
        rag_result = run_rag(q, baseline=False)
        agentic_results.append({
            "user_input": q,
            "response": rag_result["answer"],
            "retrieved_contexts": [d["content"] for d in rag_result.get("relevant_docs", [])],
            "reference": case["ground_truth"],
            "category": case.get("category", ""),
            "n_docs": len(rag_result.get("relevant_docs", [])),
        })

    # ── 逐题对比 ──
    print(f"\n{'='*60}")
    print("📊 逐题对比（命中文档数 + 是否诚实拒答）")
    print(f"{'='*60}")
    print(f"{'问题':<35s} {'传统RAG':>8s} {'Agentic':>8s} {'提升':>6s}")
    print("-" * 60)

    total_baseline_docs = 0
    total_agentic_docs = 0
    for i, (b, a) in enumerate(zip(baseline_results, agentic_results)):
        q_short = b["user_input"][:32]
        nb = b["n_docs"]
        na = a["n_docs"]
        total_baseline_docs += nb
        total_agentic_docs += na
        delta = na - nb
        sign = "+" if delta > 0 else ""
        print(f"{q_short:<35s} {nb:>8d} {na:>8d} {sign}{delta:>5d}")

    print("-" * 60)
    print(f"{'合计':<35s} {total_baseline_docs:>8d} {total_agentic_docs:>8d} {'+' if total_agentic_docs > total_baseline_docs else ''}{total_agentic_docs - total_baseline_docs:>5d}")

    # ── 分类统计 ──
    print(f"\n{'='*60}")
    print("📁 按问题类型对比（平均命中文档数）")
    print(f"{'='*60}")
    print(f"{'类型':<20s} {'传统RAG':>8s} {'Agentic':>8s} {'提升幅度':>10s}")
    print("-" * 50)
    for cat in categories:
        b_docs = [r["n_docs"] for r in baseline_results if r["category"] == cat]
        a_docs = [r["n_docs"] for r in agentic_results if r["category"] == cat]
        b_avg = sum(b_docs) / len(b_docs) if b_docs else 0
        a_avg = sum(a_docs) / len(a_docs) if a_docs else 0
        pct = f"+{(a_avg-b_avg)/max(b_avg,1)*100:.0f}%" if b_avg > 0 else "N/A"
        print(f"{cat:<20s} {b_avg:>8.1f} {a_avg:>8.1f} {pct:>10s}")

    # ── 诚实拒答对比 ──
    honest_keywords = ["没有找到", "未找到", "无相关信息", "无法找到", "无法回答"]
    b_honest = sum(1 for r in baseline_results
                   if r["category"] == "知识库无答案"
                   and any(kw in r["response"].lower() for kw in honest_keywords))
    a_honest = sum(1 for r in agentic_results
                   if r["category"] == "知识库无答案"
                   and any(kw in r["response"].lower() for kw in honest_keywords))
    total_ood = sum(1 for r in baseline_results if r["category"] == "知识库无答案")
    print(f"\n{'='*60}")
    print(f"🛡️ 知识库外问题诚实拒答率: 传统 {b_honest}/{total_ood} vs Agentic {a_honest}/{total_ood}")
    print(f"{'='*60}")

    # 保存对比结果
    comparison = {
        "baseline": baseline_results,
        "agentic": agentic_results,
        "summary": {
            "baseline_total_docs": total_baseline_docs,
            "agentic_total_docs": total_agentic_docs,
            "improvement": total_agentic_docs - total_baseline_docs,
        }
    }
    cmp_path = Path(__file__).parent / ".comparison_cache.json"
    with open(cmp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    print(f"\n💾 对比结果已保存到 {cmp_path}")

    # ── RAGAS 质量评分（检索质量对比）──
    print(f"\n{'='*60}")
    print("🎯 检索质量对比（RAGAS，仅计算可运行的指标）")
    print(f"{'='*60}")
    print("正在计算传统 RAG 的质量评分...")
    b_metrics = compute_ragas_metrics(baseline_results)
    print("正在计算 Agentic RAG 的质量评分...")
    a_metrics = compute_ragas_metrics(agentic_results)

    quality_metrics = ["answer_relevancy", "context_precision"]
    quality_labels = {
        "answer_relevancy": "答案相关性",
        "context_precision": "检索精度",
    }
    print(f"\n{'指标':<20s} {'传统RAG':>8s} {'Agentic':>8s} {'变化':>8s}")
    print("-" * 48)
    for key in quality_metrics:
        b_val = b_metrics.get(key, 0)
        a_val = a_metrics.get(key, 0)
        label = quality_labels.get(key, key)
        delta = a_val - b_val
        sign = "+" if delta > 0 else ""
        b_str = f"{b_val:.3f}" if not math.isnan(b_val) else "N/A"
        a_str = f"{a_val:.3f}" if not math.isnan(a_val) else "N/A"
        print(f"{label:<20s} {b_str:>8s} {a_str:>8s} {sign}{delta:>7.3f}")
    print(f"{'='*60}")

    # 保存到对比缓存
    comparison["quality"] = {"baseline": b_metrics, "agentic": a_metrics}
    with open(cmp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2, default=str)


# ================================================================
# 主入口
# ================================================================
def main():
    cache_path = Path(__file__).parent / ".eval_cache.json"
    test_set_path = Path(__file__).parent / "golden_test_set.json"

    if not test_set_path.exists():
        print(f"❌ 测试集文件不存在: {test_set_path}")
        sys.exit(1)

    test_cases = load_test_set(test_set_path)

    if not test_cases:
        print("⚠️  测试集中没有有效的测试用例")
        return

    from collections import Counter
    categories = Counter(c.get("category", "未分类") for c in test_cases)

    # ── 缓存机制：跑过 RAG 后结果存到 .eval_cache.json ──
    if cache_path.exists():
        print(f"📦 发现缓存 {cache_path}")
        print("   输入 'load' 直接算 RAGAS（跳过 RAG 流程）")
        print("   输入 'rerun' 重新跑全部 20 题")
        print("   输入 'compare' 对比传统 RAG vs Agentic RAG")
        choice = input("   → ").strip().lower()
        if choice == "compare":
            _ensure_vectorstore_ready()
            _run_comparison(test_cases, categories)
            return
        elif choice == "load":
            import json
            with open(cache_path, "r", encoding="utf-8") as f:
                eval_results = json.load(f)
            print(f"   从缓存加载了 {len(eval_results)} 条结果\n")
        else:
            cache_path.unlink()
            eval_results = None
    else:
        eval_results = None

    if eval_results is None:
        # 确保向量库已就绪
        _ensure_vectorstore_ready()

        print(f"加载了 {len(test_cases)} 条测试用例")
        for cat, count in categories.items():
            print(f"  {cat}: {count} 条")

        # 运行评估
        eval_results = run_evaluation(test_cases)

        # 传递分类信息
        for i, r in enumerate(eval_results):
            r["category"] = test_cases[i].get("category", "未分类")

        # 保存缓存
        import json
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(eval_results, f, ensure_ascii=False, indent=2)
        print(f"\n💾 结果已缓存到 {cache_path}")

    # 按分类统计手动评估（RAGAS 之外的快速判断）
    print("\n📋 各类问题表现概览：")
    for cat in categories:
        cat_results = [r for r in eval_results if r.get("category") == cat]
        if cat == "知识库无答案":
            # 对于"应拒答"类问题，检查答案是否诚实
            honest = sum(1 for r in cat_results
                        if any(kw in r["response"].lower()
                              for kw in ["没有找到", "未找到", "无相关信息", "无法找到", "无法回答"]))
            print(f"  {cat}: {honest}/{len(cat_results)} 诚实拒答")
        else:
            avg_contexts = sum(len(r["retrieved_contexts"]) for r in cat_results) / max(len(cat_results), 1)
            print(f"  {cat}: 平均检索到 {avg_contexts:.1f} 个文档")

    # 计算 RAGAS 指标
    try:
        metrics = compute_ragas_metrics(eval_results)
        print_diagnosis(metrics)
    except Exception as e:
        print(f"\n⚠️  RAGAS 计算跳过: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
