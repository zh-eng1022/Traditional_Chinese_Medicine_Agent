"""Compose grounded TCM health-consultation prompts for the local model."""

from typing import Any, Optional

from backend.RAG.retriever import retrieve
from backend.config import settings
from backend.models.local_model_client import generate_local


def _build_references(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "citation_number": number,
            "id": document.get("chunk_id"),
            "document_id": document.get("document_id"),
            "title": document.get("title"),
            "chapter": document.get("chapter"),
            "source": document.get("source"),
            "source_url": document.get("source_url"),
        }
        for number, document in enumerate(documents, start=1)
    ]


async def consult_llm(
    question: str,
    tongue_feature: Optional[str],
    chat_history: Optional[list[dict[str, str]]],
) -> dict[str, Any]:
    retrieved_documents = retrieve(question)
    references = _build_references(retrieved_documents)

    knowledge_parts: list[str] = []
    for number, document in enumerate(retrieved_documents, start=1):
        knowledge_parts.append(
            "\n".join(
                [
                    f"[资料{number}]",
                    f"标题：{document.get('title', '未命名资料')}",
                    f"章节：{document.get('chapter', '')}",
                    f"来源：{document.get('source', '本地知识库')}",
                    f"适用范围：{document.get('scope', '健康教育')}",
                    f"正文：{document['content']}",
                ]
            )
        )

    system_instruction = f"""
你是一个中医健康信息咨询助手，不是执业医师，也不能替代线下诊疗。
你可以从中医视角解释一般健康信息，并根据现有资料给出低风险的生活方式建议。

必须遵守以下要求：
1. 不作确定性疾病诊断，不开具中药处方或药物剂量，不保证治疗效果；
2. 舌象只作为有限的可见特征，不能单独用于确诊；
3. 信息不足时先提出需要补充的问题；
4. 仅在确实使用检索资料时用[资料1]这样的编号引用，禁止虚构资料；
5. 检索资料与用户情况不匹配时，应说明不适用，不能生硬照搬；
6. 出现急症信号、症状持续或加重时，明确建议及时线下就医；
7. 回答包含：信息判断、需要补充的问题、一般性调养建议、就医提示。

安全提示：{settings.RISK_NOTICE}
""".strip()

    prompt_parts = [f"系统要求：\n{system_instruction}"]
    if chat_history:
        prompt_parts.append("当前会话历史：")
        for message in chat_history:
            role = "用户" if message["role"] == "user" else "助手"
            prompt_parts.append(f"{role}：{message['content']}")

    if knowledge_parts:
        prompt_parts.append("本轮检索资料：\n" + "\n\n".join(knowledge_parts))
    else:
        prompt_parts.append("本轮没有检索到足够相关的知识资料，不要伪造引用。")

    current_input = f"用户症状或问题：{question}"
    if tongue_feature:
        current_input += f"\n舌象模型提取的可见特征：{tongue_feature}"
    prompt_parts.append(current_input)
    prompt_parts.append("请直接生成本轮回答。")

    answer = await generate_local(
        prompt="\n\n".join(prompt_parts),
        max_new_tokens=1024,
        temperature=0.2,
    )
    used_references = [
        reference
        for reference in references
        if f"[资料{reference['citation_number']}]" in answer
    ]
    return {"answer": answer, "references": used_references}
