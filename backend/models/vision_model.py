"""
用于中医中的望诊，分析用户上传的舌头照片, 提取舌头特征，通过望诊模型进行分析，并输出格式化结果。

few-shot图片及知识来源:《中医诊法图谱》，作者是顾亦楷先生和费兆馥先生，上海中医学院出版社出版。
- 来源链接:http://www.zhongyijinnang.com/?p=17037
"""


from backend.models.local_model_client import generate_local

#望诊模型调用
async def analyze_tongue_image(image_path:str) -> str:
    prompt = """
你是中医舌象特征提取助手。请仅根据图片中可见内容，客观描述：
1. 舌质颜色；
2. 舌体形态（胖瘦、齿痕、裂纹等）；
3. 舌苔颜色、厚薄、润燥与腻腐程度；
4. 图片质量或光线是否影响判断。
不要仅根据舌象下疾病诊断，不要开处方。如图片不是清晰的舌头照片，请明确说明无法分析。
""".strip()

    try:
        return await generate_local(
            prompt=prompt,
            image_path=image_path,
            max_new_tokens=512,
            temperature=0.1,
        )
    except Exception as e:
        raise RuntimeError(f"本地望诊模型调用失败: {str(e)}") from e
