import os
import re
import json
from datetime import datetime
from openai import AzureOpenAI

# --------------------------
# 配置（替换为你的实际信息）
# --------------------------
# Azure OpenAI 配置（必须正确填写）
AZURE_API_KEY = "8b435f0816e64bf19712209bb9d8fc16"
AZURE_ENDPOINT = "https://midas-openai2.openai.azure.com/"
AZURE_DEPLOYMENT = "gpt-4.1"  # 你的 Azure 部署名称
AZURE_API_VERSION = "2024-12-01-preview"

# 文件路径配置
MARKDOWN_DIR_PATH = "/data/home/rylanwang/ugc/test"  # 包含多个 Markdown 文件的目录
OUTPUT_DIR_PATH = "test_output_ugc/"  # 输出 JSON 文件的目录


# --------------------------
# 步骤1：读取本地 Markdown 文件
# --------------------------
def read_markdown_file(file_path):
    """读取本地 Markdown 文件内容，返回字符串"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Markdown 文件不存在：{file_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# --------------------------
# 步骤2：调用 Azure GPT-4.1 生成标签
# --------------------------
def call_azure_gpt(markdown_content):
    """调用 Azure GPT-4.1，生成带标签的结构化结果"""
    # 初始化 Azure OpenAI 客户端
    client = AzureOpenAI(
        api_key=AZURE_API_KEY,
        azure_endpoint=AZURE_ENDPOINT,
        api_version=AZURE_API_VERSION
    )
    
    # 构造 Prompt（严格要求保留所有内容）
    prompt = f"""
        你是一个内容主题提取专家，能够根据输入的内容提取出主题和高频词。

        ***能力要求***
        - 对输入进行深入语义理解。
        - 提取出用户讨论的话题，8～15个字，话题指的是用户评论中围绕同一核心内容展开的集中讨论主题，并统计每个话题的评论和回复数量；
        - 对于相似的话题可以合并为一个话题，确保每个话题都能准确反映用户讨论的核心内容；
        - 话题需要明确主体和内容，避免模糊或过于宽泛的表述，比如具体到角色名、剧情故事是什么等等；
        - 提取出评论和回复中的所有高频词和出现的次数；
        - 高频词不能出现代词、副词这两种词汇, 且必须和原文一致，不能翻译成其他语言

        输出格式为JSON，结构：
        {{
            "integrated_content": [
                {{
                    "topic": “#[]以字典的形式组合话题和评论数量，key为话题，value为评论数量表中的数量，然后填入列表中”,
                    "high_frequency_words": "[]#以字典的形式组合高频词和关键词，key为词，value为出现次数，然后填入列表中"
                }}
            ]
        }}

    """

    # 调用 GPT-4.1
    try:
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT,  # 使用 Azure 部署名称
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"你的输入内容为{markdown_content}，返回给我完整的输出"}
            ],
            temperature=0  # 确保结果稳定，不省略内容
        )
        return response.choices[0].message.content
    
    except Exception as e:
        raise ValueError(f"GPT-4.1 调用失败：{str(e)}")


# --------------------------
# 步骤3：解析模型输出并保存为 JSON
# --------------------------
def parse_and_save(gpt_response, output_file_path):
    """解析 GPT 输出并保存为 JSON 文件"""
    # 提取 JSON（去除可能的多余文本）
    json_start = gpt_response.find("{")
    json_end = gpt_response.rfind("}") + 1
    if json_start == -1 or json_end <= json_start:
        raise ValueError("GPT 输出中未找到有效的 JSON")
    
    try:
        result_json = json.loads(gpt_response[json_start:json_end])
        
        # 验证结果结构（确保包含所有必要字段）
        if "integrated_content" not in result_json:
            raise ValueError("结果缺少 integrated_content 字段")
        
        # 创建输出目录（如果不存在）
        os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
        
        # 保存到本地
        with open(output_file_path, "w", encoding="utf-8") as f:
            json.dump(result_json, f, ensure_ascii=False, indent=2)
        
        print(f"结果已保存至：{output_file_path}")
        return result_json
    
    except json.JSONDecodeError:
        raise ValueError("GPT 输出的 JSON 格式错误")


# --------------------------
# 主流程：批量处理所有 Markdown 文件
# --------------------------
if __name__ == "__main__":
    try:
        # 创建输出目录（如果不存在）
        os.makedirs(OUTPUT_DIR_PATH, exist_ok=True)
        
        # 获取目录下所有 Markdown 文件
        markdown_files = [
            f for f in os.listdir(MARKDOWN_DIR_PATH) 
            if f.endswith('.md') or f.endswith('.markdown')
        ]
        
        if not markdown_files:
            print(f"在 {MARKDOWN_DIR_PATH} 目录下未找到 Markdown 文件")
        else:
            print(f"找到 {len(markdown_files)} 个 Markdown 文件")
            
            # 处理每个 Markdown 文件
            for i, md_file in enumerate(markdown_files, 1):
                md_file_path = os.path.join(MARKDOWN_DIR_PATH, md_file)
                base_name = os.path.splitext(md_file)[0]
                output_json_path = os.path.join(OUTPUT_DIR_PATH, f"{base_name}_tags.json")
                
                try:
                    print(f"\n[{i}/{len(markdown_files)}] 处理文件：{md_file}")
                    
                    # 1. 读取 Markdown 文件
                    markdown_content = read_markdown_file(md_file_path)
                    #breakpoint()
                    # 2. 调用 GPT-4.1 生成标签
                    print("  调用 GPT-4.1 处理内容...")
                    gpt_result = call_azure_gpt(markdown_content)
                    
                    # 3. 解析并保存结果
                    print("  解析结果并保存...")
                    parse_and_save(gpt_result, output_json_path)
                    
                    print(f"  文件 {md_file} 处理完成")
                    break
                except Exception as e:
                    print(f"  处理文件 {md_file} 时出错：{str(e)}")
                    continue
            
            print("\n所有文件处理完成！")
    
    except Exception as e:
        print(f"整体处理失败：{str(e)}")