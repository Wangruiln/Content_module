import json
import time
import requests
from datetime import datetime
from typing import List, Dict, Optional, Any
import json
import os
from openai import AzureOpenAI
import re
from .prompt import (
    content_classification_prompt,
    content_summarization_prompt,
    content_topics_prompt,
    content_producetime_prompt,
    content_timeliness_prompt,

)
from collections import defaultdict
AZURE_API_KEY = "8b435f0816e64bf19712209bb9d8fc16"
AZURE_ENDPOINT = "https://midas-openai2.openai.azure.com/"
AZURE_DEPLOYMENT = "gpt-4.1"  # 你的 Azure 部署名称
AZURE_API_VERSION = "2024-12-01-preview"

def azure_openai_client() -> AzureOpenAI:
    client = AzureOpenAI(
        api_key=AZURE_API_KEY,
        azure_endpoint=AZURE_ENDPOINT,
        api_version=AZURE_API_VERSION
    )
    return client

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
# 自由生成初步标签
# --------------------------
def first_label_classification(
    client: AzureOpenAI,
    content: str,
):
    """调用 Azure GPT-4.1 进行内容初步分类"""
    prompt = f"""
        你是一个内容分析专家，负责对游戏内容进行语义分析和多级分类。你需要对内容进行分析，将内容中的语句或者段落进行分类，同时对内容的生产时间进行判断。
        切记，一定要包含所有输入内容，不允许省略或总结。

        步骤一：思维链推理（Chain-of-Thought, CoT）
        - 首先，逐步分析输入内容的主题、关键词、主要信息，思考内容的核心是什么。
        - 根据分析结果，推理出内容最可能属于哪个一级分类。
        - 在没有明确分类标准或内容较为模糊时，结合上下文和常识，选择最合适的一级分类。

        步骤二：一级分类选择
        - 根据上一步的推理，选择一个最合适的一级分类。

        步骤三：二级分类生成
        - 在完成了所有内容的一级分类后，为每一级下的内容生成二级分类。
        - 如果不确定具体二级分类，也要通过分析内容细节，推理出最贴切的二级分类，并说明理由。

        步骤四：填入内容
        - 理解输入的文本信息，提取出关键信息和主题，如果涉及到url链接，需要将其作为内容的一部分，包含在前面段落中一起填入'content'。
        - 在每个标签下，填入对应的内容。
        - 如果一个标签下的内容过于简单，无法满足丰富度要求，请将其合并到其他标签下。
        - 确保每个'content'只能包含一个标签。
        - 二级标签下的内容也会有区别，你需要将不同的信息分开处理，分别放入'content'中。
        - 比如，同样是"版本更新_内容说明"，但版本可能不同，你需要将不同版本的内容分开填入content。

        步骤五：检查内容是否有遗漏

        输出要求：
        1、确保每个分类下的content的内容完整，且内容保持丰富，不允许只有一句话。
        2、如果一个分类下的内容过于简单，无法满足丰富度要求，请将其合并到其他分类下。
        3、不允许分出太细的二级分类
        4、为每个url,比如'https','jpg'等寻找到最合适的前文合并，并按照原文顺序填入，不允许content中只包含url，比如：原文是'文本-url-文本',不能出现'文本-文本-url'。
        5、不允许遗漏任何文本内容
        6、一级、二级分类只能用简体中文，不允许出现繁体中文。
        7、确保一个内容块只能有一个一级分类和一个二级分类，且一级分类和二级分类必须匹配。

        必须输出json格式，格式如下：
        {{
            "integrated_content": [
                {{
                    "label": ["一级分类"，"一级_二级的复合形式的二级分类"],
                    "content": "所有的内容文本和相关的url", #注意不要出现省略的情况，必须包含输入的所有内容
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
                {"role": "user", "content": f"你的输入内容为{content}，返回给我完整的输出"}
            ],
            temperature=0  # 确保结果稳定，不省略内容
        )
        return response.choices[0].message.content
    except Exception as e:
        raise ValueError(f"GPT-4.1 调用失败：{str(e)}")

# --------------------------
# 读取所有JSON文件并提取标签
# --------------------------
def extract_labels_from_json(json_dir):
    """从所有JSON文件中提取一级标签和二级标签"""
    # 存储标签：key=标签，value=出现次数
    first_level_labels = defaultdict(int)  # 一级标签
    second_level_labels = defaultdict(int)  # 二级标签

    # 遍历目录下所有JSON文件
    for filename in os.listdir(json_dir):
        if not filename.endswith(".json"):
            continue  # 只处理JSON文件
        
        file_path = os.path.join(json_dir, filename)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # 提取integrated_content中的标签
            if "integrated_content" in data:
                for item in data["integrated_content"]:
                    label_str = item.get("label", "")
                    if not label_str:
                        continue  # 跳过无标签的条目
                    
                    
                    first_label = label_str[0]
                    second_label = label_str[1]

                    # 统计标签出现次数
                    first_level_labels[first_label] += 1
                    second_level_labels[second_label] += 1

        except Exception as e:
            print(f"读取文件 {filename} 失败：{str(e)}")
            continue

    return first_level_labels, second_level_labels

# --------------------------
# 保存提取的一级/二级标签
# --------------------------
def save_extracted_labels(first_labels, second_labels, save_dir):
    """保存提取的一级标签和二级标签（含出现次数）"""
    # 自动创建保存目录
    os.makedirs(save_dir, exist_ok=True)

    # 保存一级标签（按出现次数排序）
    first_save_path = os.path.join(save_dir, "first_level_labels.json")
    sorted_first = sorted(first_labels.items(), key=lambda x: x[1], reverse=True)
    with open(first_save_path, "w", encoding="utf-8") as f:
        json.dump({"labels": sorted_first}, f, ensure_ascii=False, indent=2)

    # 保存二级标签（按出现次数排序）
    second_save_path = os.path.join(save_dir, "second_level_labels.json")
    sorted_second = sorted(second_labels.items(), key=lambda x: x[1], reverse=True)
    with open(second_save_path, "w", encoding="utf-8") as f:
        json.dump({"labels": sorted_second}, f, ensure_ascii=False, indent=2)

    print(f"已保存一级标签至：{first_save_path}")
    print(f"已保存二级标签至：{second_save_path}")
    return first_save_path, second_save_path

def generate_label_system(client, first_labels, second_labels):
    """调用大模型对高频标签去重、合并，生成固定标签体系"""

    
    top_first = [f"{label}（出现{count}次）" for label, count in first_labels.items()]
    top_second = [f"{label}（出现{count}次）" for label, count in second_labels.items()]
    prompt = f"""
    你需要基于以下提取的一级和二级分类，生成一个固定的标签体系，规则：
    1. 合并：语义相近的标签合并为一个（如“角色攻略”和“角色玩法”合并为“角色攻略”）。
    2. 归纳：把出现次数较少的标签归纳到出现次数较多的标签下或者单独合并成一个分类。
    3. 层级对应：确保二级标签属于对应的一级标签（如“角色介绍_5星角色”属于“角色介绍”）。
    4. 保留高频：优先保留出现次数多的标签，删除、合并低频且语义重复的。
    5. 结构清晰：最终返回一级标签列表和对应的二级标签列表，不遗漏核心标签。
    6. 最终保留10个一级标签

    一级标签：
    {', '.join(top_first)}

    二级标签：
    {', '.join(top_second)}

    输出格式（仅JSON）：
    {{
      "first_level_labels": ["一级标签1", "一级标签2", ...],
      "second_level_labels": {{
        "一级标签1": ["一级标签1_二级标签1", "一级标签1_二级标签2", ...],
        "一级标签2": ["一级标签2_二级标签1", ...],
        ...
      }}
    }}
    """

    try:
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT,
            messages=[
                {"role": "system", "content": "你是标签体系设计专家，擅长整理合并标签"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1  # 低温度确保结果稳定
        )
        return response.choices[0].message.content

    except Exception as e:
        raise ValueError(f"大模型调用失败：{str(e)}")

# --------------------------
# 解析并保存最终标签体系
# --------------------------
def save_final_label_system(gpt_response, save_path):
    """解析大模型返回的标签体系并保存"""
    # 提取JSON内容
    json_start = gpt_response.find("{")
    json_end = gpt_response.rfind("}") + 1
    if json_start == -1 or json_end <= json_start:
        raise ValueError("大模型返回结果中未找到有效的JSON")

    # 解析并保存
    try:
        #breakpoint()
        label_system = json.loads(gpt_response[json_start:json_end])
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(label_system, f, ensure_ascii=False, indent=2)
        print(f"最终标签体系已保存至：{save_path}")
        return label_system
    except json.JSONDecodeError:
        raise ValueError("大模型返回的JSON格式错误")