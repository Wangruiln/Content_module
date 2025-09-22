import os
import re
import json
import random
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
INPUT_TXT_PATH = "/data/home/rylanwang/content_module/test_output_ugc/comment2.txt"  # 输入的TXT文件路径
OUTPUT_DIR_PATH = "test_output_ugc/"  # 输出 JSON 文件的目录
SELECTED_LINES_COUNT = 2000  # 随机选取的行数


# --------------------------
# 步骤1：读取本地TXT文件并随机选取行
# --------------------------
def read_and_select_lines(txt_path, num_lines):
    """读取本地TXT文件内容，随机选取指定数量的行，返回列表"""
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"TXT文件不存在：{txt_path}")
    
    with open(txt_path, "r", encoding="utf-8") as f:
        # 读取所有非空行
        all_lines = [line.strip() for line in f if line.strip()]
    
    # 如果总行数少于需要选取的数量，返回所有行
    if len(all_lines) <= num_lines:
        print(f"警告：文件仅包含{len(all_lines)}行，少于指定的{num_lines}行，将使用所有行")
        return all_lines

    # 随机选取指定数量的行
    #return random.sample(all_lines, num_lines)
    return all_lines[:num_lines]  # 如果不需要随机，可以使用前N行


# --------------------------
# 步骤2：调用 Azure GPT-4.1 生成标签
# --------------------------
def call_azure_gpt(selected_lines):
    """调用 Azure GPT-4.1，生成带标签的结构化结果"""
    # 初始化 Azure OpenAI 客户端
    client = AzureOpenAI(
        api_key=AZURE_API_KEY,
        azure_endpoint=AZURE_ENDPOINT,
        api_version=AZURE_API_VERSION
    )
    
    # 将选中的行转换为字符串，作为输入
    lines_content = "\n".join([f"- {line}" for line in selected_lines])
    
    # 构造 Prompt（严格要求保留所有内容）
    prompt = """

        # 你是一个评论主题分类和高频词提取专家
        - 你的任务是，能够根据输入的评论判断属于哪个主题、提取高频词并翻译成英文。
        - 输入的评论包含多种语言，包括中文、英文、阿拉伯语等，请你都能理解。

        # 任务核心要求
        任务一：
        - 对输入的评论进行深入语义理解。
        - 判断输入的评论包含哪些主题，主题包括：直播间；商品/折扣/福利；福袋/中奖/奖品; Midasbuy/Midas;主播/数字人;游戏。只能选择这些主题，不能添加其他主题。
        - 统计每个主题下的评论数量，并一句话总结每个主题的所有评论的核心内容，并选出每个主题下最核心的一条评论作为代表。

        任务二：
        - Translate all comments into English
        - Accurately extract all high-frequency words and their occurrence counts in comments and replies;
        - High-frequency words cannot be pronouns or adverbs and must be consistent with the original text; they cannot be translated into other languages.

        # 注意事项
        - 对于纯数字评论，是用户的游戏账号，请你划分到正确的主题中
        - 不允许省略任何一条评论
        - 高频词次数少于5的禁止输出
        - 数字禁止作为高频词出现

        # Output Requirements
        - Topic names must be in Chinese, topic comment summaries must be in Chinese, and selected core comments must be in the original language.
        - High-frequency words must be translated into English before output.
        - All topics must be output, even if they have no comments. The number of comments should be 0. Comment summaries and representative comments can be "none."
        - Only results are allowed; any thought process is prohibited.

        # 检查步骤
        - Check if high_frequency_words outputs Arabic. If so, translate it into English.
        - Check if high_frequency_words outputs numerical high-frequency words. If so, delete them.
        
        输出格式为JSON，结构：
        '''json
        {
            "topics": {
                "直播间": {
                    "total": "该主题下的评论数量",
                    "core_content": "该主题下总结的核心内容",
                    "representative": "该主题下最核心的一条代表评论"
                },
                "商品/折扣/福利": { ... },
                "福袋/中奖/奖品": { ... },
                "Midasbuy/Midas": { ... },
                "主播/数字人": { ... },
                "游戏": { ... }
            },
            "high_frequency_words": "Combine high-frequency words and keywords in the form of a dictionary, where the key is the high-frequency word and the value is the number of occurrences, such as {'English': count1, 'English': count2, ...}. Arabic output is prohibited."
        }'''

    """

    # 调用 GPT-4.1
    try:
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT,  # 使用 Azure 部署名称
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"你的输入内容为以下评论列表：\n{lines_content}\n请返回完整的输出"}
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
    import re
    pattern = r'```json\s*([\s\S]*?)```'
    match = re.search(pattern, gpt_response)
    if match:
        gpt_response = match.group(1).strip()
    
    try:
        result_json = json.loads(gpt_response)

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
# 主流程：处理TXT文件
# --------------------------
if __name__ == "__main__":
    try:
        # 创建输出目录（如果不存在）
        os.makedirs(OUTPUT_DIR_PATH, exist_ok=True)
        
        # 生成输出文件名（基于输入文件名）
        base_name = os.path.splitext(os.path.basename(INPUT_TXT_PATH))[0]
        output_json_path = os.path.join(OUTPUT_DIR_PATH, f"{base_name}_tags.json")
        
        try:
            print(f"处理文件：{INPUT_TXT_PATH}")
            
            selected_lines = read_and_select_lines(INPUT_TXT_PATH, SELECTED_LINES_COUNT)
            print(f"已随机选取 {len(selected_lines)} 行内容")
 
            # 2. 调用 GPT-4.1 生成标签
            print("调用 GPT-4.1 处理内容...")
            gpt_result = call_azure_gpt(selected_lines)
            
            # 3. 解析并保存结果
            print("解析结果并保存...")
            parse_and_save(gpt_result, output_json_path)
            
            print(f"文件处理完成")
            
        except Exception as e:
            print(f"处理文件时出错：{str(e)}")
            
        print("\n所有处理完成！")
    
    except Exception as e:
        print(f"整体处理失败：{str(e)}")
