import re
import requests
import base64
from typing import List, Dict
import os
from openai import AzureOpenAI
import json
import datetime
AZURE_API_KEY = "8b435f0816e64bf19712209bb9d8fc16"
AZURE_ENDPOINT = "https://midas-openai2.openai.azure.com/"
AZURE_DEPLOYMENT = "gpt-4.1"  # 你的 Azure 部署名称
AZURE_API_VERSION = "2024-12-01-preview"

MARKDOWN_FOLDER_PATH = "/data/home/rylanwang/content_module/content" 
OUTPUT_JSON_FILE = "processed_results.json"

def load_content_from_markdown(markdown_text: str):
    """
    **修复版**: 通用化预处理，为每张图片精准提取其“上文”和“下文”。
    使用迭代式构建上下文的方法，确保逻辑完整和准确。

    Args:
        markdown_text: 原始的 Markdown 格式字符串。

    Returns:
        一个字典列表，每个字典包含一个图片URL和其组合后的上下文。
    """
    print("--- 步骤一：通用化上下文关联（修复版） ---")
    
    # 使用正则表达式查找所有图片链接和它们在文本中的位置
    # finditer 返回一个迭代器，包含每个匹配对象的详细信息
    image_matches = list(re.finditer(r'!\[\]\((.*?)\)', markdown_text))
    
    if not image_matches:
        print("警告: 文本中未找到任何图片链接。")
        return []

    # 用于存储最终结果的列表
    image_data_list = []
    
    # 获取整个文本的长度，用于切片
    text_length = len(markdown_text)

    # 定义一个辅助函数来清理文本片段
    def clean_text(text: str) -> str:
        return re.sub(r'\s+', ' ', text.strip()) # 将多余空白符替换为单个空格

    # 遍历所有找到的图片匹配项
    for i, match in enumerate(image_matches):
        img_url = match.group(1)
        img_start_pos = match.start()
        img_end_pos = match.end()

        # --- 1. 提取上文 (图片之前的文本) ---
        # 上文是：上一张图片的结束位置 和 当前图片的开始位置 之间的文本
        prev_end_pos = 0
        if i > 0:
            prev_end_pos = image_matches[i-1].end()
        
        # 确保上文不会是空的或无效的
        if prev_end_pos < img_start_pos:
            text_before = clean_text(markdown_text[prev_end_pos:img_start_pos])
        else:
            text_before = ""

        # --- 2. 提取下文 (图片之后的文本) ---
        # 下文是：当前图片的结束位置 和 下一张图片的开始位置（或文末） 之间的文本
        next_start_pos = text_length
        if i < len(image_matches) - 1:
            next_start_pos = image_matches[i+1].start()
            
        # 确保下文不会是空的或无效的
        if img_end_pos < next_start_pos:
            text_after = clean_text(markdown_text[img_end_pos:next_start_pos])
        else:
            text_after = ""

        # --- 3. 组合上下文 ---
        # 策略：上文更重要，我们把它放在前面。下文作为补充。
        # 如果上下文都太短，可以尝试扩大范围或只取更长的那一部分。这里我们简单拼接。
        combined_context = ""
        if text_before:
            combined_context += f"【图片之前的说明】\n{text_before}\n\n"
        if text_after:
            combined_context += f"【图片之后的说明】\n{text_after}"
            
        # 过滤掉那些上下文信息量实在太少的图片（例如，图片孤零零地放在一堆分隔符中）
        
        image_data_list.append({
            "image_url": img_url,
            "context": combined_context
        })
        print(f"图片 {i+1} ('{img_url.split('/')[-1][:25]}...') 关联上下文成功.")


    print(f"\n预处理完成，共为 {len(image_data_list)} 张图片准备好了充足的上下文信息。")
    return image_data_list

def get_image_base64(image_url: str) -> str:
    """下载图片并转换为base64编码字符串"""
    try:
        response = requests.get(image_url, timeout=20)
        response.raise_for_status()
        image_data = response.content
        return base64.b64encode(image_data).decode('utf-8')
    except requests.exceptions.RequestException as e:
        print(f"错误：无法下载图片 {image_url}。原因: {e}")
        return None

def generate_title_with_ai(image_url: str, context_text: str):
    """根据图片URL和上下文文本，调用选定的AI模型生成标题。"""
    # 为了不在生成标题时重复下载，我们在这里下载并返回base64
    image_b64 = get_image_base64(image_url)
    if not image_b64:
        return None, None
    
    client = AzureOpenAI(
        api_key=AZURE_API_KEY,
        azure_endpoint=AZURE_ENDPOINT,
        api_version=AZURE_API_VERSION
    )

    SYSTEM_PROMPT = """你是一位精通多语言、专业的游戏内容运营分析师。你的唯一任务是，根据用户提供的图片和其关联的文本上下文，为这张图片生成一个最精炼、最吸引人的标题。

        你的决策和生成的标题必须遵循以下核心原则：

        1.  **深度理解**: 仔细阅读文本上下文，识别出其中的关键信息，例如但不限于：活动名称、上线/结束时间、核心角色、重要道具、限定的游戏玩法（如挑战、副本）、主要奖励等。同时，仔细分析图片内容，识别画面主体（是角色、道具、场景、UI界面还是概念艺术？）、氛围（是史诗、唯美、紧张还是神秘？）和传达的核心信息。

        2.  **标题生成策略**:
            *   **信息融合**: 将文本中的关键信息与图片中的视觉元素进行融合,关键信息包括角色名、地点名、重要活动等。
            *   **强调核心卖点**: 如果图片展示了奖励道具，标题应突出奖励的丰厚。如果图片是壮观场景，标题应突出探索感。
            *   **风格匹配**: 根据图片和文本的整体氛围，选择合适的词汇。可以是史诗感（如“终焉的号角”）、唯美感（如“月下的低语”）、活泼感（如“双倍快乐大放送！”）或紧迫感（如“限时挑战开启！”）。

        3.  **输出格式约束**:
            *   **长度**: 严格控制在 **8 到 15 个汉字**之间。
            *   **内容**: 只输出一个标题本身。
            *   **禁止**: 不要添加任何解释、序号（如1. 2. 3.）、引号（“ ”）、标签（#）或任何其他格式符号。
            *   **兜底**: 如果图片或文本信息量极少，无法生成优质标题，请生成一个通用但符合游戏风格的标题。

        你的最终输出必须是直接可用的、高质量的标题文本。
    """

    user_prompt_content = f"""
        **【关联文本上下文】**
        {context_text}

        **【你的任务】**
        请仔细分析上图和上述文本，并按照你的核心原则，为这张图片生成一个最佳标题。
        """
    try:
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},{"role": "user", "content": [{"type": "text", "text": user_prompt_content}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},},],}],
        )
        generated_title = response.choices[0].message.content.strip()
        print(f"  -> GPT-4.1 生成结果: {generated_title}")
    except Exception as e:
        print(f"  -> API调用失败: {e}")
        return None, image_b64 # 如果API失败，标题为None，但仍返回base64以便记录
    return generated_title, image_b64

def post_process_titles(raw_titles: List[str]) -> List[str]:
    print("\n--- 步骤三：后处理生成结果 ---")
    final_titles = []
    for title in raw_titles:
        processed_title = title.strip()
        if not processed_title or len(processed_title) < 4 or len(processed_title) > 20 or "失败" in processed_title or "错误" in processed_title:
            processed_title = "游戏精彩内容"
        print(f"原始: '{title}'  -> 最终: '{processed_title}'")
        final_titles.append(processed_title)
    return final_titles

def scan_and_read_markdowns(folder_path: str) -> Dict[str, str]:
    """
    扫描指定文件夹下的所有.md文件，并读取内容。
    返回一个字典，键为文件名，值为文件内容。
    """
    if not os.path.isdir(folder_path):
        print(f"错误：文件夹 '{folder_path}' 不存在！")
        os.makedirs(folder_path) # 如果文件夹不存在，则自动创建
        print(f"已自动创建文件夹: '{folder_path}'，请将Markdown文件放入其中后重试。")
        return {}

    markdown_files = {}
    for filename in os.listdir(folder_path):
        if filename.endswith(".md"):
            filepath = os.path.join(folder_path, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    if content.strip(): # 确保文件不为空
                        markdown_files[filename] = content
            except Exception as e:
                print(f"  -> 读取文件 {filename} 失败: {e}")
    
    print(f"共找到 {len(markdown_files)} 个Markdown文件。\n")
    return markdown_files

def save_to_json_file(data: List[Dict], filepath: str):
    """将处理好的数据列表保存到JSON文件中。"""
    print(f"\n--- 正在将结果保存到JSON文件: {filepath} ---")
    try:
        # ensure_ascii=False 保证中文可以正常显示
        # indent=4 使JSON文件格式化，易于阅读
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        print(f"成功保存 {len(data)} 条记录到 {filepath}")
    except IOError as e:
        print(f"错误：无法写入文件 {filepath}。原因: {e}")
    except Exception as e:
        print(f"保存JSON时发生未知错误: {e}")

def main():
    # 你的 Markdown 内容 - 这个可以是任何游戏公告，无需修改代码

    all_results_data = []

    # 1. 扫描并读取所有Markdown文件
    if not os.path.exists(MARKDOWN_FOLDER_PATH):
        print(f"错误：指定的输入文件夹不存在: {MARKDOWN_FOLDER_PATH}")

    markdown_files_data = scan_and_read_markdowns(MARKDOWN_FOLDER_PATH)
    for filename, content in markdown_files_data.items():
        print(f"\n==================== 开始处理文件: {filename} ====================")
        
        image_tasks = load_content_from_markdown(content)
        if not image_tasks:
            print(f"文件 '{filename}' 中未找到有效图片，跳过。")
            continue
        
        print(f"在 '{filename}' 中找到 {len(image_tasks)} 个待处理图片。")
        
        for task in image_tasks:
            img_url = task['image_url']
            context = task['context']
            
            print(f"\n---> 正在处理图片: {img_url.split('/')[-1][:35]}...")
            
            # 2.1 AI 生成标题和下载图片
            # 修改generate_title_with_ai使其同时返回base64，避免重复下载
            title, img_b64 = generate_title_with_ai(img_url, context)
            
            if not title:
                print(f"标题生成失败，跳过该图片: {img_url}")
                continue
            
            print(f"  -> AI 生成结果: {title}")
            
            # 2.2 组织数据并添加到总列表
            processed_record = {
                "source_file": filename,
                "image_url": img_url,
                "image_filename": os.path.basename(img_url), # 提取纯文件名，方便查看
                "generated_title": title,
            }
            all_results_data.append(processed_record)
    
    # 3. 所有文件处理完毕后，将所有结果一次性写入JSON文件
    if all_results_data:
        save_to_json_file(all_results_data, OUTPUT_JSON_FILE)
    else:
        print("\n==================== 处理完毕，没有生成任何结果。 ====================")

if __name__ == "__main__":
    main()
