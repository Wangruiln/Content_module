import os
import re
import base64
import json
import datetime
import requests
from typing import List, Dict, Tuple, Optional
from openai import AzureOpenAI
AZURE_API_KEY = "8b435f0816e64bf19712209bb9d8fc16"
AZURE_ENDPOINT = "https://midas-openai2.openai.azure.com/"
AZURE_DEPLOYMENT = "gpt-4.1"  # 你的 Azure 部署名称
AZURE_API_VERSION = "2024-12-01-preview"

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

def step2_image_understanding(img_url: str, initial_context: str) -> Optional[str]:
    """
    步骤二：图片内容理解。
    输入图片和初始上下文，输出对图片内容的文字描述。
    """
    print(f"\n--- 步骤二：理解图片内容 ---")
    img_b64 = get_image_base64(img_url)
    if not img_b64:
        return None

    prompt = f"""
        你是一位资深的游戏图像分析师。

        【上下文内容】
        {initial_context}

        你的任务是：
        1、首先ocr识别图片中的文字。
        2、结合图片画面和上下文，理解图片属于什么类型的图片（如：游戏道具、游戏宣传图、游戏角色立绘、游戏UI界面、活动介绍等）。
        3、结合图片画面和上下文，描述图片的内容，要求描述具体且详细，至少20字以上。

        禁止和注意事项：
        1、禁止编造图片中的文字内容，必须基于图片实际内容进行描述。
        2、禁止编造图片类型，必须基于图片实际内容进行判断
        3、禁止通过上下文对图片内容和ocr文字进行编造
        4、注意OCR结果和图片理解的区别，OCR结果是对图片中文字的识别，图片理解是对图片整体内容和类型的描述。
        5、注意OCR结果不能从上下文中提取编造，只能从图片中识别，如果图片中没有文字，请直接回复“图片中没有文字”，不允许编造。
        输出要求：
        1、输出OCR结果。
        2、输出图片描述。
        3、输出图片类型
        """

    print(f"  -> 正在调用AI理解图片: `{img_url.split('/')[-1][:30]}...`")
    content_description = call_ai_api(prompt, image_b64=img_b64)
    
    if content_description:
        print(f"  -> AI图片理解成功: {content_description}")
    else:
        print("  -> AI图片理解失败。")
    return content_description

def call_ai_api(prompt: str, image_b64: Optional[str] = None, model_specific_params: Dict = None) -> Optional[str]:
    """一个通用的AI API调用函数，可以根据是否提供image_b64切换到视觉模型。"""

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    if image_b64:
        messages[0]["content"].append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
        # 为了视觉模型，我们把用户指令简化
        #messages.append({"role": "user", "content": "请基于输入和要求完成任务。"})
    
    try:
        client = AzureOpenAI(
            api_key=AZURE_API_KEY,
            azure_endpoint=AZURE_ENDPOINT,
            api_version=AZURE_API_VERSION
        )
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT,
            messages=messages,

        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        print(f"  -> AI API调用失败: {e}")
        return None

def main():
    # 示例图片URL和初始上下文
    img_url = "https://dev-hw-media-cdn-mingchao.kurogame.com/akiwebsite/images/1707926400000/41px04z9em54jtwcz1-1707987175376.png"
    initial_context = "首先是剧情故事的调整。在这段时间，我们将《鸣潮》的剧情故事进行了重写，删除了有争议的剧情，同时也针对性调整了角色人设。随着上述内容的修改，任务动线、演出动画、配音等资源也进行了大幅度的重制。本次测试新增了【跳过】功能，部分剧情可使用此功能快速体验后续情节。也新增了忌炎和凌阳专属故事线，希望帮助大家充分感受角色的魅力，结合配套玩法感受更加沉浸式的游戏体验。"

    # 执行步骤二：图片内容理解
    content_description = step2_image_understanding(img_url, initial_context)
    if content_description:
        print(f"\n最终图片内容描述:\n{content_description}")
    else:
        print("\n未能生成图片内容描述。")

if __name__ == "__main__":
    main()