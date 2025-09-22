import json
import time
import requests
from datetime import datetime
from typing import List, Dict, Optional, Any
import json
import os
from openai import AzureOpenAI
import re
AZURE_API_KEY = "8b435f0816e64bf19712209bb9d8fc16"
AZURE_ENDPOINT = "https://midas-openai2.openai.azure.com/"
AZURE_DEPLOYMENT = "gpt-4.1"  # 你的 Azure 部署名称
AZURE_API_VERSION = "2024-12-01-preview"
def call_azure_gpt(content):
    """调用 Azure GPT-4.1，生成带标签的结构化结果"""
    file_path = '/data/home/rylanwang/content_module/entity/entity.json'
    # 定义实体类型列表
    
    with open(file_path, 'r', encoding='utf-8') as file:
            # 加载JSON数据并转换为Python字典/列表
            entities_prompt = json.load(file)
    # 初始化 Azure OpenAI 客户端
    client = AzureOpenAI(
        api_key=AZURE_API_KEY,
        azure_endpoint=AZURE_ENDPOINT,
        api_version=AZURE_API_VERSION
    )
    
    prompt = f""""
    你是一个内容实体的判断专家，能够精准地判断文本内容中是否包含特定实体。

    实体词列表有：
    {entities_prompt}

    实体词列表结构化信息的含义为：(key为你可以输出的实体词库，value为可能出现的不同语言的实体词表达)
    {{
        "这个字段允许输出的实体词名": [
            "这个字段是可能出现的实体词名，从这里面匹配实体词"
        ]
    }}
    ***能力要求***
    - 对输入进行深入语义理解。
    - 仅可从已知实体词库表中选择最合适的实体词，不得虚构新标签。
    - 在提取实体词时，根据内容提取出对应的实体词，实体词的数量可能有多个，必须全部提取。
    - 不要对实体词内容进行理解，只进行简单的匹配工作。例如内容为“鸣潮敌人有哪些”，虽然数据库里有敌人实体词，但没有和敌人匹配的实体词，所以检索的内容为空，应输出空数组[].
    - 匹配时只要语义相近即可，不需要完全相同。例如query里出现普通攻击，也应该匹配到“普攻”实体词
    - 正则匹配出涉及到的所有实体词；尤其是query长度较长时，更要仔细正则匹配
    - 注意除了"可能出现的实体词名"，大小写的不同也要匹配上,名词的复数形式，动词的不同时态等等，比如“rover"也要匹配到"Rover",然后输出中文实体名

    ***提取实体词方法***
    - 可以先用正则匹配，找出所有实体词
    - 将用户询问和value字段里的不同语言表达判断相似度，提取出语义相近的实体词
    - 出现在专有名词里的实体词也需要一一提取，类似《tags1:tags2》,也要把两个实体词提取出来，其他情况也同样处理，只要出现实体词就提取

    ***注意事项
    - 注意，一段内容可能包含多个实体，也可能不包含任何实体。
    - 如果不包含任何实体，entity请返回空列表
    - 仅可从"允许输出的实体词名"中选择最合适的实体词，不得虚构新实体词，也不允许输出"可能出现的实体词名"。
    - 没有出现在实体词列表中的词语不允许凭空生成，出现的必须完整返回
    - 除了"midasbuy"，其他实体词只能输出中文
    - "midasbuy"必须完整出现才可以输出，比如出现“midas”等等都不可以输出"midasbuy"

    输出格式为JSON，结构：
    {{
          "entity": "[]",#以数组的形式返回, 包含一个一个实体类型的实体名，可以为空
    }}
    """
    
    # 调用 GPT-4.1
    try:
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT,  # 使用 Azure 部署名称
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"输入内容为{content}"}
            ],
            temperature=0  # 确保结果稳定，不省略内容
        )
        return response.choices[0].message.content
    
    except Exception as e:
        raise ValueError(f"GPT-4.1 调用失败：{str(e)}")
def call_deepseek_api(user_content):
    file_path = '/data/home/rylanwang/content_module/entity/entity.json'
    # 定义实体类型列表
    
    with open(file_path, 'r', encoding='utf-8') as file:
            # 加载JSON数据并转换为Python字典/列表
            entities_prompt = json.load(file)
    # 初始化 Azure OpenAI 客户端
    client = AzureOpenAI(
        api_key=AZURE_API_KEY,
        azure_endpoint=AZURE_ENDPOINT,
        api_version=AZURE_API_VERSION
    )
    
    prompt = f""""
    你是一个内容实体的判断专家，能够精准地判断文本内容中是否包含特定实体。

    实体词列表有：
    {entities_prompt}

    实体词列表结构化信息的含义为：(key为你可以输出的实体词库，value为可能出现的不同语言的实体词表达)
    {{
        "这个字段允许输出的实体词名": [
            "这个字段是可能出现的实体词名，从这里面匹配实体词"
        ]
    }}
    ***能力要求***
    - 对输入进行深入语义理解。
    - 仅可从已知实体词库表中选择最合适的实体词，不得虚构新标签。
    - 在提取实体词时，根据内容提取出对应的实体词，实体词的数量可能有多个，必须全部提取。
    - 不要对实体词内容进行理解，只进行简单的匹配工作。例如内容为“鸣潮敌人有哪些”，虽然数据库里有敌人实体词，但没有和敌人匹配的实体词，所以检索的内容为空，应输出空数组[].
    - 匹配时只要语义相近即可，不需要完全相同。例如query里出现普通攻击，也应该匹配到“普攻”实体词
    - 正则匹配出涉及到的所有实体词；尤其是query长度较长时，更要仔细正则匹配
    - 注意除了"可能出现的实体词名"，大小写的不同也要匹配上,名词的复数形式，动词的不同时态等等，比如“rover"也要匹配到"Rover",然后输出中文实体名

    ***提取实体词方法***
    - 可以先用正则匹配，找出所有实体词
    - 将用户询问和value字段里的不同语言表达判断相似度，提取出语义相近的实体词
    - 出现在专有名词里的实体词也需要一一提取，类似《tags1:tags2》,也要把两个实体词提取出来，其他情况也同样处理，只要出现实体词就提取

    ***注意事项
    - 注意，一段内容可能包含多个实体，也可能不包含任何实体。
    - 如果不包含任何实体，entity请返回空列表
    - 仅可从"允许输出的实体词名"中选择最合适的实体词，不得虚构新实体词，也不允许输出"可能出现的实体词名"。
    - 没有出现在实体词列表中的词语不允许凭空生成，出现的必须完整返回
    - 除了"midasbuy"，其他实体词只能输出中文
    - "midasbuy"必须完整出现才可以输出，比如出现“midas”等等都不可以输出"midasbuy"

    输出格式为JSON，结构：
    {{
          "entity": "[]",#以数组的形式返回, 包含一个一个实体类型的实体名，可以为空
    }}
    """
    url = "https://api.lkeap.cloud.tencent.com/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer sk-OfwXFFMqX6heY7acHeMDioasX6fodleaKeZuu1gCGYZ5LJ4S"
    }
    data = {
        "model": "deepseek-v3-0324",
        "messages": [
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": user_content
            }
        ]
    }
    try:
        # 发送POST请求，stream=True用于处理流式响应
        response = requests.post(
            url, 
            headers=headers, 
            data=json.dumps(data),
        )
        
        response.raise_for_status()  # 检查请求是否成功

        # 解析完整响应
        json_data = response.json()
        
        # 提取回复内容
        if 'choices' in json_data and len(json_data['choices']) > 0:
            content = json_data['choices'][0].get('message', {}).get('content', '')
            pattern = r'```json\s*([\s\S]*?)```'
            match = re.search(pattern,content)
            if match:
                content = match.group(1).strip()
            return content
    except requests.exceptions.RequestException as e:
        print(f"请求发生错误: {e}")

def call_hunyuan_api(user_content):

    file_path = '/data/home/rylanwang/content_module/entity/entity.json'
    # 定义实体类型列表
    
    with open(file_path, 'r', encoding='utf-8') as file:
            # 加载JSON数据并转换为Python字典/列表
            entities_prompt = json.load(file)
    
    prompt = f""""
    你是一个内容实体的判断专家，能够精准地判断文本内容中是否包含特定实体。

    实体词列表有：
    {entities_prompt}

    实体词列表结构化信息的含义为：(key为你可以输出的实体词库，value为可能出现的不同语言的实体词表达)
    {{
        "这个字段允许输出的实体词名": [
            "这个字段是可能出现的实体词名，从这里面匹配实体词"
        ]
    }}
    ***能力要求***
    - 对输入进行深入语义理解。
    - 仅可从已知实体词库表中选择最合适的实体词，不得虚构新标签。
    - 在提取实体词时，根据内容提取出对应的实体词，实体词的数量可能有多个，必须全部提取。
    - 不要对实体词内容进行理解，只进行简单的匹配工作。例如内容为“鸣潮敌人有哪些”，虽然数据库里有敌人实体词，但没有和敌人匹配的实体词，所以检索的内容为空，应输出空数组[].
    - 匹配时只要语义相近即可，不需要完全相同。例如query里出现普通攻击，也应该匹配到“普攻”实体词
    - 正则匹配出涉及到的所有实体词；尤其是query长度较长时，更要仔细正则匹配
    - 注意除了"可能出现的实体词名"，大小写的不同也要匹配上,名词的复数形式，动词的不同时态等等，比如“rover"也要匹配到"Rover",然后输出中文实体名

    ***提取实体词方法***
    - 可以先用正则匹配，找出所有实体词
    - 将用户询问和value字段里的不同语言表达判断相似度，提取出语义相近的实体词
    - 出现在专有名词里的实体词也需要一一提取，类似《tags1:tags2》,也要把两个实体词提取出来，其他情况也同样处理，只要出现实体词就提取

    ***注意事项
    - 注意，一段内容可能包含多个实体，也可能不包含任何实体。
    - 如果不包含任何实体，entity请返回空列表
    - 仅可从"允许输出的实体词名"中选择最合适的实体词，不得虚构新实体词，也不允许输出"可能出现的实体词名"。
    - 没有出现在实体词列表中的词语不允许凭空生成，出现的必须完整返回
    - 除了"midasbuy"，其他只能输出中文
    - "midasbuy"必须完整出现才可以输出，比如出现“midas”等等都不可以输出"midasbuy"

    输出格式为JSON，结构：
    {{
          "entity": "[]",#以数组的形式返回可以为空
    }}
    """

    url = "http://hunyuanapi.woa.com/openapi/v1/chat/completions"
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer iTN65wzhIdcVLrpyHu3A4d7eYpAPqmCJ"
    }
    
    data = {
        "model": "hunyuan-turbo",
        "messages": [
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": user_content
            }
        ]
    }
    
    try:
        # 发送POST请求，stream=True用于处理流式响应
        response = requests.post(
            url, 
            headers=headers, 
            data=json.dumps(data),
        )
        
        response.raise_for_status()  # 检查请求是否成功

        # 解析完整响应
        json_data = response.json()
        
        # 提取回复内容
        if 'choices' in json_data and len(json_data['choices']) > 0:
            content = json_data['choices'][0].get('message', {}).get('content', '')
            return content
    except requests.exceptions.RequestException as e:
        print(f"请求发生错误: {e}")
def client_post(content_ids):

    url = "http://9.134.51.90:8001/trpc.midas_oversea.data_agent.CrawlerAgentSvr/ListContents"
    # 请求头
    headers = {
        "Content-Type": "application/json"
    }
    # 请求数据
    data = {
        "content_ids": [content_ids]
    }
    try:
        # 发送POST请求
        response = requests.post(url, headers=headers, data=json.dumps(data))

        # 检查请求是否成功
        response.raise_for_status()
        
        # 打印响应内容
        print("请求成功，响应内容：")
        return response
        
    except requests.exceptions.RequestException as e:
        print(f"请求发生错误：{e}")

def main():
    # 准备请求参数（要查询的内容ID列表）
    # 这里替换为您实际需要查询的content_ids
    id_path = '/data/home/rylanwang/content_label/test/ids.txt'
    try:
        with open(id_path, 'r', encoding='utf-8') as file:
            content_ids = [line.strip() for line in file.readlines() if line.strip()]
    except FileNotFoundError:
        print(f"找不到 {id_path} 文件。请确保文件存在于当前目录。")
    
    ided_path = '/data/home/rylanwang/content_label/test/content_ids.txt'
    try:
        with open(ided_path, 'r', encoding='utf-8') as file:
            contented_ids = [line.strip() for line in file.readlines() if line.strip()]
    except FileNotFoundError:
        print(f"找不到 {ided_path} 文件。请确保文件存在于当前目录。")
    
    dir_path = "/data/home/rylanwang/content_module/entity"  # 替换为你的目录路径
    chinese_list = []

    # 遍历目录下所有文件
    for root, dirs, files in os.walk(dir_path):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                # 读取文件内容
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # 提取中文（包括汉字和常用中文标点）
                    chinese = re.findall(r'[\u4e00-\u9fa5\uff01-\uff5e]+', content)
                    if chinese:  # 只添加有内容的结果
                        chinese_list.extend(chinese)
            except:
                continue  # 跳过无法读取的文件

    # 调用API获取内容
    # 这里使用None作为上下文，实际应用中可以传入需要的上下文对象
    score_hunyuan=0
    score_gpt=0
    score_ds=0
    for content_id in content_ids:
        try:
            # 检查content_id是否已经处理过
            if content_id in contented_ids:
                continue
            response = client_post(content_id).content.decode('utf-8')
            response = json.loads(response)
            content = response.get("content",[])
            if not content:
                print(f"内容ID {content_id} 没有内容，跳过处理。")
                continue
            # 遍历内容列表并打印
            print(f"处理内容ID: {content[0]['content_id']}")
            print(f"内容: {content[0]['content']}")
            print(f"标签: {content[0]['tags']}")
            structured_result = call_hunyuan_api(content[0]['content'])
            for key, value in json.loads(structured_result).items():
                print(f"{key}: {value}")
                filtered_entities = content[0]['tags'] + [entity for entity in value if entity in chinese_list]
            print(f"调用hunyuan API，标签: {filtered_entities}")
            score_hunyuan+=len(filtered_entities)
            
            structured_result = call_deepseek_api(content[0]['content'])
            for key, value in json.loads(structured_result).items():
                print(f"{key}: {value}")
                filtered_entities = content[0]['tags'] + [entity for entity in value if entity in chinese_list]
            print(f"调用deepseekv3 API，标签: {filtered_entities}")
            score_ds+=len(filtered_entities)

            structured_result = call_azure_gpt(content[0]['content'])
            for key, value in json.loads(structured_result).items():
                print(f"{key}: {value}")
                filtered_entities = content[0]['tags'] + [entity for entity in value if entity in chinese_list]
            print(f"调用gpt4.1 API，标签: {filtered_entities}")
            score_gpt+=len(filtered_entities)

                
            # app_id = "test_app"
            # business_info = {
            #     "game_id": "midas",
            # }
            # content_infos = [
            #     {
            #         "id": content_id,
            #         "tags": filtered_entities,
            #     }
            # ]
            # print(f"调用WriteContent API，标签: {filtered_entities}")
            # #breakpoint()
            # status_code, response_text, error = call_write_content_api(
            #     app_id, business_info, content_infos
            # )
            # if error:
            #     print(f"调用失败: {error}")
            # else:
            #     print(f"状态码: {status_code}")
            #     print(f"响应内容: {response_text}")
        except Exception as e:
            print(f"处理内容ID {content_id} 时发生错误: {str(e)}")
            continue
        print(f"hunyuan得分: {score_hunyuan}")
        print(f"gpt4.1得分: {score_gpt}")
        print(f"deepseek得分: {score_ds}")

if __name__ == "__main__":
    main()


