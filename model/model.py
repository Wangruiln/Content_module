import os
import json
import requests
from dotenv import load_dotenv
from openai import AzureOpenAI

# 加载环境变量
load_dotenv()

class BaseModel:
    """基础模型类，定义统一接口"""
    def __init__(self):
        self.name = "Base Model"
        
    def generate_response(self, prompt, content):
        """生成响应的抽象方法，子类需实现"""
        raise NotImplementedError("子类必须实现generate_response方法")

class AzureOpenAIModel(BaseModel):
    """Azure OpenAI模型封装"""
    def __init__(self):
        super().__init__()
        self.name = "Azure OpenAI"
        self.api_key = os.getenv("AZURE_API_KEY")
        self.endpoint = os.getenv("AZURE_ENDPOINT")
        self.api_version = os.getenv("AZURE_API_VERSION")
        self.deployment = os.getenv("AZURE_DEPLOYMENT")
        
        # 验证必要的配置
        if not all([self.api_key, self.endpoint, self.api_version, self.deployment]):
            raise ValueError("Azure OpenAI的配置不完整，请检查.env文件")
            
        # 初始化客户端
        self.client = AzureOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.endpoint,
            api_version=self.api_version
        )
    
    def generate_response(self, prompt, content):
        """调用Azure OpenAI生成响应"""
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,  # 使用Azure部署名称
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"输入内容为{content}"}
                ],
                temperature=0  # 确保结果稳定
            )
            return response.choices[0].message.content
        
        except Exception as e:
            raise ValueError(f"Azure OpenAI调用失败：{str(e)}")

class HunyuanModel(BaseModel):
    """腾讯混元大模型封装"""
    def __init__(self):
        super().__init__()
        self.name = "腾讯混元"
        self.api_key = os.getenv("HUNYUAN_API_KEY")
        self.api_url = os.getenv("HUNYUAN_API_URL", "http://hunyuanapi.woa.com/openapi/v1/chat/completions")
        
        # 验证必要的配置
        if not self.api_key:
            raise ValueError("腾讯混元的API密钥未配置，请检查.env文件")
    
    def generate_response(self, prompt, content):
        """调用腾讯混元生成响应"""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        data = {
            "model": "hunyuan-turbo",
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": content}
            ]
        }
        
        try:
            response = requests.post(
                self.api_url, 
                headers=headers, 
                data=json.dumps(data)
            )
            
            response.raise_for_status()  # 检查请求是否成功
            json_data = response.json()
            
            # 提取回复内容
            if 'choices' in json_data and len(json_data['choices']) > 0:
                return json_data['choices'][0].get('message', {}).get('content', '')
            else:
                return "未获取到有效响应内容"
                
        except requests.exceptions.RequestException as e:
            raise ValueError(f"腾讯混元调用失败：{str(e)}")