import requests
import json
from typing import Dict, Any, Optional, List

class ImageTitleAPIClient:
    """游戏图片标题生成API客户端（适配最新响应结构）"""
    
    def __init__(self, api_url: str = "http://localhost:8001/generate-game-image-title"):
        """
        初始化API客户端
        
        :param api_url: API端点URL，默认为本地服务地址
        """
        self.api_url = api_url
        self.headers = {
            "Content-Type": "application/json"
        }
    
    def generate_titles(self, content: str, url_list: List[str]) -> Optional[Dict[str, Any]]:
        """
        调用API生成图片标题和标签
        
        :param content: 关联的文本内容
        :param url_list: 图片URL列表
        :return: API响应结果字典，包含status和results字段；None表示调用失败
        """
        # 构建请求数据
        payload = {
            "content": content,
            "url_list": url_list
        }
        
        try:
            # 发送POST请求
            response = requests.post(
                self.api_url,
                headers=self.headers,
                data=json.dumps(payload),
                timeout=60  # 超时设置
            )
            
            # 检查HTTP状态码
            if response.status_code == 200:
                return response.json()
            else:
                print(f"API调用失败，HTTP状态码: {response.status_code}")
                print(f"错误详情: {response.text}")
                return None
                
        except requests.exceptions.Timeout:
            print("API调用超时（超过60秒）")
            return None
        except requests.exceptions.ConnectionError:
            print("无法连接到API服务，请检查服务是否启动或URL是否正确")
            return None
        except Exception as e:
            print(f"API调用发生异常: {str(e)}")
            return None

# 示例用法
if __name__ == "__main__":
    # 初始化客户端
    client = ImageTitleAPIClient()
    
    # 示例1：正常调用（包含内容和图片URL）
    content = "[挽歌永不落幕]角色活动唤取——「弗洛洛」机率UP\n活动期间，5星角色「弗洛洛」、4星角色「桃祈」「灯灯」「渊武」唤取机率限时提升！\n✦活动时间✦2.5版本更新后 ~ 2025年8月14日09:59（伺服器时间）\n✦开放条件✦联觉等级达到8级，或在任务「嘤鸣初相召」中完成实战检测后开启【唤取】功能。\n✦唤取说明✦\n- [挽歌永不落幕]归属于【角色活动唤取】。漂泊者可使用【浮金波纹】进行唤取，至多10次唤取必获得至少1个4星或以上内容（内容包括角色和武器）。\n- 所有归属于【角色活动唤取】的活动共用5星保底机制，漂泊者未获得5星角色的保底计数将在任意【角色活动唤取】活动中合并计算，并在获得5星角色后重新计数。\n- 活动期间UP角色「弗洛洛」仅可在[挽歌永不落幕]角色活动唤取中获得，活动结束后暂无获取途径。\n- 活动期间UP角色「弗洛洛」的【回音频段】将会同步上架【余波珊瑚】商店，永久限购2次，唤取活动结束后将会下架。\n- 活动期间，【角色活动唤取】所UP角色将开放对应[初露峥嵘]角色试用活动，使用所选【试用角色】组成的队伍完成挑战即可领取奖励。\n※更多活动详细说明，请前往游戏内【唤取】介面查看。\n![](https://hw-media-cdn-mingchao.kurogame.com/object/1753200000000/f6y7xxmkxoxgeeytlt-1753236232156.jpg)"
    url_list = ["https://hw-media-cdn-mingchao.kurogame.com/object/1753200000000/f6y7xxmkxoxgeeytlt-1753236232156.jpg"]

    
    print("=== 示例1：正常调用API ===")
    result = client.generate_titles(content, url_list)
    print(result)
    if result:
        # 解析顶层状态
        print(f"整体处理状态: {result.get('status')}")
        
        # 解析每个URL的处理结果
        results = result.get('results', {})
        print(f"共处理 {len(results)} 个图片URL\n")
        
        for url, details in results.items():
            print(f"图片URL: {url}")
            print(f"生成标题: {details.get('generated_title', '未生成')}")
            print(f"生成标签: {details.get('generated_tags', [])}")
            print(f"图片内容描述: {details.get('image_content_description', '无')}")
            print(f"初始上下文: {details.get('initial_context', '无')}")
            print("-" * 80)
    
    
    