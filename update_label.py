import os
import re
import json
from datetime import datetime
from openai import AzureOpenAI
from collections import defaultdict

first_level=["活动介绍", "版本更新", "角色介绍", "玩法攻略", "剧情与世界观", "系统与公告", "武器和道具" , "充值攻略"]
def extract_labels_from_json(json_dir):
    """从所有JSON文件中提取一级标签和二级标签"""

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
                    if first_label not in first_level:
                        print(first_label)

        except Exception as e:
            print(f"读取文件 {filename} 失败：{str(e)}")
            continue

if __name__ == "__main__":
   json_dir = "/data/home/rylanwang/content_label/test_output_tags"
   extract_labels_from_json(json_dir)
