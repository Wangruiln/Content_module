import os
import re
import base64
import json
import datetime
import requests
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import AzureOpenAI
from fastapi import FastAPI
from pydantic import BaseModel

# -------------------------- 配置参数 --------------------------
AZURE_API_KEY = ""
AZURE_ENDPOINT = "https://midas-openai2.openai.azure.com/"
AZURE_DEPLOYMENT = "gpt-4.1"
AZURE_API_VERSION = "2024-12-01-preview"
OUTPUT_JSON_FILE = "processed_results.json"
MAX_WORKERS = 5  # 并行处理的最大线程数

# 智能分块配置
CONTEXT_WINDOW_CONFIG = {
    "target_context_chars": 350,
    "max_context_chars": 500,
    "priority_sentences_before": 3,
    "priority_sentences_after": 2,
    "sentences_per_layer": 2,
}

# 实体词库 (省略部分内容以简化展示)
entity_words = {
    "瑝珑": [
        "瑝珑",
        "瑝瓏",
        "Huanglong"
    ],
    "今州": [
        "今州",
        "今州",
        "Jinzhou"
    ],
    "乘霄山": [
        "乘霄山",
        "乘霄山",
        "Mt. Firmament"
    ],
    "黑海岸": [
        "黑海岸",
        "黑海岸",
        "Black Shores"
    ],
    "黎那汐塔": [
        "黎那汐塔",
        "黎那汐塔",
        "Rinascita"
    ],
    "拉古那": [
        "拉古那",
        "拉古那",
        "Ragunna"
    ],
    "黎乔利群岛": [
        "黎乔利群岛",
        "黎喬利群島",
        "Riccioli Islands"
    ],
    "埃弗拉德金库": [
        "埃弗拉德金库",
        "埃弗拉德金庫",
        "Averardo Vault"
    ],
    "阿纽维林": [
        "阿纽维林",
        "阿紐維林",
        "Avinoleum"
    ],
    "贝奥海域": [
        "贝奥海域",
        "貝奧海域",
        "Beohr Waters"
    ],
    "七丘": [
        "七丘",
        "七丘",
        "Septimont"
    ],
    "伤痕": [
        "伤痕",
        "傷痕",
        "Scar"
    ],
    "无冠者": [
        "无冠者",
        "無冠者",
        "Crownless"
    ],
    "无妄者": [
        "无妄者",
        "無妄者",
        "Dreamless"
    ],
    "鸣钟之龟": [
        "鸣钟之龟",
        "鳴鐘之龜",
        "Bell-Borne Geochelone"
    ],
    "角": [
        "角",
        "角",
        "Jué"
    ],
    "辉萤军势": [
        "辉萤军势",
        "輝螢軍勢",
        "Lampylumen Myriad"
    ],
    "燎照之骑": [
        "燎照之骑",
        "燎照之騎",
        "Inferno Rider"
    ],
    "飞廉之猩": [
        "飞廉之猩",
        "飛廉之猩",
        "Feilian Beringal"
    ],
    "云闪之鳞": [
        "云闪之鳞",
        "雲閃之鱗",
        "Thundering Mephis"
    ],
    "朔雷之鳞": [
        "朔雷之鳞",
        "朔雷之鱗",
        "Tempest Mephis"
    ],
    "哀声鸷": [
        "哀声鸷",
        "哀聲鷙",
        "Mourning Aix"
    ],
    "无常凶鹭": [
        "无常凶鹭",
        "無常凶鷺",
        "Impermanence Heron"
    ],
    "聚械机偶": [
        "聚械机偶",
        "聚械機偶",
        "Mech Abomination"
    ],
    "无归的谬误": [
        "无归的谬误",
        "無歸的謬誤",
        "Fallacy of No Return"
    ],
    "罗蕾莱": [
        "罗蕾莱",
        "羅蕾萊",
        "Lorelei"
    ],
    "赫卡忒": [
        "赫卡忒",
        "赫卡忒",
        "Hecate"
    ],
    "异构武装": [
        "异构武装",
        "異構武裝",
        "Sentry Construct"
    ],
    "叹息古龙": [
        "叹息古龙",
        "嘆息古龍",
        "Dragon of Dirge"
    ],
    "共鸣回响·芙露德莉斯": [
        "共鸣回响·芙露德莉斯",
        "共鳴回響·芙露德莉斯",
        "Reminiscence: Fleurdelys"
    ],
    "凯尔匹": [
        "凯尔匹",
        "凱爾匹",
        "Kelpie"
    ],
    "荣耀狮像": [
        "荣耀狮像",
        "榮耀獅像",
        "Lioness of Glory"
    ],
    "漂泊者": [
        "漂泊者",
        "漂泊者",
        "Rover"
    ],
    "秧秧": [
        "秧秧",
        "秧秧",
        "Yangyang"
    ],
    "炽霞": [
        "炽霞",
        "熾霞",
        "Chixia"
    ],
    "白芷": [
        "白芷",
        "白芷",
        "Baizhi"
    ],
    "长离": [
        "长离",
        "長離",
        "Changli"
    ],
    "今汐": [
        "今汐",
        "今汐",
        "Jinhsi"
    ],
    "吟霖": [
        "吟霖",
        "吟霖",
        "Yinlin"
    ],
    "忌炎": [
        "忌炎",
        "忌炎",
        "Jiyan"
    ],
    "凌阳": [
        "凌阳",
        "凌陽",
        "Lingyang"
    ],
    "维里奈": [
        "维里奈",
        "維里奈",
        "Verina"
    ],
    "鉴心": [
        "鉴心",
        "鑒心",
        "Jianxin"
    ],
    "桃祈": [
        "桃祈",
        "桃祈",
        "Taoqi"
    ],
    "渊武": [
        "渊武",
        "淵武",
        "Yuanwu"
    ],
    "丹瑾": [
        "丹瑾",
        "丹瑾",
        "Danjin"
    ],
    "莫特斐": [
        "莫特斐",
        "莫特斐",
        "Mortefi"
    ],
    "散华": [
        "散华",
        "散華",
        "Sanhua"
    ],
    "折枝": [
        "折枝",
        "折枝",
        "Zhezhi"
    ],
    "相里要": [
        "相里要",
        "相里要",
        "Xiangli Yao"
    ],
    "釉瑚": [
        "釉瑚",
        "釉瑚",
        "Youhu"
    ],
    "灯灯": [
        "灯灯",
        "燈燈",
        "Lumi"
    ],
    "安可": [
        "安可",
        "安可",
        "Encore"
    ],
    "秋水": [
        "秋水",
        "秋水",
        "Aalto"
    ],
    "椿": [
        "椿",
        "椿",
        "Camellya"
    ],
    "守岸人": [
        "守岸人",
        "守岸人",
        "The Shorekeeper"
    ],
    "菲比": [
        "菲比",
        "菲比",
        "Phoebe"
    ],
    "布兰特": [
        "布兰特",
        "布蘭特",
        "Brant"
    ],
    "洛可可": [
        "洛可可",
        "洛可可",
        "Roccia"
    ],
    "赞妮": [
        "赞妮",
        "讃妮",
        "Zani"
    ],
    "珂莱塔·莫塔里": [
        "珂莱塔·莫塔里",
        "珂萊塔·莫塔里",
        "Carlotta Montelli"
    ],
    "坎特蕾拉·翡萨烈": [
        "坎特蕾拉·翡萨烈",
        "坎特蕾拉·翡薩烈",
        "Cantarella Fisalia"
    ],
    "夏空·托卡塔": [
        "夏空·托卡塔",
        "夏空·托卡塔",
        "Ciaccona Toccata"
    ],
    "卡提希娅": [
        "卡提希娅",
        "卡提希婭",
        "Cartethyia"
    ],
    "露帕": [
        "露帕",
        "露帕",
        "Lupa"
    ],
    "卡卡罗": [
        "卡卡罗",
        "卡卡羅",
        "Calcharo"
    ],
    "弗洛洛": [
        "弗洛洛",
        "弗洛洛",
        "Phrolova"
    ],
    "仇远": [
        "仇远",
        "仇遠",
        "Qiuyuan"
    ],
    "千咲": [
        "千咲",
        "千咲",
        "Chisa"
    ],
    "嘉贝莉娜": [
        "嘉贝莉娜",
        "嘉貝莉娜",
        "Galbrena"
    ],
    "尤诺": [
        "尤诺",
        "尤諾",
        "Iuno"
    ],
    "奥古斯塔": [
        "奥古斯塔",
        "奧古斯塔",
        "Augusta"
    ],
    "卜灵": [
        "卜灵",
        "卜靈",
        "Buling"
    ],
    "索拉里斯": [
        "索拉里斯",
        "索拉里斯",
        "Solaris-3"
    ],
    "悲鸣": [
        "悲鸣",
        "悲鳴",
        "The Lament"
    ],
    "回音": [
        "回音",
        "回音",
        "Remnant"
    ],
    "残响": [
        "残响",
        "殘響",
        "Reverberation"
    ],
    "海蚀现象": [
        "海蚀现象",
        "海蝕現象",
        "Waveworn Phenomena"
    ],
    "黑潮": [
        "黑潮",
        "黑潮",
        "The Dark Tide"
    ],
    "残象": [
        "残象",
        "殘象",
        "Tacet Discord"
    ],
    "鸣式": [
        "鸣式",
        "鳴式",
        "Threnodian"
    ],
    "岁主": [
        "岁主",
        "歲主",
        "Sentinels"
    ],
    "无音区": [
        "无音区",
        "無音區",
        "Tacet Field"
    ],
    "声骸": [
        "声骸",
        "聲骸",
        "Echo"
    ],
    "共鸣者": [
        "共鸣者",
        "共鳴者",
        "Resonator"
    ],
    "共鸣能力": [
        "共鸣能力",
        "共鳴能力",
        "Forte"
    ],
    "声痕": [
        "声痕",
        "聲痕",
        "Tacet Mark"
    ],
    "冷凝": [
        "冷凝",
        "冷凝",
        "Glacio"
    ],
    "热熔": [
        "热熔",
        "熱熔",
        "Fusion"
    ],
    "导电": [
        "导电",
        "導電",
        "Electro"
    ],
    "气动": [
        "气动",
        "氣動",
        "Aero"
    ],
    "衍射": [
        "衍射",
        "衍射",
        "Spectro"
    ],
    "湮灭": [
        "湮灭",
        "湮滅",
        "Havoc"
    ],
    "物理": [
        "物理",
        "物理",
        "Physical"
    ],
    "长刃": [
        "长刃",
        "長刃",
        "Broadblade"
    ],
    "迅刀": [
        "迅刀",
        "迅刀",
        "Sword"
    ],
    "佩枪": [
        "佩枪",
        "佩槍",
        "Pistols"
    ],
    "臂铠": [
        "臂铠",
        "臂鎧",
        "Gauntlet"
    ],
    "音感仪": [
        "音感仪",
        "音感儀",
        "Rectifier"
    ],
    "索拉等阶": [
        "索拉等阶",
        "索拉等階",
        "SOL3 Phase Level"
    ],
    "联觉等级": [
        "联觉等级",
        "聯覺等級",
        "Union Level"
    ],
    "唤取": [
        "唤取",
        "喚取",
        "Convene"
    ],
    "星声": [
        "星声",
        "星聲",
        "Astrite"
    ],
    "成就": [
        "成就",
        "成就",
        "Trophies"
    ],
    "先约电台": [
        "先约电台",
        "先約電台",
        "Pioneer Podcast"
    ],
    "轻波级": [
        "轻波级",
        "輕波級",
        "Common Class"
    ],
    "巨浪级": [
        "巨浪级",
        "巨浪級",
        "Elite Class"
    ],
    "怒涛级": [
        "怒涛级",
        "怒濤級",
        "Overlord Class"
    ],
    "海啸级": [
        "海啸级",
        "海嘯級",
        "Calamity Class"
    ],
    "普攻": [
        "普攻",
        "普攻",
        "Basic Attack"
    ],
    "重击": [
        "重击",
        "重擊",
        "Heavy Attack"
    ],
    "空中攻击": [
        "空中攻击",
        "空中攻擊",
        "Mid-Air Attack"
    ],
    "闪避反击": [
        "闪避反击",
        "閃避反擊",
        "Dodge Counter"
    ],
    "共鸣技能": [
        "共鸣技能",
        "共鳴技能",
        "Resonance Skill"
    ],
    "共鸣解放": [
        "共鸣解放",
        "共鳴解放",
        "Resonance Liberation"
    ],
    "共鸣能量": [
        "共鸣能量",
        "共鳴能量",
        "Accumulated Energy"
    ],
    "共鸣回路": [
        "共鸣回路",
        "共鳴回路",
        "Forte Circuit"
    ],
    "变奏技能": [
        "变奏技能",
        "變奏技能",
        "Intro Skill"
    ],
    "延奏技能": [
        "延奏技能",
        "延奏技能",
        "Outro Skill"
    ],
    "协奏能量": [
        "协奏能量",
        "協奏能量",
        "Concerto Energy"
    ],
    "固有技能": [
        "固有技能",
        "固有技能",
        "Inherent Skill"
    ],
    "共鸣链": [
        "共鸣链",
        "共鳴鏈",
        "Resonance Chain"
    ],
    "合鸣": [
        "合鸣",
        "合鳴",
        "Sonata"
    ],
    "凝夜白霜": [
        "凝夜白霜",
        "凝夜白霜",
        "Freezing Frost"
    ],
    "熔山裂谷": [
        "熔山裂谷",
        "熔山裂谷",
        "Molten Rift"
    ],
    "彻空冥雷": [
        "彻空冥雷",
        "徹空冥雷",
        "Void Thunder"
    ],
    "啸谷长风": [
        "啸谷长风",
        "嘯谷長風",
        "Sierra Gale"
    ],
    "浮星祛暗": [
        "浮星祛暗",
        "浮星祛暗",
        "Celestial Light"
    ],
    "沉日劫明": [
        "沉日劫明",
        "沉日劫明",
        "Sun-sinking Eclipse"
    ],
    "隐世回光": [
        "隐世回光",
        "隱世回光",
        "Rejuvenating Glow"
    ],
    "轻云出月": [
        "轻云出月",
        "輕雲出月",
        "Moonlit Clouds"
    ],
    "不绝余音": [
        "不绝余音",
        "不絕餘音",
        "Lingering Tunes"
    ],
    "凌冽决断之心": [
        "凌冽决断之心",
        "凌冽決斷之心",
        "Frosty Resolve"
    ],
    "幽夜隐匿之帷": [
        "幽夜隐匿之帷",
        "幽夜隐匿之帷",
        "Midnight Veil"
    ],
    "此间永驻之光": [
        "此间永驻之光",
        "此間永駐之光",
        "Eternal Radiance"
    ],
    "无惧浪涛之勇": [
        "无惧浪涛之勇",
        "無懼浪濤之勇",
        "Tidebreaking Courage"
    ],
    "高天共奏之曲": [
        "高天共奏之曲",
        "高天共奏之曲",
        "Empyrean Anthem"
    ],
    "流云逝尽之空": [
        "流云逝尽之空",
        "流云逝盡之空",
        "Gusts of Welkin"
    ],
    "愿戴荣光之旅": [
        "愿戴荣光之旅",
        "願戴榮光之旅",
        "Windward Pilgrimage"
    ],
    "奔狼燎原之焰": [
        "奔狼燎原之焰",
        "奔狼燎原之焰",
        "Flaming Clawprint"
    ],
    "华胥研究院": [
        "华胥研究院",
        "華胥研究院",
        "Huaxu Academy"
    ],
    "先行公约": [
        "先行公约",
        "先行公約",
        "Pioneer Association"
    ],
    "残星会": [
        "残星会",
        "殘星會",
        "Fractsidus"
    ],
    "幽灵猎犬": [
        "幽灵猎犬",
        "幽靈獵犬",
        "Ghost Hounds"
    ],
    "呜呜物流": [
        "呜呜物流",
        "嗚嗚物流",
        "Lollo Logistics"
    ],
    "稷廷": [
        "稷廷",
        "稷廷",
        "Court of Savant"
    ],
    "莫塔里家族": [
        "莫塔里家族",
        "莫塔里家族",
        "Montelli Family"
    ],
    "翡萨烈家族": [
        "翡萨烈家族",
        "翡薩烈家族",
        "Fisalia Family"
    ],
    "愚人剧团": [
        "愚人剧团",
        "愚人劇團",
        "The Fool's Troupe"
    ],
    "隐海修会": [
        "隐海修会",
        "隱海修會",
        "Order of the Deep"
    ],
    "阿布": [
        "阿布",
        "阿布",
        "Abby"
    ]
}

# 初始化FastAPI应用
app = FastAPI(
    title="游戏图片标题生成服务",
    description="支持精准URL匹配，允许空上下文，空url_list返回空结果，支持并行处理",
    version="2.0"
)

# -------------------------- 输入输出模型 --------------------------
class InputRequest(BaseModel):
    """API输入模型：接收content和url_list"""
    content: str  # 文本内容
    url_list: List[str]  # 图片URL列表

class UrlProcessResult(BaseModel):
    """单个URL的处理结果模型"""
    image_content_description: Optional[str] = None # 图片描述
    generated_title: Optional[str] = None # 生成的标题
    generated_tags: Optional[List[str]] = None # 生成的标签

class OutputResponse(BaseModel):
    ret_code: int  # 0代表成功，1代表失败
    msg: str  # 错误信息，成功时为空字符串
    results: Dict[str, UrlProcessResult]  # 以URL为键的处理结果字典

# -------------------------- 工具函数 --------------------------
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

def save_to_json_file(data: List[Dict], filepath: str):
    """保存结果到JSON文件"""
    print(f"\n--- 正在将结果保存到JSON文件: {filepath} ---")
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        print(f"成功保存 {len(data)} 条记录到 {filepath}")
    except IOError as e:
        print(f"错误：无法写入文件 {filepath}。原因: {e}")
    except Exception as e:
        print(f"保存JSON时发生未知错误: {e}")

def smart_truncate(text, max_chars, boundary_chars="。\n"):
    """智能截断文本"""
    if len(text) <= max_chars: return text
    truncated = text[:max_chars]
    last_boundary_index = -1
    for char in boundary_chars:
        try:
            index = truncated.rindex(char)
            if index > last_boundary_index: last_boundary_index = index
        except ValueError: continue
    if last_boundary_index != -1: return truncated[:last_boundary_index + 1]
    else: return truncated

def purge_sentence(sentence: str) -> str:
    """净化句子，移除其中的图片链接"""
    return re.sub(r'https?://[^\s]+', '', sentence, flags=re.DOTALL).strip()

def index_sentences(text: str) -> List[Tuple[str, int, int]]:
    """将文档扁平化为“句子-位置”列表"""
    sentence_list = []
    final_pattern = re.compile(r'.*?[。！？\n\n](?=\s*[\S]|$)', re.DOTALL)
    for match in final_pattern.finditer(text):
        sentence = match.group(0).strip()
        if sentence:
            sentence_list.append((sentence, match.start(), match.end()))
    return sentence_list

def build_advanced_context(img_pos: int, indexed_sentences: List[Tuple[str, int, int]]) -> str:
    """构建上下文"""
    # 1. 定位中心句子索引
    center_idx, is_inside_sentence = -1, False
    for i, (_, s_pos, e_pos) in enumerate(indexed_sentences):
        if s_pos <= img_pos <= e_pos: center_idx, is_inside_sentence = i, True; break
        if s_pos > img_pos: center_idx, is_inside_sentence = i - 1, False; break
    if center_idx == -1: center_idx = len(indexed_sentences) - 1
    if not indexed_sentences: return ""

    # 2. 智能窗口扩展：收集高优先级句子的索引
    context_sentence_indices = set()
    start_idx = max(0, center_idx - CONTEXT_WINDOW_CONFIG["priority_sentences_before"])
    end_idx = min(len(indexed_sentences), center_idx + 1 + CONTEXT_WINDOW_CONFIG["priority_sentences_after"])
    context_sentence_indices.update(range(start_idx, end_idx))

    # 3. 动态填充：长度不足时按层扩展
    purged_text_from_priority = "".join([purge_sentence(indexed_sentences[i][0]) for i in sorted(context_sentence_indices)])
    lookback_candidates, lookahead_candidates = [], []

    lb_idx = start_idx - 1
    while len(purged_text_from_priority) < CONTEXT_WINDOW_CONFIG["target_context_chars"] and lb_idx >= 0:
        lookback_candidates.append(lb_idx)
        lb_idx -= CONTEXT_WINDOW_CONFIG["sentences_per_layer"]

    la_idx = end_idx
    while len(purged_text_from_priority) < CONTEXT_WINDOW_CONFIG["target_context_chars"] and la_idx < len(indexed_sentences):
        lookahead_candidates.append(la_idx)
        la_idx += CONTEXT_WINDOW_CONFIG["sentences_per_layer"]
    
    fill_queue = []
    max_fill_len = max(len(lookback_candidates), len(lookahead_candidates))
    for i in range(max_fill_len):
        if i < len(lookback_candidates): fill_queue.append(lookback_candidates[i])
        if i < len(lookahead_candidates): fill_queue.append(lookahead_candidates[i])

    # 执行填充
    for idx in fill_queue:
        if idx not in context_sentence_indices and 0 <= idx < len(indexed_sentences):
            context_sentence_indices.add(idx)
            current_all_purged_text = "".join([purge_sentence(indexed_sentences[i][0]) for i in sorted(list(context_sentence_indices))])
            if len(current_all_purged_text) >= CONTEXT_WINDOW_CONFIG["target_context_chars"]:
                break

    # 4. 最终组合与截断
    final_indices = sorted(list(context_sentence_indices))
    final_initial_context = "".join([purge_sentence(indexed_sentences[i][0]) for i in final_indices])
    final_initial_context = re.sub(r'\s+', ' ', final_initial_context).strip()

    if len(final_initial_context) > CONTEXT_WINDOW_CONFIG["max_context_chars"]:
        print(f"  -> 警告：上下文过长 {len(final_initial_context)} / {CONTEXT_WINDOW_CONFIG['max_context_chars']} 字符。将智能截断。")
        final_initial_context = smart_truncate(final_initial_context, CONTEXT_WINDOW_CONFIG["max_context_chars"])
        
    return final_initial_context

# -------------------------- 核心处理步骤 --------------------------
def step1_advanced_context_extraction(markdown_content: str, target_urls: List[str]) -> List[Dict]:
    """步骤一：提取上下文（精准URL匹配）"""
    print("\n--- 步骤一：基于精准URL匹配的上下文提取 ---")
    indexed_sentences = index_sentences(markdown_content)
    if not indexed_sentences:
        print("  -> 文档中未能索引到任何句子。")
        return [{"image_url": url, "initial_context": ""} for url in target_urls]
    
    print(f"  -> 文档预解析完成，共索引到 {len(indexed_sentences)} 个句子。")

    # 精准URL匹配，不限制格式
    image_matches = []
    for url in target_urls:
        escaped_url = re.escape(url)
        for match in re.finditer(escaped_url, markdown_content):
            image_matches.append((url, match.start()))
    
    image_tasks = []
    for url in target_urls:
        url_matches = [(pos) for (u, pos) in image_matches if u == url]
        
        if url_matches:
            img_pos = url_matches[0]
            print(f"\n  -> 处理图片: `{url.split('/')[-1][:30]}...` (位置: {img_pos})")
            
            final_initial_context = build_advanced_context(img_pos, indexed_sentences)
            image_tasks.append({"image_url": url, "initial_context": final_initial_context})
            print(f"  -> 上下文提取完成 (长度: {len(final_initial_context)} chars)...")
        else:
            print(f"\n  -> 图片 `{url.split('/')[-1][:30]}...` 未在文本中找到匹配")
            image_tasks.append({"image_url": url, "initial_context": ""})
            
    print(f"\n--- 步骤一完成，共处理 {len(image_tasks)} 张图片。 ---")
    return image_tasks

def process_single_image(url: str, initial_context: str) -> Tuple[str, UrlProcessResult]:
    """处理单张图片的函数，包含步骤2-4，用于并行执行"""
    current_result = UrlProcessResult()
    
    try:
        # 步骤二：图片理解
        print(f"\n--- 处理图片: {url} ---")
        image_desc = step2_image_understanding(url, initial_context)
        if not image_desc:
            current_result.image_content_description = ""
            return url, current_result
        
        current_result.image_content_description = image_desc

        # 步骤三：上下文筛选（允许空上下文）
        final_context = step3_context_filtering(url, image_desc, initial_context)

        # 步骤四：生成标题和标签
        final_title, final_tags = step4_title_generation(url, image_desc, final_context)
        if not final_title and not final_tags:
            current_result.generated_title = ""
            current_result.generated_tags = []
            return url, current_result

        # 单个URL处理成功
        current_result.generated_title = final_title
        current_result.generated_tags = final_tags
        return url, current_result
        
    except Exception as e:
        print(f"处理图片 {url} 时发生错误: {str(e)}")
        return url, current_result

def step2_image_understanding(img_url: str, initial_context: str) -> Optional[str]:
    """步骤二：图片内容理解"""
    print(f"  -> 步骤二：理解图片内容")
    img_b64 = get_image_base64(img_url)
    if not img_b64:
        return None

    prompt = f"""
        你是一位资深的游戏图像分析师。

        你的任务是：请仔细分析这张图片。下面提供了上下文内容，但**你的分析必须严格基于图片本身的视觉内容**。上下文仅供参考和信息补充，不要依赖它来推测图片内容。

        【上下文内容】
        {initial_context}

        【图片内容分析要求】
        - 请用一段话（约50-100字）描述这张图片的核心内容。
        - 如果图片中包含文字，请用ocr技术提取，不允许通过上下文编造。
        - 描述完内容后，可以对上下文中提到的相关信息进行思考，推测图片是对哪个上下文的描述。
        """
    print(f"  -> 正在调用AI理解图片: `{img_url.split('/')[-1][:30]}...`")
    content_description = call_ai_api(prompt, image_b64=img_b64)
    
    if content_description:
        print(f"  -> AI图片理解成功: {content_description[:50]}...")
    else:
        print("  -> AI图片理解失败。")
    return content_description

def step3_context_filtering(image_url: str, image_content_desc: str, initial_context: str) -> Optional[str]:
    """步骤三：筛选最终上下文（允许空上下文）"""
    print(f"  -> 步骤三：筛选最终上下文")
    if not image_content_desc:
        print("  -> 因图片理解失败，跳过上下文筛选。")
        return initial_context
    
    if not initial_context.strip():
        print("  -> 初始上下文为空，直接返回空上下文。")
        return ""

    prompt = f"""
        你是一台信息检索和文本匹配专家。

        【图片内容描述】
        {image_content_desc}

        【待筛选的原始文本】
        {initial_context}

        你的任务是：根据“图片内容描述”中描述的核心信息，在“待筛选的原始文本”中，**找出所有直接相关、最能佐证或解释该图片内容的原始句子或段落**。

        请严格遵守以下输出要求：
        1.  **只复制粘贴**原文中的句子，**不要做任何改写、解释或总结**。
        2.  如果文本中有多个部分都相关，请将它们找出来，组合在一起，并用一个换行符 `\\n` 分隔。
        3.  如果文本中没有任何相关内容，请只输出空“”。
        4.  相似度高的内容的前一句或者后一句也可以考虑纳入。
        """
    print("  -> 正在调用AI筛选上下文...")
    final_context = call_ai_api(prompt, image_b64=None, model_specific_params={"max_tokens": 250})

    if final_context and final_context != "无相关文本":
        print(f"  -> AI上下文筛选成功 (长度: {len(final_context)})")
        return final_context
    else:
        print("  -> AI未找到相关文本，将回退到初始上下文。")
        return initial_context

def step4_title_generation(img_url: str, image_content_desc: str, final_context: str) -> Tuple[Optional[str], Optional[List[str]]]:
    """步骤四：生成标题和标签"""
    print(f"  -> 步骤四：生成最终标题")
    img_b64 = get_image_base64(img_url)
    if not img_b64:
        return None, None

    prompt = f"""
        你是一位精通多语言、专业的游戏内容运营分析师。你的唯一任务是，根据用户提供的图片和其关联的文本上下文，为这张图片生成一个最精炼、最吸引人的标题和标签。
        
        【任务要求】
        - 请分析输入的这张图片，并结合精确上下文，为它生成一个最能代表两者核心信息的标题。
        - 根据精准上下文和图片ocr文字内容，提取标签，标签可以从标签实体词中提取。
        图片描述
        {image_content_desc}
        精确上下文：
        {final_context}

        实体词库：
        {entity_words}
        实体词结构化信息的含义为：(key为你需要输出的中文实体词库，value为可能出现的不同语言的实体词表达)

        你的决策和生成的标题必须遵循以下核心原则：

        1.  **深度理解**: 仔细阅读文本上下文，识别出其中的关键信息，例如但不限于：活动名称、上线/结束时间、核心角色、重要道具、限定的游戏玩法（如挑战、副本）、主要奖励等。同时，仔细分析图片内容，识别画面主体（是角色、道具、场景、UI界面还是概念艺术？）、氛围（是史诗、唯美、紧张还是神秘？）和传达的核心信息。

        2.  **标题生成策略**:
            *   **信息融合**: 以文本中的关键信息为主，与图片内容描述和推理进行融合,关键信息包括角色名、地点名、重要活动等。
            *   **强调核心卖点**: 如果图片展示了奖励道具，标题应突出奖励的丰厚。如果图片是壮观场景，标题应突出探索感。
            *   **风格匹配**: 根据图片和文本的整体氛围，选择合适的词汇。可以是史诗感（如“终焉的号角”）、唯美感（如“月下的低语”）、活泼感（如“双倍快乐大放送！”）或紧迫感（如“限时挑战开启！”）。

        3、 **实体词标签生成策略**:
            *  **精准提取**: 从文本和图片中提取与内容高度相关的实体词，确保标签能够准确反映图片和文本的核心内容。
            *  实体词必须从实体词库中提取，不能凭空编造。
            *  必须输出简体中文实体词

        4.  **输出格式约束**:
            *   **标题长度**: 严格控制在 **8 到 15 个汉字**之间。
            *   **内容**: 只输出一个标题和实体词库匹配的标签
            *   **禁止**: 不要添加任何解释、序号（如1. 2. 3.）、引号（“ ”）、标签（#）或任何其他格式符号。
            *   **兜底**: 如果图片或文本信息量极少，无法生成优质标题，请生成一个通用但符合图片的标题。
        输出格式为JSON，结构：
        {{
            "title": "生成的标题",
            "tags": ["简体中文标签1", "简体中文标签2", "..."]
        }}
        
        """
    print("  -> 正在调用AI生成最终标题...")
    final_title = call_ai_api(prompt, image_b64=img_b64)
    json_start = final_title.find("{")
    json_end = final_title.rfind("}") + 1
    if json_start == -1 or json_end <= json_start:
        print("GPT 输出中未找到有效的 JSON")
        return None, None

    try:
        result_json = json.loads(final_title[json_start:json_end])
    except json.JSONDecodeError:
        print("GPT 输出的 JSON 格式错误")
        return None, None

    if result_json and "title" in result_json and "tags" in result_json:
        title = result_json["title"].strip()
        tags = [tag.strip() for tag in result_json["tags"] if tag.strip()]
        print(f"  -> AI标题生成成功: {title}")
        print(f"  -> 标签: {tags}")
        return title, tags
    else:
        print("  -> AI标题生成失败。")
        return None, None

def call_ai_api(prompt: str, image_b64: Optional[str] = None, model_specific_params: Dict = None) -> Optional[str]:
    """AI API调用函数"""
    messages = [{"role": "system", "content": [{"type": "text", "text": prompt}]}]
    messages.append({"role": "user", "content": [{"type": "text", "text": "请基于输入和要求完成任务。"}]})
    
    if image_b64:
        messages[1]["content"].append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    
    try:
        client = AzureOpenAI(
            api_key=AZURE_API_KEY,
            azure_endpoint=AZURE_ENDPOINT,
            api_version=AZURE_API_VERSION
        )
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT,
            temperature=0,
            messages=messages,**(model_specific_params if model_specific_params else {})
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        print(f"  -> AI API调用失败: {e}")
        return None

# -------------------------- API接口 --------------------------
@app.post(
    "/generate-game-image-title",
    response_model=OutputResponse,
    description="输入content和图片URL列表，返回标题+标签，支持并行处理"
)
async def generate_game_image_title(request: InputRequest):
    """
    生成游戏图片标题和标签（并行版）
    - 支持任意格式的URL匹配
    - 允许空上下文
    - 空URL列表时返回空结果并设置ret_code为1
    - 步骤2-4使用多线程并行处理
    """
    # 处理空url_list情况，返回错误状态
    if not isinstance(request.url_list, list) or len(request.url_list) == 0:
        return {
            "ret_code": 1,
            "msg": "url_list为空",
            "results": {}
        }

    ret_code = 1  # 默认状态为失败，后续根据处理结果更新
    msg = ""  # 错误信息，默认为空
    results: Dict[str, UrlProcessResult] = {}  # 初始化输出结果字典
    
    # 步骤一：提取上下文（仍需串行处理，因为需要分析整个文本）
    initial_tasks = step1_advanced_context_extraction(
        markdown_content=request.content,
        target_urls=request.url_list
    )
    initial_context_map = {task["image_url"]: task["initial_context"] for task in initial_tasks}

    # 步骤2-4：并行处理所有图片
    print("\n--- 开始并行处理图片 ---")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交所有任务
        futures = {
            executor.submit(process_single_image, url, initial_context_map.get(url, "")): url
            for url in request.url_list
        }
        
        # 收集结果
        for future in as_completed(futures):
            url, result = future.result()
            results[url] = result

    print("\n--- 所有图片处理完成 ---")

    # 检查是否所有URL都处理成功
    all_success = all(
        result.generated_title is not None and result.generated_title 
        for result in results.values()
    )
    
    if all_success:
        ret_code = 0
        msg = "success"
    else:
        # 统计失败数量
        failed_count = sum(
            1 for result in results.values() 
            if not result.generated_title or not result.generated_tags
        )
        msg = f"部分图片处理失败，共{failed_count}张"

    # 本地备份结果（保留完整信息用于调试）
    backup_data = [
        {
            "image_url": url,
            "image_content_description": result.image_content_description,
            "generated_title": result.generated_title,
            "generated_tags": result.generated_tags,
            "process_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        for url, result in results.items()
    ]
    save_to_json_file(backup_data, OUTPUT_JSON_FILE)

    # 返回响应
    return {
        "ret_code": ret_code,
        "msg": msg,
        "results": results
    }

# -------------------------- 启动服务 --------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001, reload=False)
