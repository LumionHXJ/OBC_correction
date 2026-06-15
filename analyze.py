import json
import os

# 定义文件路径
label_file = "/data/huxingjian/workspace/sam2/data/OBIMD_raw_hj/label.json"

# 初始化统计字典
seatfont_counts = {}
mark_counts = {}
null_label = 0

# 检查文件是否存在
if not os.path.exists(label_file):
    print(f"文件不存在: {label_file}")
else:
    # 读取并解析JSON文件
    with open(label_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 遍历数据
    for item in data:
        if "RecordUtilSentenceGroupVoList" in item:
            for group in item["RecordUtilSentenceGroupVoList"]:
                if "RecordUtilOracleCharVoList" in group:
                    for oracle_char in group["RecordUtilOracleCharVoList"]:
                        # 统计 SeatFont
                        seatfont = oracle_char.get("SeatFont")
                        if seatfont is not None:
                            seatfont_counts[seatfont] = seatfont_counts.get(seatfont, 0) + 1
                        
                        # 统计 Mark
                        mark = oracle_char.get("Mark")
                        if mark is not None:
                            mark_counts[mark] = mark_counts.get(mark, 0) + 1
                        
                        if oracle_char.get("Label", None) is None:
                            null_label += 1
    
    # 输出结果
    print("SeatFont 取值分布:")
    for value, count in sorted(seatfont_counts.items()):
        print(f"  {value}: {count}")
    
    print("\nMark 取值分布:")
    for value, count in sorted(mark_counts.items()):
        print(f"  {value}: {count}")

    print(f"无字头数量：{null_label}")