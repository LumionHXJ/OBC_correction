import json
import os
from collections import Counter

class LabelReader:
    def __init__(self, label_file_path):
        self.label_file_path = label_file_path
        self.labels = {}
        self._load_labels()
    
    def _load_labels(self):
        with open(self.label_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for item in data:
            self.labels[item['RubbingName']] = item
    
    def get_label(self, identifier):
        return self.labels.get(identifier)
    
    def _build_sentences(self, groups, group_category=None):
        sentences = []
        for group in groups:
            if group_category:
                cat = group.get('GroupCategory', '')
                if group_category not in cat:
                    continue
            chars = sorted(
                group.get('RecordUtilOracleCharVoList', []),
                key=lambda x: x.get('OrderNumber', 0)
            )
            sentence = []
            for char in chars:
                label = char.get('Label') or char.get('SubLabel')
                if label:
                    sentence.append(label)
            if sentence:
                sentences.append(sentence)
        return sentences

    def get_sentences(self, identifier, group_category=None):
        item = self.get_label(identifier)
        if not item:
            return []

        groups = item.get('RecordUtilSentenceGroupVoList', [])
        return self._build_sentences(groups, group_category=group_category)

    def get_all_group_sentences(self, identifier):
        item = self.get_label(identifier)
        if not item:
            return []

        groups = item.get('RecordUtilSentenceGroupVoList', [])
        return self._build_sentences(groups)
    
    def get_all_identifiers(self):
        """获取所有可用的标识符"""
        return list(self.labels.keys())
    
    def get_all_chars(self):
        """获取数据集中出现的所有字符"""
        all_chars = Counter()
        
        # 遍历所有标识符
        for identifier in self.labels:
            # 获取该标识符的句子
            sentences = self.get_sentences(identifier)
            # 从句子中提取字符
            for sentence in sentences:
                for char in sentence:
                    all_chars[char] += 1
        
        return all_chars


# 示例用法
if __name__ == "__main__":
    label_reader = LabelReader('/data/huxingjian/workspace/sam2/data/OBIMD_raw_hj/label.json')
    
    # 示例1: 获取 h00002 的标注信息
    print("=== h00002 标注信息 ===")
    label_info = label_reader.get_label('H2')
    if label_info:
        print(f"Facsimile: {label_info.get('Facsimile')}")
        print(f"Rubbing: {label_info.get('Rubbing')}")
        print(f"RubbingName: {label_info.get('RubbingName')}")
        print(f"Sentence groups: {len(label_info.get('RecordUtilSentenceGroupVoList', []))}")
    
    print("\n=== h00007 句子列表 ===")
    sentences = label_reader.get_sentences('H7')
    for i, sentence in enumerate(sentences):
        print(f"Sentence {i+1}: {sentence}")
    
    # # 示例3: 获取所有标识符
    # print("\n=== 所有标识符 ===")
    # identifiers = label_reader.get_all_identifiers()
    # print(identifiers[:10])  # 只显示前10个
    
    # # 示例4: 获取所有出现的字符
    # print("\n=== 所有出现的字符 ===")
    # all_chars = label_reader.get_all_chars()
    # print(f"总字符类别: {len(all_chars)}， 总字符数: {sum(all_chars.values())}")