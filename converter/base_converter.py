import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.label_reader import LabelReader
from utils.tokenizer import CustomTokenizer


class BaseGuoxueUidConverter:
    def __init__(self, guoxue_csv_path, label_proc_path, vocab_path, mapping_path):
        self.guoxue_csv_path = guoxue_csv_path
        self.label_proc_path = label_proc_path
        self.vocab_path = vocab_path
        self.mapping_path = mapping_path

        self.guoxue_data = {}
        self.label_reader = None
        self.tokenizer = None
        self.known_mapping = {}
        self.new_mapping = {}

    def load_all(self):
        print("=" * 80)
        print("加载数据中...")
        print("=" * 80)

        self._load_guoxue_csv()
        self._load_label_reader()
        self._load_tokenizer()
        self._load_known_mapping()

        print("\n数据加载完成!\n")

    def _load_guoxue_csv(self):
        print(f"  加载国学大师释文: {self.guoxue_csv_path}")
        df = pd.read_csv(self.guoxue_csv_path, encoding='utf-8')
        print(f"    CSV总行数: {len(df)}")
        print(f"    列名: {df.columns.tolist()}")
        for _, row in df.iterrows():
            source = str(row['来源'])
            number = str(row['编号'])
            rub_name = source + number
            if rub_name not in self.guoxue_data:
                self.guoxue_data[rub_name] = []
            self.guoxue_data[rub_name].append(str(row['释文']))
        print(f"    共加载 {len(self.guoxue_data)} 个拓片")
        print(f"    前10个拓片名称: {list(self.guoxue_data.keys())[:10]}")

    def _load_label_reader(self):
        print(f"  加载镜原label数据: {self.label_proc_path}")
        self.label_reader = LabelReader(self.label_proc_path)
        identifiers = self.label_reader.get_all_identifiers()
        print(f"    共加载 {len(identifiers)} 个拓片")

    def _load_tokenizer(self):
        print(f"  加载分词器: {self.vocab_path}")
        self.tokenizer = CustomTokenizer(self.vocab_path)
        print(f"    词典大小: {len(self.tokenizer.vocab)}")

    def _load_known_mapping(self):
        print(f"  加载已知映射规则: {self.mapping_path}")
        with open(self.mapping_path, 'r', encoding='utf-8') as f:
            self.known_mapping = json.load(f)
        print(f"    已知映射数量: {len(self.known_mapping)}")

    def get_guoxue_sentences(self, rub_name):
        sentences = self.guoxue_data.get(rub_name, [])
        tokenized = []
        for sentence in sentences:
            tokens, _ = self.tokenizer.tokenize_and_filter(sentence)
            if tokens:
                tokenized.append(tokens)
        return tokenized

    def get_guoxue_tokens_by_rubbing(self, rub_name):
        return [token for sent in self.get_guoxue_sentences(rub_name) for token in sent]

    def get_label_sentences(self, rub_name):
        return self.label_reader.get_all_group_sentences(rub_name)

    def get_all_label_sentences(self, rub_name):
        return self.label_reader.get_all_group_sentences(rub_name)

    def get_all_label_uids_by_rubbing(self, rub_name):
        return [uid for sent in self.get_all_label_sentences(rub_name) for uid in sent]

    def save_mapping(self, output_path):
        final_mapping = {**self.known_mapping, **self.new_mapping}
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_mapping, f, ensure_ascii=False, indent=2)
        print(f"\n映射结果已保存到: {output_path}")
        print(f"总映射数: {len(final_mapping)} (新增: {len(self.new_mapping)})")
