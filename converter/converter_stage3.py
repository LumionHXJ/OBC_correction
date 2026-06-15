import json
import os
import sys
from collections import Counter, defaultdict

import pandas as pd
from tqdm import tqdm

# Add project root to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from converter.base_converter import BaseGuoxueUidConverter
from utils.token_coverage import TokenCoverageCalculator


class ReverseLookupConverter(BaseGuoxueUidConverter):
    """
    基于反向查找的转换器（阶段3）

    核心思路：
    - 对每个UID，找出包含该UID的所有共同拓片
    - 在这些拓片的释文中查找未编码的token
    - 对未编码的token进行投票
    - 根据投票和coverage计算确定新映射
    """

    def __init__(self, guoxue_csv_path, label_proc_path, vocab_path, mapping_path):
        super().__init__(guoxue_csv_path, label_proc_path, vocab_path, mapping_path)
        self.coverage_calculator = None
        self.token_votes = defaultdict(Counter)  # uid -> {token: votes}
        self.new_mapping = {}
        self.reverse_lookup_details = {}

    def load_all(self):
        """加载所有数据，包括覆盖率计算器"""
        super().load_all()

        # 初始化覆盖率计算器
        self.coverage_calculator = TokenCoverageCalculator(
            transcription_path=self.guoxue_csv_path,
            vocab_path=self.vocab_path
        )

        print(f"共同拓片数: {len(self.coverage_calculator.shared_position_codes)}")
        print(f"UID总数: {len(self.coverage_calculator.uid_to_variant_positions)}")

    def perform_reverse_lookup(self):
        """执行反向查找的主方法（单次）"""
        print("\n" + "=" * 80)
        print("反向查找：从UID到Token的反向推理（单次）")
        print("=" * 80)

        for uid in tqdm(
            sorted(self.coverage_calculator.uid_to_variant_positions.keys()),
            desc="处理UID",
            ncols=80
        ):
            self._process_single_uid(uid)

        self._determine_new_mappings()
        return self.new_mapping

    def perform_reverse_lookup_iterative(self, max_iterations=100):
        """
        执行迭代反向查找，直到没有新映射被发现

        Args:
        - max_iterations: 最大迭代次数
        """
        print("\n" + "=" * 80)
        print("阶段3：迭代反向查找（从UID到Token的反向推理）")
        print("=" * 80)

        self.new_mapping = {}
        self.reverse_lookup_details = {}
        self.iteration_history = []

        print(f"初始已知映射数: {len(self.known_mapping)}")

        iteration = 0
        total_new_mappings = 0

        while iteration < max_iterations:
            iteration += 1
            print(f"\n--- 第 {iteration} 轮迭代 ---")

            # 清空投票，重新计算
            self.token_votes.clear()

            # 执行单次反向查找
            for uid in tqdm(
                sorted(self.coverage_calculator.uid_to_variant_positions.keys()),
                desc=f"第{iteration}轮处理UID",
                ncols=80
            ):
                self._process_single_uid(uid)

            # 确定本轮新映射
            iteration_new_mappings = self._determine_new_mappings_iteration()

            if not iteration_new_mappings:
                print(f"第 {iteration} 轮未发现新映射，迭代终止")
                break

            # 记录本轮迭代结果
            self.iteration_history.append({
                'iteration': iteration,
                'new_count': len(iteration_new_mappings),
                'new_mappings': iteration_new_mappings,
            })

            # 更新总结果
            for token, uid in iteration_new_mappings.items():
                if token not in self.new_mapping:
                    self.new_mapping[token] = uid
                    print(f"  新映射: {token} -> {uid}")

            # 将新映射合并到已知映射中，用于下一轮迭代
            self.known_mapping.update(iteration_new_mappings)
            total_new_mappings += len(iteration_new_mappings)

            print(f"第 {iteration} 轮发现 {len(iteration_new_mappings)} 个新映射，累计: {total_new_mappings}")

        print(f"\n迭代完成，共 {iteration} 轮")
        print(f"共发现 {len(self.new_mapping)} 个新映射")
        return self.new_mapping

    def _determine_new_mappings_iteration(self):
        """
        根据投票结果和coverage（第1轮确定新映射，返回本轮新映射）

        Returns:
        - 新映射的字典
        """
        print(f"\n计算coverage并确定新映射...")

        iteration_new_mappings = {}

        for uid in tqdm(sorted(self.token_votes.keys()), desc="计算coverage", ncols=80):
            votes = self.token_votes[uid]

            if not votes:
                continue

            top_token, top_votes = votes.most_common(1)[0]

            # 如果这个token已经被映射了，跳过
            if top_token in self.known_mapping:
                continue

            # 计算coverage
            try:
                coverage_result = self.coverage_calculator.calculate_coverage(
                    top_token, uid
                )
                coverage = coverage_result['coverage']
            except (ValueError, KeyError):
                coverage = 0

            # 计算vote_ratio
            vote_ratio = top_votes / sum(votes.values()) if votes else 0

            # 只接受coverage > 0, votes >= 2, vote_ratio > 0.5的映射
            if coverage > 0 and top_votes >= 2 and vote_ratio > 0.5:
                iteration_new_mappings[top_token] = uid
                self.reverse_lookup_details[top_token] = {
                    'uid': uid,
                    'votes': top_votes,
                    'coverage': coverage,
                    'mirror_count': coverage_result.get('mirror_count', 0),
                    'transcription_count': coverage_result.get('transcription_count', 0),
                    'overlap_count': coverage_result.get('overlap_count', 0),
                    'mirror_positions': coverage_result.get('mirror_positions', []),
                    'transcription_positions': coverage_result.get('transcription_positions', []),
                    'overlap_positions': coverage_result.get('overlap_positions', []),
                    'total_votes': sum(votes.values()),
                    'vote_ratio': top_votes / sum(votes.values()) if votes else 0,
                    'all_candidates': [
                        {'token': token, 'votes': count}
                        for token, count in votes.most_common()
                    ]
                }

        print(f"本轮发现 {len(iteration_new_mappings)} 个新映射 (coverage > 0, votes >= 2, vote_ratio > 0.5)")
        return iteration_new_mappings

    def _process_single_uid(self, uid):
        """
        处理单个UID的反向查找

        Args:
        - uid: 镜原UID
        """
        # 1. 获取该UID的所有出现位置
        variant_positions = self.coverage_calculator.uid_to_variant_positions[uid]

        # 2. 过滤出与国学大师共同的位置
        shared_positions = [
            pos for pos in variant_positions
            if pos in self.coverage_calculator.shared_position_codes
        ]

        if not shared_positions:
            return

        # 3. 对每个共享位置，获取该拓片的国学大师释文
        for position in shared_positions:
            self._process_rubbing_for_uid(uid, position)

    def _process_rubbing_for_uid(self, uid, position):
        """
        处理单个拓片的反向查找

        Args:
        - uid: 镜原UID
        - position: 位置代码（如"H1", "H5"等）
        """
        # 1. 获取该拓片的分词后的句子
        sentences = self.get_guoxue_sentences(position)

        if not sentences:
            return

        # 2. 扁平化所有token
        all_tokens = [token for sent in sentences for token in sent]

        if not all_tokens:
            return

        # 3. 对释文进行编码（使用二阶段映射结果）
        encoded_uids = set()
        for token in all_tokens:
            if token in self.known_mapping:
                encoded_uids.add(self.known_mapping[token])

        # 4. 检查当前UID是否存在于编码结果中
        if uid in encoded_uids:
            return

        # 5. 找出未编码的token
        unmapped_tokens = [
            token for token in all_tokens
            if token not in self.known_mapping
        ]

        if not unmapped_tokens:
            return

        # 6. 只有当恰好只有一个未知token时才投票
        unique_unmapped_tokens = set(unmapped_tokens)
        if len(unique_unmapped_tokens) == 1:
            for token in unique_unmapped_tokens:
                self.token_votes[uid][token] += 1

    def _determine_new_mappings(self):
        """根据投票结果和coverage计算确定新映射"""
        print("\n计算coverage并确定新映射...")

        for uid in tqdm(sorted(self.token_votes.keys()), desc="计算coverage", ncols=80):
            votes = self.token_votes[uid]

            if not votes:
                continue

            top_token, top_votes = votes.most_common(1)[0]

            # 计算coverage
            try:
                coverage_result = self.coverage_calculator.calculate_coverage(
                    top_token, uid
                )
                coverage = coverage_result['coverage']
            except (ValueError, KeyError):
                coverage = 0

            # 计算vote_ratio
            vote_ratio = top_votes / sum(votes.values()) if votes else 0

            # 只接受coverage > 0, votes >= 2, vote_ratio > 0.5的映射
            if coverage > 0 and top_votes >= 2 and vote_ratio > 0.5:
                self.new_mapping[top_token] = uid
                self.reverse_lookup_details[top_token] = {
                    'uid': uid,
                    'votes': top_votes,
                    'coverage': coverage,
                    'mirror_count': coverage_result.get('mirror_count', 0),
                    'transcription_count': coverage_result.get('transcription_count', 0),
                    'overlap_count': coverage_result.get('overlap_count', 0),
                    'mirror_positions': coverage_result.get('mirror_positions', []),
                    'transcription_positions': coverage_result.get('transcription_positions', []),
                    'overlap_positions': coverage_result.get('overlap_positions', []),
                    'total_votes': sum(votes.values()),
                    'vote_ratio': top_votes / sum(votes.values()) if votes else 0,
                    'all_candidates': [
                        {'token': token, 'votes': count}
                        for token, count in votes.most_common()
                    ]
                }

        print(f"发现 {len(self.new_mapping)} 个新映射 (coverage > 0, votes >= 2, vote_ratio > 0.5)")

    def save_reverse_lookup_details(self, output_path):
        """
        保存第三阶段详情到JSON文件

        Args:
        - output_path: 输出文件路径
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.reverse_lookup_details, f, ensure_ascii=False, indent=2)
        print(f"详情已保存到: {output_path}")

    def save_reverse_lookup_csv(self, output_path):
        """
        保存第三阶段结果到CSV文件

        Args:
        - output_path: 输出文件路径
        """
        data = []
        for token, details in self.reverse_lookup_details.items():
            row = {
                'token': token,
                'uid': details['uid'],
                'votes': details['votes'],
                'coverage': details['coverage'],
                'mirror_count': details['mirror_count'],
                'transcription_count': details['transcription_count'],
                'overlap_count': details['overlap_count'],
                'vote_ratio': details['vote_ratio'],
                'total_votes': details['total_votes']
            }
            data.append(row)

        df = pd.DataFrame(data)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"CSV已保存到: {output_path}")


def main():
    """主函数"""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    guoxue_dir = os.path.join(base_dir, "data", "国学大师")

    # 输入文件
    guoxue_csv = os.path.join(guoxue_dir, "国学大师释文（过滤）.csv")
    label_proc = os.path.join(base_dir, "data", "label_proc.json")
    vocab_file = os.path.join(guoxue_dir, "国学大师词典.json")
    stage2_mapping_file = os.path.join(guoxue_dir, "国学大师第二阶段映射结果.json")

    # 输出文件
    output_mapping_file = os.path.join(guoxue_dir, "国学大师第三阶段映射结果.json")
    output_detail_file = os.path.join(guoxue_dir, "国学大师第三阶段详情.json")
    output_csv_file = os.path.join(guoxue_dir, "国学大师第三阶段结果.csv")
    output_merged_file = os.path.join(guoxue_dir, "国学大师第三阶段映射结果.json")

    print("=" * 80)
    print("阶段3：反向查找转换器")
    print("=" * 80)

    # 创建转换器实例
    converter = ReverseLookupConverter(
        guoxue_csv,
        label_proc,
        vocab_file,
        stage2_mapping_file
    )

    # 加载数据
    converter.load_all()

    # 执行反向查找（迭代版本）
    new_mapping = converter.perform_reverse_lookup_iterative(max_iterations=100)

    # 保存结果
    print("\n保存结果...")
    converter.save_mapping(output_mapping_file)
    converter.save_reverse_lookup_details(output_detail_file)
    converter.save_reverse_lookup_csv(output_csv_file)

    print(f"\n完成！新增映射: {len(new_mapping)}")


if __name__ == "__main__":
    main()
