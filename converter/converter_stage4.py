import json
import os
import sys
from collections import defaultdict, Counter
from tqdm import tqdm
from utils.utils import breakdown_obc_token


class FinalStageConverter:
    def __init__(self, vocab_path, mapping_path, output_path):
        self.vocab_path = vocab_path
        self.mapping_path = mapping_path
        self.output_path = output_path

        self.vocab = []
        self.mapping = {}
        self.reverse_mapping = {}  # uid -> tokens
        self.breakdown_cache = {}  # token -> breakdown parts
        self.part_to_uids = defaultdict(set)  # breakdown part -> set of uids

    def load_all(self):
        print("=" * 80)
        print("加载数据中...")
        print("=" * 80)

        self._load_vocab()
        self._load_mapping()
        self._build_breakdown_cache()

        print(f"\n数据加载完成!")
        print(f"  词典大小: {len(self.vocab)}")
        print(f"  已映射 token 数: {len(self.mapping)}")
        print(f"  待处理 token 数: {len(self.vocab) - len(self.mapping)}")
        print(f"  breakdown 缓存数: {len(self.breakdown_cache)}")
        print()

    def _load_vocab(self):
        print(f"  加载词典: {self.vocab_path}")
        with open(self.vocab_path, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        print(f"    词典大小: {len(self.vocab)}")

    def _load_mapping(self):
        print(f"  加载映射: {self.mapping_path}")
        with open(self.mapping_path, 'r', encoding='utf-8') as f:
            self.mapping = json.load(f)
        print(f"    映射数量: {len(self.mapping)}")

        # 构建反向映射
        self.reverse_mapping = defaultdict(list)
        for token, uid in self.mapping.items():
            self.reverse_mapping[uid].append(token)

    def _build_breakdown_cache(self):
        """为所有已映射的 token 构建 breakdown 缓存"""
        print("  构建 breakdown 缓存...")
        for token in tqdm(self.mapping.keys(), desc="缓存 breakdown", ncols=80):
            parts = breakdown_obc_token(token)
            self.breakdown_cache[token] = parts
            # 记录每个 breakdown part 对应的 uid
            for part in parts:
                self.part_to_uids[part].add(self.mapping[token])

        print(f"    breakdown 缓存数: {len(self.breakdown_cache)}")

    def _add_new_mapping(self, token, uid, source_info):
        """添加新的映射并更新缓存"""
        self.mapping[token] = uid
        self.reverse_mapping[uid].append(token)

        # 更新 breakdown 缓存
        parts = breakdown_obc_token(token)
        self.breakdown_cache[token] = parts
        for part in parts:
            self.part_to_uids[part].add(uid)

        return f"{token} -> {uid} (来源: {source_info})"

    def resolve_unmapped_tokens(self, max_rounds=10):
        """
        多轮迭代解析未映射的 token

        Args:
            max_rounds: 最大迭代轮数
        """
        print("=" * 80)
        print("Stage 4: 基于 breakdown 推理未映射 token")
        print("=" * 80)

        total_new_mappings = 0

        for round_num in range(1, max_rounds + 1):
            print(f"\n--- 第 {round_num} 轮 ---")

            unmapped_tokens = [token for token in self.vocab if token not in self.mapping]
            if not unmapped_tokens:
                print("  所有 token 已完成映射!")
                break

            new_mappings = []
            round_new_count = 0

            for token in tqdm(unmapped_tokens, desc=f"第{round_num}轮处理", ncols=80):
                parts = breakdown_obc_token(token)

                # 对每个 breakdown 部分，查找可能的 UID
                possible_uids_per_part = []

                for part in parts:
                    if part in self.part_to_uids:
                        uids = self.part_to_uids[part]
                        possible_uids_per_part.append(list(uids))

                # 如果有多个部分都映射到同一个 UID，则这是一个强信号
                if not possible_uids_per_part:
                    continue

                # 统计每个 UID 的出现次数
                uid_counter = Counter()
                for uids in possible_uids_per_part:
                    for uid in uids:
                        uid_counter[uid] += 1

                # 找出出现次数最多的 UID
                max_count = uid_counter.most_common(1)[0][1]
                top_uids = [uid for uid, count in uid_counter.items() if count == max_count]

                # 如果有唯一的最佳 UID，并且至少有一个部分匹配
                if len(top_uids) == 1 and max_count > 0:
                    top_uid = top_uids[0]

                    # 检查这个 UID 在多少个 breakdown 部分中出现
                    matching_parts = [p for p in parts if top_uid in self.part_to_uids[p]]
                    match_ratio = len(matching_parts) / len(parts) if parts else 0

                    # 只在匹配度较高时才接受
                    if match_ratio >= 0.5:
                        source_info = f"breakdown匹配度={match_ratio:.2f}, 匹配部分={len(matching_parts)}/{len(parts)}"
                        result = self._add_new_mapping(token, top_uid, source_info)
                        new_mappings.append(result)
                        round_new_count += 1

            print(f"  本轮新增映射: {round_new_count}")

            # 显示新增映射详情
            if new_mappings:
                print("  新增映射详情:")
                for mapping in new_mappings[:20]:  # 只显示前20个
                    print(f"    {mapping}")
                if len(new_mappings) > 20:
                    print(f"    ... 还有 {len(new_mappings) - 20} 个映射")

            total_new_mappings += round_new_count

            if round_new_count == 0:
                print("  本轮无新增映射，停止迭代")
                break

        print(f"\n总计新增映射: {total_new_mappings}")
        return total_new_mappings

    def save_mapping(self):
        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(self.mapping, f, ensure_ascii=False, indent=2)
        print(f"\n映射结果已保存到: {self.output_path}")
        print(f"总映射数: {len(self.mapping)}")

    def analyze_unmapped(self):
        """分析剩余未映射的 token"""
        unmapped_tokens = [token for token in self.vocab if token not in self.mapping]

        print("\n" + "=" * 80)
        print("未映射 token 分析")
        print("=" * 80)
        print(f"剩余未映射 token 数: {len(unmapped_tokens)}")

        # 统计 breakdown 情况
        breakdown_stats = defaultdict(int)
        for token in unmapped_tokens:
            parts = breakdown_obc_token(token)
            breakdown_stats[len(parts)] += 1

        print("\nBreakdown 长度分布:")
        for length, count in sorted(breakdown_stats.items()):
            print(f"  长度 {length}: {count} 个")

        # 展示一些未映射的 token 示例
        print("\n未映射 token 示例 (前20个):")
        for token in unmapped_tokens[:20]:
            parts = breakdown_obc_token(token)
            print(f"  {token} -> {parts}")

    def get_high_confidence_candidates(self, min_match_ratio=0.3):
        """
        获取高置信度候选映射（但不实际添加）

        用于人工审查
        """
        unmapped_tokens = [token for token in self.vocab if token not in self.mapping]
        candidates = []

        for token in unmapped_tokens:
            parts = breakdown_obc_token(token)

            uid_counter = Counter()
            for part in parts:
                if part in self.part_to_uids:
                    for uid in self.part_to_uids[part]:
                        uid_counter[uid] += 1

            if not uid_counter:
                continue

            for uid, count in uid_counter.items():
                match_ratio = count / len(parts) if parts else 0
                if match_ratio >= min_match_ratio:
                    candidates.append({
                        'token': token,
                        'uid': uid,
                        'match_ratio': match_ratio,
                        'match_count': count,
                        'total_parts': len(parts),
                        'parts': parts
                    })

        # 按匹配度排序
        candidates.sort(key=lambda x: x['match_ratio'], reverse=True)
        return candidates

    def save_candidates(self, candidates_path, min_match_ratio=0.3):
        """保存高置信度候选映射供人工审查"""
        candidates = self.get_high_confidence_candidates(min_match_ratio)

        with open(candidates_path, 'w', encoding='utf-8') as f:
            json.dump(candidates, f, ensure_ascii=False, indent=2)

        print(f"\n候选映射已保存到: {candidates_path}")
        print(f"候选数量: {len(candidates)}")

        return candidates


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    guoxue_dir = os.path.join(base_dir, "data", "国学大师")

    vocab_path = os.path.join(guoxue_dir, "国学大师词典.json")
    # 使用第三阶段、第二阶段或第一阶段的输出作为输入
    mapping_input_path = os.path.join(guoxue_dir, "国学大师第三阶段映射结果.json")
    output_path = os.path.join(guoxue_dir, "国学大师第四阶段映射结果.json")
    candidates_path = os.path.join(guoxue_dir, "国学大师第四阶段候选.json")

    print(f"输入映射: {mapping_input_path}")

    converter = FinalStageConverter(vocab_path, mapping_input_path, output_path)
    converter.load_all()

    # 执行推理
    converter.resolve_unmapped_tokens(max_rounds=10)

    # 分析未映射的 token
    converter.analyze_unmapped()

    # 保存候选映射供人工审查
    converter.save_candidates(candidates_path, min_match_ratio=0.3)

    # 保存最终映射
    converter.save_mapping()


if __name__ == "__main__":
    main()
