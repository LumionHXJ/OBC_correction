import json
import os
from collections import Counter, defaultdict

import pandas as pd

from converter.base_converter import BaseGuoxueUidConverter
from utils.token_coverage import TokenCoverageCalculator


class GuoxueUidSecondStageConverter(BaseGuoxueUidConverter):
    def __init__(self, guoxue_csv_path, label_proc_path, vocab_path, mapping_path):
        super().__init__(guoxue_csv_path, label_proc_path, vocab_path, mapping_path)
        self.cooccurrence = defaultdict(Counter)
        self.token_rubbing_counts = Counter()

    def second_stage_cooccurrence(self):
        """Legacy method: use second_stage_flatten_matching() instead"""
        return self.second_stage_flatten_matching()

    def second_stage_flatten_matching(self):
        """执行一次flatten匹配，返回新发现的映射"""
        new_mapping = {}
        matching_details = {}

        common_rubs = set(self.guoxue_data.keys()) & set(self.label_reader.get_all_identifiers())

        for rub_name in sorted(common_rubs):
            all_tokens = self.get_guoxue_tokens_by_rubbing(rub_name)
            all_uids = self.get_all_label_uids_by_rubbing(rub_name)

            if not all_tokens or not all_uids:
                continue

            # 移除已有映射 token 对应的 UID
            matched_uids_in_rubbing = set()
            removed_mapping_tokens = []
            for token in all_tokens:
                if token in self.known_mapping:
                    matched_uids_in_rubbing.add(self.known_mapping[token])
                    removed_mapping_tokens.append(token)
            remaining_uids = [uid for uid in all_uids if uid not in matched_uids_in_rubbing]

            # 剩余未映射的 token
            remaining_tokens = [t for t in all_tokens if t not in self.known_mapping]

            # 如果只剩一对一，则建立映射
            if len(remaining_tokens) == 1 and len(remaining_uids) == 1:
                token = remaining_tokens[0]
                uid = remaining_uids[0]
                new_mapping[token] = uid
                matching_details[token] = {
                    'uid': uid,
                    'rubbing_name': rub_name,
                    'removed_mappings': removed_mapping_tokens,
                    'all_tokens': all_tokens,
                    'all_uids': all_uids,
                }

        return new_mapping, matching_details

    def second_stage_iterative(self, max_iterations=100):
        """迭代直到没有新字符加入"""
        print("\n" + "=" * 80)
        print("第二阶段：基于 Flatten 匹配（迭代直到收敛）")
        print("=" * 80)

        self.new_mapping = {}
        self.flatten_matching_details = {}
        self.iteration_history = []

        common_rubs = set(self.guoxue_data.keys()) & set(self.label_reader.get_all_identifiers())
        print(f"共同拓片数量: {len(common_rubs)}")
        print(f"初始已知映射数: {len(self.known_mapping)}")

        iteration = 0
        total_new_mappings = 0

        while iteration < max_iterations:
            iteration += 1
            print(f"\n--- 第 {iteration} 轮迭代 ---")

            new_mappings, matching_details = self.second_stage_flatten_matching()

            if not new_mappings:
                print(f"第 {iteration} 轮未发现新映射，迭代终止")
                break

            # 记录本轮迭代结果
            self.iteration_history.append({
                'iteration': iteration,
                'new_count': len(new_mappings),
                'new_mappings': new_mappings,
            })

            # 更新总结果
            for token, uid in new_mappings.items():
                if token not in self.new_mapping:
                    self.flatten_matching_details[token] = matching_details[token]
                    self.new_mapping[token] = uid
                    print(f"  新映射: {token} -> {uid} (来源: {matching_details[token]['rubbing_name']})")

            # 将新映射合并到已知映射中，用于下一轮迭代
            self.known_mapping.update(new_mappings)
            total_new_mappings += len(new_mappings)

            print(f"第 {iteration} 轮发现 {len(new_mappings)} 个新映射，累计: {total_new_mappings}")

        print(f"\n第二阶段迭代完成，共 {iteration} 轮")
        print(f"共发现 {len(self.new_mapping)} 个新映射")
        return self.new_mapping

    def save_flatten_matching_details(self, output_path):
        details = {}
        for token, info in self.flatten_matching_details.items():
            details[token] = {
                'uid': info['uid'],
                'rubbing_name': info['rubbing_name'],
                'removed_mappings': info['removed_mappings'],
            }
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(details, f, ensure_ascii=False, indent=2)
        print(f"第二阶段映射详情已保存到: {output_path}")

    def save_flatten_matching_csv(self, output_path):
        rows = []
        for token, info in self.flatten_matching_details.items():
            rows.append({
                'token': token,
                'uid': info['uid'],
                'rubbing_name': info['rubbing_name'],
                'removed_mappings': '|'.join(info['removed_mappings']),
            })
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"第二阶段CSV结果已保存到: {output_path}")

    def build_cooccurrence_details(self):
        details = {}
        for token in sorted(self.cooccurrence.keys()):
            if token in self.known_mapping:
                continue

            coocs = self.cooccurrence[token]
            if not coocs:
                continue

            top_uid, top_count = coocs.most_common(1)[0]
            details[token] = {
                "top_uid": top_uid,
                "top_count": top_count,
                "total_cooccurrence": sum(coocs.values()),
                "rubbing_count": self.token_rubbing_counts[token],
                "cooccurrences": dict(coocs.most_common()),
            }
        return details

    def save_cooccurrence_details(self, output_path):
        details = self.build_cooccurrence_details()
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(details, f, ensure_ascii=False, indent=2)
        print(f"第二阶段共现详情已保存到: {output_path}")

    def build_cooccurrence_coverage_df(self, cooccurrence_detail_path=None):
        if cooccurrence_detail_path is not None:
            with open(cooccurrence_detail_path, 'r', encoding='utf-8') as f:
                cooccurrence_details = json.load(f)
        else:
            cooccurrence_details = self.build_cooccurrence_details()

        calculator = TokenCoverageCalculator(
            project_root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            transcription_path=self.guoxue_csv_path,
            vocab_path=self.vocab_path,
        )

        rows = []
        for token in sorted(cooccurrence_details.keys()):
            detail = cooccurrence_details[token]
            total_cooccurrence = detail['total_cooccurrence']
            top_uid = detail['top_uid']
            top_count = detail['top_count']
            rubbing_count = detail['rubbing_count']

            for uid, cooccurrence_count in detail['cooccurrences'].items():
                coverage_result = calculator.calculate_coverage(token, uid)
                rows.append({
                    'token': token,
                    'uid': uid,
                    'cooccurrence_count': cooccurrence_count,
                    'total_cooccurrence': total_cooccurrence,
                    'cooccurrence_ratio': cooccurrence_count / total_cooccurrence if total_cooccurrence else 0,
                    'is_top_uid': uid == top_uid,
                    'top_uid': top_uid,
                    'top_count': top_count,
                    'rubbing_count': rubbing_count,
                    'mirror_total_count': coverage_result['mirror_total_count'],
                    'transcription_total_count': coverage_result['transcription_total_count'],
                    'mirror_count': coverage_result['mirror_count'],
                    'transcription_count': coverage_result['transcription_count'],
                    'overlap_count': coverage_result['overlap_count'],
                    'coverage': coverage_result['coverage'],
                    'mirror_positions': '|'.join(coverage_result['mirror_positions']),
                    'transcription_positions': '|'.join(coverage_result['transcription_positions']),
                    'overlap_positions': '|'.join(coverage_result['overlap_positions']),
                })

        coverage_df = pd.DataFrame(rows)
        if not coverage_df.empty:
            coverage_df = coverage_df.sort_values(
                by=['token', 'coverage', 'cooccurrence_count', 'uid'],
                ascending=[True, False, False, True],
            )
        return coverage_df

    def save_cooccurrence_coverage_csv(self, output_path, cooccurrence_detail_path=None):
        coverage_df = self.build_cooccurrence_coverage_df(cooccurrence_detail_path=cooccurrence_detail_path)
        coverage_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"第二阶段 coverage 结果已保存到: {output_path}")

    def save_mapping_snapshot(self, output_path):
        final_mapping = {**self.known_mapping, **self.new_mapping}
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_mapping, f, ensure_ascii=False, indent=2)
        print(f"第二阶段映射快照已保存到: {output_path}")
        print(f"总映射数: {len(final_mapping)} (第二阶段新增: {len(self.new_mapping)})")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    guoxue_dir = os.path.join(base_dir, "data", "国学大师")

    guoxue_csv = os.path.join(guoxue_dir, "国学大师释文（过滤）.csv")
    label_proc = os.path.join(base_dir, "data", "label_proc.json")
    vocab_file = os.path.join(guoxue_dir, "国学大师词典.json")
    stage1_mapping_file = os.path.join(guoxue_dir, "国学大师第一阶段映射结果.json")
    stage2_mapping_snapshot_file = os.path.join(guoxue_dir, "国学大师第二阶段映射结果.json")
    stage2_detail_file = os.path.join(guoxue_dir, "国学大师第二阶段详情.json")
    stage2_csv_file = os.path.join(guoxue_dir, "国学大师第二阶段结果.csv")

    converter = GuoxueUidSecondStageConverter(guoxue_csv, label_proc, vocab_file, stage1_mapping_file)
    converter.load_all()
    converter.second_stage_iterative()
    converter.save_flatten_matching_details(stage2_detail_file)
    converter.save_flatten_matching_csv(stage2_csv_file)
    converter.save_mapping_snapshot(stage2_mapping_snapshot_file)


if __name__ == "__main__":
    main()
