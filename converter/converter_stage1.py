import json
import os
from collections import Counter, defaultdict

import pandas as pd
from tqdm import tqdm

from converter.base_converter import BaseGuoxueUidConverter
from utils.token_coverage import TokenCoverageCalculator

PROGRESS_BAR_MIN_INTERVAL = 0.5
PROGRESS_BAR_NCOLS = 120
PROGRESS_BAR_DESC = "第一阶段匹配"
MAX_LENGTH_DIFF_FOR_FULL_EDIT_DISTANCE = 12
LENGTH_DIFF_PENALTY = 1000
MAX_CANDIDATES_PER_G_SENT = 12
LARGE_SENTENCE_PAIR_THRESHOLD = 200


def _sentence_sort_key(sentence):
    return len(sentence), tuple(sentence)


def _candidate_priority(length_diff, rough_cost, sentence):
    return length_diff, rough_cost, len(sentence), tuple(sentence)


def _truncate_text(text, limit=18):
    return text if len(text) <= limit else f"{text[:limit - 1]}…"


def _format_rub_postfix(rub_name, guoxue_sents, label_sents):
    return (
        f"rub={_truncate_text(rub_name)} "
        f"g={len(guoxue_sents)} "
        f"l={len(label_sents)} "
        f"pairs={len(guoxue_sents) * len(label_sents)}"
    )


class GuoxueUidFirstStageConverter(BaseGuoxueUidConverter):
    def __init__(self, guoxue_csv_path, label_proc_path, vocab_path, mapping_path):
        super().__init__(guoxue_csv_path, label_proc_path, vocab_path, mapping_path)
        self.token_votes = defaultdict(Counter)
        self.token_vote_sources = defaultdict(lambda: defaultdict(set))

    def first_stage_voting(self):
        print("=" * 80)
        print("第一阶段：基于投票进行匹配")
        print("=" * 80)

        common_rubs = set(self.guoxue_data.keys()) & set(self.label_reader.get_all_identifiers())
        print(f"  共有拓片数量: {len(common_rubs)}")

        processed_count = 0
        matched_pair_count = 0
        skipped_pair_count = 0

        progress = tqdm(
            sorted(common_rubs),
            desc=PROGRESS_BAR_DESC,
            mininterval=PROGRESS_BAR_MIN_INTERVAL,
            ncols=PROGRESS_BAR_NCOLS,
        )
        for rub_name in progress:
            guoxue_sents = self.get_guoxue_sentences(rub_name)
            label_sents = self.get_label_sentences(rub_name)
            progress.set_postfix_str(_format_rub_postfix(rub_name, guoxue_sents, label_sents), refresh=False)

            if not guoxue_sents or not label_sents:
                continue

            processed_count += 1
            matched_pairs, skipped_pairs = self._match_sentences_by_edit_distance(guoxue_sents, label_sents)
            matched_pair_count += len(matched_pairs)
            skipped_pair_count += skipped_pairs

            for g_sent, l_sent in matched_pairs:
                self._extract_votes_from_sentences(g_sent, l_sent, rub_name)

        progress.close()

        print(f"  实际处理拓片数: {processed_count}")
        print(f"  成功配对句子数: {matched_pair_count}")
        print(f"  跳过配对句子数: {skipped_pair_count}")

        print("\n" + "=" * 80)
        print("第一阶段投票结果统计:")
        print("=" * 80)

        candidate_count = 0
        for token in sorted(self.token_votes.keys()):
            if token in self.known_mapping:
                continue
            votes = self.token_votes[token]
            if votes:
                top_uid, count = votes.most_common(1)[0]
                total = sum(votes.values())
                print(f"  {token:10s} -> {top_uid:10s} (票数: {count}/{total})")
                candidate_count += 1

        print(f"\n第一阶段投票候选数: {candidate_count}")

    def _convert_guoxue_sentence_to_uid_sequence(self, g_sent):
        return [self.known_mapping.get(token, token) for token in g_sent]

    def _compute_edit_distance_cost(self, g_sent, l_sent):
        g_seq = self._convert_guoxue_sentence_to_uid_sequence(g_sent)
        l_seq = list(l_sent)

        length_diff = abs(len(g_seq) - len(l_seq))
        if length_diff > MAX_LENGTH_DIFF_FOR_FULL_EDIT_DISTANCE:
            return LENGTH_DIFF_PENALTY + length_diff

        if len(g_seq) < len(l_seq):
            g_seq, l_seq = l_seq, g_seq

        previous_row = list(range(len(l_seq) + 1))
        for i, g_item in enumerate(g_seq, start=1):
            current_row = [i]
            for j, l_item in enumerate(l_seq, start=1):
                substitution_cost = 0 if g_item == l_item else 1
                current_row.append(min(
                    previous_row[j] + 1,
                    current_row[j - 1] + 1,
                    previous_row[j - 1] + substitution_cost,
                ))
            previous_row = current_row

        return previous_row[-1]

    def _select_label_candidates(self, g_sent, label_sents):
        if len(label_sents) <= MAX_CANDIDATES_PER_G_SENT:
            return list(label_sents)

        g_uid_seq = self._convert_guoxue_sentence_to_uid_sequence(g_sent)
        g_uid_set = set(g_uid_seq)
        candidates = []

        for l_sent in label_sents:
            length_diff = abs(len(g_sent) - len(l_sent))
            if length_diff > MAX_LENGTH_DIFF_FOR_FULL_EDIT_DISTANCE:
                continue

            overlap = len(g_uid_set & set(l_sent))
            rough_cost = max(len(g_sent), len(l_sent)) - overlap
            candidates.append((_candidate_priority(length_diff, rough_cost, l_sent), l_sent))

        if not candidates:
            return sorted(label_sents, key=_sentence_sort_key)[:MAX_CANDIDATES_PER_G_SENT]

        candidates.sort(key=lambda item: item[0])
        return [l_sent for _, l_sent in candidates[:MAX_CANDIDATES_PER_G_SENT]]

    def _build_cost_matrix(self, guoxue_sents, label_sents):
        if not guoxue_sents or not label_sents:
            return [], []

        pair_count = len(guoxue_sents) * len(label_sents)
        if pair_count < LARGE_SENTENCE_PAIR_THRESHOLD:
            reduced_label_sents = list(label_sents)
        else:
            candidate_lists = [self._select_label_candidates(g_sent, label_sents) for g_sent in guoxue_sents]
            candidate_pool = {
                tuple(l_sent)
                for candidates in candidate_lists
                for l_sent in candidates
            }
            reduced_label_sents = [list(sent) for sent in sorted(candidate_pool, key=_sentence_sort_key)]
            if not reduced_label_sents:
                reduced_label_sents = list(label_sents)

        cost_matrix = [
            [self._compute_edit_distance_cost(g_sent, l_sent) for l_sent in reduced_label_sents]
            for g_sent in guoxue_sents
        ]
        return cost_matrix, reduced_label_sents

    def _hungarian_min_cost_assignment(self, padded_cost_matrix):
        size = len(padded_cost_matrix)
        u = [0] * (size + 1)
        v = [0] * (size + 1)
        p = [0] * (size + 1)
        way = [0] * (size + 1)

        for i in range(1, size + 1):
            p[0] = i
            minv = [float('inf')] * (size + 1)
            used = [False] * (size + 1)
            j0 = 0

            while True:
                used[j0] = True
                i0 = p[j0]
                delta = float('inf')
                j1 = 0

                for j in range(1, size + 1):
                    if used[j]:
                        continue
                    cur = padded_cost_matrix[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j

                for j in range(size + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta

                j0 = j1
                if p[j0] == 0:
                    break

            while True:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
                if j0 == 0:
                    break

        assignment = []
        for j in range(1, size + 1):
            if p[j] != 0:
                assignment.append((p[j] - 1, j - 1))
        return assignment

    def _pad_cost_matrix(self, cost_matrix):
        row_count = len(cost_matrix)
        col_count = len(cost_matrix[0]) if row_count else 0
        size = max(row_count, col_count)
        if size == 0:
            return [], 0

        max_cost = max(max(row) for row in cost_matrix) if row_count and col_count else 0
        unmatched_cost = max_cost + max(row_count, col_count) + 1
        padded = [[unmatched_cost] * size for _ in range(size)]
        for i in range(row_count):
            for j in range(col_count):
                padded[i][j] = cost_matrix[i][j]
        return padded, unmatched_cost

    def _minimum_cost_assignment(self, cost_matrix):
        row_count = len(cost_matrix)
        col_count = len(cost_matrix[0]) if row_count else 0
        if not row_count or not col_count:
            return [], 0, 0

        padded_cost_matrix, unmatched_cost = self._pad_cost_matrix(cost_matrix)
        assignment = self._hungarian_min_cost_assignment(padded_cost_matrix)
        min_cost = sum(padded_cost_matrix[row_idx][col_idx] for row_idx, col_idx in assignment)
        return assignment, unmatched_cost, min_cost

    def _match_sentences_by_edit_distance(self, guoxue_sents, label_sents):
        cost_matrix, effective_label_sents = self._build_cost_matrix(guoxue_sents, label_sents)
        assignment, unmatched_cost, _ = self._minimum_cost_assignment(cost_matrix)

        matched_pairs = []
        skipped_pairs = 0

        for row_idx, col_idx in assignment:
            if row_idx >= len(guoxue_sents) or col_idx >= len(effective_label_sents):
                skipped_pairs += 1
                continue

            if cost_matrix[row_idx][col_idx] >= unmatched_cost:
                skipped_pairs += 1
                continue

            matched_pairs.append((guoxue_sents[row_idx], effective_label_sents[col_idx]))

        skipped_pairs += max(len(guoxue_sents), len(effective_label_sents)) - len(assignment)
        skipped_pairs += max(0, len(label_sents) - len(effective_label_sents))
        return matched_pairs, skipped_pairs

    def _extract_votes_from_sentences(self, g_sent, l_sent, rub_name):
        known_g = [self.known_mapping.get(token, None) for token in g_sent]

        segments = []
        current_g = []
        current_l = []

        for g_tok, g_uid, l_uid in zip(g_sent, known_g, l_sent):
            if g_uid is not None and g_uid == l_uid:
                if current_g and current_l and len(current_g) == len(current_l):
                    segments.append((current_g, current_l))
                current_g = []
                current_l = []
            else:
                current_g.append(g_tok)
                current_l.append(l_uid)

        if current_g and current_l and len(current_g) == len(current_l):
            segments.append((current_g, current_l))

        for seg_g, seg_l in segments:
            for g_tok, l_uid in zip(seg_g, seg_l):
                if g_tok not in self.known_mapping:
                    self.token_votes[g_tok][l_uid] += 1
                    self.token_vote_sources[g_tok][l_uid].add(rub_name)

    def build_vote_details(self):
        vote_details = {}
        for token in sorted(self.token_votes.keys()):
            if token in self.known_mapping:
                continue

            votes = self.token_votes[token]
            if not votes:
                continue

            top_uid, top_count = votes.most_common(1)[0]
            vote_details[token] = {
                "top_uid": top_uid,
                "top_count": top_count,
                "total_votes": sum(votes.values()),
                "votes": dict(votes.most_common()),
                "vote_sources": {
                    uid: sorted(self.token_vote_sources[token].get(uid, set()))
                    for uid in votes
                },
            }

        return vote_details

    def save_vote_details(self, output_path):
        vote_details = self.build_vote_details()
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(vote_details, f, ensure_ascii=False, indent=2)
        print(f"第一阶段票型详情已保存到: {output_path}")

    def build_vote_coverage_df(self, vote_detail_path=None):
        if vote_detail_path is not None:
            with open(vote_detail_path, 'r', encoding='utf-8') as f:
                vote_details = json.load(f)
        else:
            vote_details = self.build_vote_details()

        calculator = TokenCoverageCalculator(
            project_root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            transcription_path=self.guoxue_csv_path,
            vocab_path=self.vocab_path,
        )

        rows = []
        for token in sorted(vote_details.keys()):
            detail = vote_details[token]
            total_votes = detail['total_votes']
            top_uid = detail['top_uid']
            top_count = detail['top_count']
            vote_sources = detail.get('vote_sources', {})
            top_uids = [uid for uid, vote_count in detail['votes'].items() if vote_count == top_count]

            for uid, vote_count in detail['votes'].items():
                excluded_positions = vote_sources.get(uid, []) if top_count == 1 and uid in top_uids else []
                coverage_result = calculator.calculate_coverage(token, uid, excluded_positions=excluded_positions)
                rows.append({
                    'token': token,
                    'uid': uid,
                    'vote_count': vote_count,
                    'total_votes': total_votes,
                    'vote_ratio': vote_count / total_votes if total_votes else 0,
                    'is_top_uid': uid == top_uid,
                    'is_top_vote_tie': uid in top_uids,
                    'top_uid': top_uid,
                    'top_count': top_count,
                    'excluded_positions': '|'.join(excluded_positions),
                    'excluded_position_count': len(excluded_positions),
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
                by=['token', 'coverage', 'vote_count', 'uid'],
                ascending=[True, False, False, True],
            )
        return coverage_df

    def _localize_coverage_df_columns(self, coverage_df):
        column_mapping = {
            'token': 'token',
            'uid': 'uid',
            'vote_count': '票数',
            'total_votes': '总票数',
            'vote_ratio': '得票占比',
            'is_top_uid': '是否原始top_uid',
            'is_top_vote_tie': '是否最高票并列',
            'top_uid': '原始top_uid',
            'top_count': '最高票数',
            'excluded_positions': 'coverage排除拓片',
            'excluded_position_count': '排除拓片数',
            'mirror_total_count': '镜原总拓片数',
            'transcription_total_count': '释文总出现次数',
            'mirror_count': '镜原共享拓片数',
            'transcription_count': '释文共享拓片数',
            'overlap_count': '重合拓片数',
            'coverage': 'coverage',
            'mirror_positions': '镜原拓片位置',
            'transcription_positions': '释文拓片位置',
            'overlap_positions': '重合拓片位置',
        }
        return coverage_df.rename(columns=column_mapping)

    def save_split_vote_coverage_csv(self, accepted_output_path, remaining_output_path, coverage_df, selected_mapping_df):
        accepted_tokens = set(selected_mapping_df['token'])
        accepted_df = coverage_df[coverage_df['token'].isin(accepted_tokens)].copy()
        remaining_df = coverage_df[~coverage_df['token'].isin(accepted_tokens)].copy()

        self._localize_coverage_df_columns(accepted_df).to_csv(
            accepted_output_path,
            index=False,
            encoding='utf-8-sig',
        )
        self._localize_coverage_df_columns(remaining_df).to_csv(
            remaining_output_path,
            index=False,
            encoding='utf-8-sig',
        )
        print(f"第一阶段已接受token结果已保存到: {accepted_output_path}")
        print(f"第一阶段剩余token结果已保存到: {remaining_output_path}")

    def select_top_vote_mappings(self, coverage_df):
        if coverage_df.empty:
            return pd.DataFrame(), pd.DataFrame()

        ranked_df = coverage_df.sort_values(
            by=['token', 'vote_count', 'coverage', 'overlap_count', 'vote_ratio', 'uid'],
            ascending=[True, False, False, False, False, True],
        ).reset_index(drop=True)

        max_vote_df = ranked_df.groupby('token', as_index=False)['vote_count'].max()
        top_vote_df = ranked_df.merge(max_vote_df, on=['token', 'vote_count'], how='inner')

        selected_mapping_df = (
            top_vote_df[top_vote_df['coverage'] > 0]
            .sort_values(
                by=['token', 'coverage', 'overlap_count', 'vote_ratio', 'uid'],
                ascending=[True, False, False, False, True],
            )
            .groupby('token', as_index=False)
            .first()
            .sort_values(by=['vote_count', 'coverage', 'token'], ascending=[False, False, True])
            .reset_index(drop=True)
        )

        top_vote_zero_coverage_df = top_vote_df[top_vote_df['coverage'] == 0].copy()
        return selected_mapping_df, top_vote_zero_coverage_df

    def save_selected_mappings(self, output_path, selected_mapping_df):
        selected_mapping = dict(zip(selected_mapping_df['token'], selected_mapping_df['uid']))
        final_mapping = {**self.known_mapping, **selected_mapping}
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_mapping, f, ensure_ascii=False, indent=2)
        print(f"第一阶段 topvote+coverage>0 结果已保存到: {output_path}")
        print(f"总映射数: {len(final_mapping)} (新增: {len(selected_mapping)})")
        self.new_mapping = selected_mapping

    def finalize_first_stage(
        self,
        selected_mapping_path,
        accepted_coverage_csv_path,
        remaining_coverage_csv_path,
        vote_detail_path=None,
    ):
        coverage_df = self.build_vote_coverage_df(vote_detail_path=vote_detail_path)
        selected_mapping_df, top_vote_zero_coverage_df = self.select_top_vote_mappings(coverage_df)
        self.save_selected_mappings(selected_mapping_path, selected_mapping_df)
        self.save_split_vote_coverage_csv(
            accepted_coverage_csv_path,
            remaining_coverage_csv_path,
            coverage_df=coverage_df,
            selected_mapping_df=selected_mapping_df,
        )

        print(f"\n第一阶段最终新增映射: {len(self.new_mapping)}")
        print(
            "第一阶段待人工检查 token 数: "
            f"{top_vote_zero_coverage_df['token'].nunique() if not top_vote_zero_coverage_df.empty else 0}"
        )
        return selected_mapping_df, top_vote_zero_coverage_df


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "data", "国学大师")

    guoxue_csv = os.path.join(base_dir, "data", "国学大师", "国学大师释文（过滤）.csv")
    label_proc = os.path.join(base_dir, "data", "label_proc.json")
    vocab_file = os.path.join(base_dir, "data", "国学大师", "国学大师词典.json")
    mapping_file = os.path.join(base_dir, "data", "国学大师", "国学大师映射结果.json")
    stage1_selected_mapping_file = os.path.join(output_dir, "国学大师第一阶段映射结果.json")
    stage1_accepted_coverage_file = os.path.join(output_dir, "国学大师第一阶段接受的token.csv")
    stage1_remaining_coverage_file = os.path.join(output_dir, "国学大师第一阶段剩余的token.csv")

    converter = GuoxueUidFirstStageConverter(guoxue_csv, label_proc, vocab_file, mapping_file)
    converter.load_all()
    converter.first_stage_voting()
    converter.finalize_first_stage(
        stage1_selected_mapping_file,
        stage1_accepted_coverage_file,
        stage1_remaining_coverage_file,
    )


if __name__ == "__main__":
    main()
