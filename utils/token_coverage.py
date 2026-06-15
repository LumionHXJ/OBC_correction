from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

try:
    from utils.tokenizer import CustomTokenizer
except ModuleNotFoundError:
    from tokenizer import CustomTokenizer


LOCATION_PREFIX_MAP = (
    ('合补', 'HB'),
    ('花东', 'HD'),
    ('合', 'H'),
    ('屯', 'TN'),
)


class TokenCoverageCalculator:
    def __init__(
        self,
        project_root: Optional[Union[str, Path]] = None,
        transcription_path: Optional[Union[str, Path]] = None,
        oracular_table_path: Optional[Union[str, Path]] = None,
        vocab_path: Optional[Union[str, Path]] = None,
    ):
        self.project_root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parent.parent
        )

        self.transcription_path = self._resolve_path(
            transcription_path,
            [self.project_root / 'data/国学大师/国学大师释文（过滤）.csv'],
        )
        self.oracular_table_path = self._resolve_path(
            oracular_table_path,
            [
                self.project_root / 'data/字头信息的补充材料/镜原字头信息对照表.csv',
            ],
        )
        self.vocab_path = self._resolve_path(
            vocab_path,
            [self.project_root / 'data/国学大师/国学大师词典.json'],
        )

        self.transcription = pd.read_csv(self.transcription_path)
        self.oracular_table = pd.read_csv(self.oracular_table_path)
        self.tokenizer = CustomTokenizer(str(self.vocab_path))

        self.uid_to_variant_positions: Dict[str, List[str]] = {}
        self.token_occurrence_counter: Counter = Counter()
        self.token_occurrence_counter_by_position: Dict[str, Counter] = {}
        self.uid_to_shared_variant_positions: Dict[str, List[str]] = {}
        self.token_to_all_transcription_positions: Dict[str, List[str]] = {}
        self.token_to_shared_transcription_positions: Dict[str, List[str]] = {}
        self.shared_position_codes = set()

        self._build_indexes()

    def _resolve_path(
        self,
        explicit_path: Optional[Union[str, Path]],
        candidates: List[Path],
    ) -> Path:
        if explicit_path is not None:
            return Path(explicit_path).resolve()

        for candidate in candidates:
            if candidate.exists():
                return candidate

        return candidates[0]

    @staticmethod
    def map_variant_position_item(item: str) -> Optional[str]:
        item = str(item).strip()
        for source_prefix, target_prefix in LOCATION_PREFIX_MAP:
            if item.startswith(source_prefix):
                return f'{target_prefix}{item[len(source_prefix):]}'
        return None

    @classmethod
    def map_variant_positions(cls, raw_positions) -> List[str]:
        if pd.isna(raw_positions) or raw_positions == '':
            return []

        mapped_positions = []
        for item in str(raw_positions).split('|'):
            mapped_item = cls.map_variant_position_item(item)
            if mapped_item is not None:
                mapped_positions.append(mapped_item)
        return mapped_positions

    @staticmethod
    def format_transcription_position(source, number) -> Optional[str]:
        if pd.isna(source) or pd.isna(number):
            return None

        number_str = str(number).strip()
        if number_str.endswith('.0'):
            number_str = number_str[:-2]
        return f'{str(source).strip()}{number_str}'

    def _build_indexes(self) -> None:
        text_series = self.transcription['释文'].fillna('').astype(str)
        unique_texts = pd.Index(text_series.unique())
        encoded_unique_texts = {
            text: self.tokenizer.tokenize(text)
            for text in unique_texts
        }
        encoded_transcription = text_series.map(encoded_unique_texts)

        self.transcription = self.transcription.copy()
        self.transcription['tokens'] = encoded_transcription.apply(lambda x: x[0])
        self.transcription['token_ids'] = encoded_transcription.apply(lambda x: x[1])
        self.transcription['position_code'] = self.transcription.apply(
            lambda row: self.format_transcription_position(row['来源'], row['编号']),
            axis=1,
        )

        self.uid_to_variant_positions = (
            self.oracular_table[['uid', '异体字出现位置']]
            .drop_duplicates(subset='uid')
            .assign(异体字出现位置=lambda df: df['异体字出现位置'].apply(self.map_variant_positions))
            .set_index('uid')['异体字出现位置']
            .to_dict()
        )

        all_variant_position_codes = {
            position
            for positions in self.uid_to_variant_positions.values()
            for position in positions
        }
        all_transcription_position_codes = set(self.transcription['position_code'].dropna())
        self.shared_position_codes = all_variant_position_codes & all_transcription_position_codes

        self.token_occurrence_counter = Counter(
            token
            for tokens in self.transcription['tokens']
            for token in tokens
        )

        token_occurrence_counter_by_position: Dict[str, Counter] = {}
        for tokens, position_code in self.transcription[['tokens', 'position_code']].itertuples(index=False, name=None):
            if position_code is None:
                continue
            position_counter = token_occurrence_counter_by_position.setdefault(position_code, Counter())
            position_counter.update(tokens)
        self.token_occurrence_counter_by_position = token_occurrence_counter_by_position

        token_to_positions: Dict[str, set] = {}
        for tokens, position_code in self.transcription[['tokens', 'position_code']].itertuples(index=False, name=None):
            if position_code is None:
                continue

            for token in set(tokens):
                token_to_positions.setdefault(token, set()).add(position_code)

        self.token_to_all_transcription_positions = {
            token: sorted(positions)
            for token, positions in token_to_positions.items()
        }
        self.token_to_shared_transcription_positions = {
            token: [position for position in positions if position in self.shared_position_codes]
            for token, positions in self.token_to_all_transcription_positions.items()
        }
        self.uid_to_shared_variant_positions = {
            uid: [position for position in positions if position in self.shared_position_codes]
            for uid, positions in self.uid_to_variant_positions.items()
        }

    def validate_token(self, token: str) -> None:
        if token not in self.tokenizer.token_to_id:
            raise ValueError(f'未找到 token: {token}')

    def validate_uid(self, uid: str) -> None:
        if uid not in self.uid_to_variant_positions:
            raise ValueError(f'未找到 uid: {uid}')

    def get_transcription_positions_by_token(self, token: str, shared_only: bool = True) -> List[str]:
        self.validate_token(token)
        if shared_only:
            return self.token_to_shared_transcription_positions.get(token, [])
        return self.token_to_all_transcription_positions.get(token, [])

    def get_variant_positions_by_uid(self, uid: str, shared_only: bool = True) -> List[str]:
        self.validate_uid(uid)
        if shared_only:
            return self.uid_to_shared_variant_positions.get(uid, [])
        return self.uid_to_variant_positions.get(uid, [])

    def get_token_occurrence_count(self, token: str) -> int:
        self.validate_token(token)
        return self.token_occurrence_counter[token]

    def get_transcription_count(self, token: str) -> int:
        return len(self.get_transcription_positions_by_token(token, shared_only=True))

    def calculate_coverage(self, token: str, uid: str, excluded_positions: Optional[List[str]] = None) -> Dict[str, object]:
        excluded_position_set = set(excluded_positions or [])

        transcription_total_positions = self.get_transcription_positions_by_token(token, shared_only=False)
        variant_total_positions = self.get_variant_positions_by_uid(uid, shared_only=False)
        transcription_positions = self.get_transcription_positions_by_token(token, shared_only=True)
        variant_positions = self.get_variant_positions_by_uid(uid, shared_only=True)

        filtered_transcription_total_positions = [
            position for position in transcription_total_positions
            if position not in excluded_position_set
        ]
        filtered_variant_total_positions = [
            position for position in variant_total_positions
            if position not in excluded_position_set
        ]
        filtered_transcription_positions = [
            position for position in transcription_positions
            if position not in excluded_position_set
        ]
        filtered_variant_positions = [
            position for position in variant_positions
            if position not in excluded_position_set
        ]

        transcription_set = set(filtered_transcription_positions)
        variant_set = set(filtered_variant_positions)
        overlap_positions = sorted(transcription_set & variant_set)
        denominator = min(len(transcription_set), len(variant_set))
        coverage = len(overlap_positions) / denominator if denominator else 0

        excluded_transcription_count = sum(
            self.token_occurrence_counter_by_position.get(position, Counter()).get(token, 0)
            for position in excluded_position_set
        )
        transcription_total_count = max(0, self.get_token_occurrence_count(token) - excluded_transcription_count)

        return {
            'token': token,
            'uid': uid,
            'mirror_total_count': len(set(filtered_variant_total_positions)),
            'transcription_total_count': transcription_total_count,
            'mirror_count': len(variant_set),
            'transcription_count': len(transcription_set),
            'overlap_count': len(overlap_positions),
            'coverage': coverage,
            'mirror_positions': sorted(variant_set),
            'transcription_positions': sorted(transcription_set),
            'overlap_positions': overlap_positions,
            'excluded_positions': sorted(excluded_position_set),
        }
