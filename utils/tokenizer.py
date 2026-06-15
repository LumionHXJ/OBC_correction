import json
import pandas as pd

# Define LOCATION_PREFIX_MAP here to avoid circular import
LOCATION_PREFIX_MAP = (
    ('合补', 'HB'),
    ('花东', 'HD'),
    ('合', 'H'),
    ('屯', 'TN'),
)

def _map_variant_positions(raw_positions):
    """
    Map variant positions to normalized codes.
    Copied from TokenCoverageCalculator to avoid circular import.
    """
    if pd.isna(raw_positions) or raw_positions == '':
        return []

    mapped_positions = []
    for item in str(raw_positions).split('|'):
        item = str(item).strip()
        for source_prefix, target_prefix in LOCATION_PREFIX_MAP:
            if item.startswith(source_prefix):
                mapped_positions.append(f'{target_prefix}{item[len(source_prefix):]}')
                break
    return mapped_positions

class CustomTokenizer:
    def __init__(self, vocab_file):
        # 加载词典
        with open(vocab_file, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        
        self.vocab += [' ', '〔', '〕']

        # 按长度从长到短排序，确保最长匹配
        self.vocab.sort(key=len, reverse=True)

        # 创建词汇到ID的映射
        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}
        self.unk_id = len(self.token_to_id)  # 未知token的ID

        # 预先按首字符和长度建立索引，加速最长匹配
        self.tokens_by_first_char = {}
        for token in self.vocab:
            first_char = token[0]
            if first_char not in self.tokens_by_first_char:
                self.tokens_by_first_char[first_char] = {}

            token_len = len(token)
            if token_len not in self.tokens_by_first_char[first_char]:
                self.tokens_by_first_char[first_char][token_len] = set()
            self.tokens_by_first_char[first_char][token_len].add(token)

        self.token_lengths_by_first_char = {
            first_char: sorted(length_map.keys(), reverse=True)
            for first_char, length_map in self.tokens_by_first_char.items()
        }
    
    def tokenize(self, text):
        tokens = []
        ids = []
        i = 0
        n = len(text)

        while i < n:
            matched = False
            first_char = text[i]
            length_map = self.tokens_by_first_char.get(first_char)

            if length_map is None:
                raise ValueError(f'未找到可匹配 token，位置 {i}: {text[i:i+20]}')

            for token_len in self.token_lengths_by_first_char[first_char]:
                if i + token_len > n:
                    continue

                candidate = text[i:i + token_len]
                if candidate in length_map[token_len]:
                    tokens.append(candidate)
                    ids.append(self.token_to_id[candidate])
                    i += token_len
                    matched = True
                    break

            if not matched:
                raise ValueError(f'未找到可匹配 token，位置 {i}: {text[i:i+20]}')

        return tokens, ids
    
    def detokenize(self, ids):
        """反向编码：将token IDs转换回文本"""
        id_to_token = {i: token for token, i in self.token_to_id.items()}
        tokens = [id_to_token.get(token_id, '<unk>') for token_id in ids]
        return ''.join(tokens)

    def tokenize_and_filter(self, text):
        """分词并过滤掉空格和括号等特殊字符"""
        special_chars = {' ', '〔', '〕', '（', '）'}
        tokens, ids = self.tokenize(text)

        # 过滤特殊字符
        filtered_tokens = [t for t in tokens if t not in special_chars]
        filtered_ids = [self.token_to_id[t] for t in filtered_tokens]

        return filtered_tokens, filtered_ids

    def _get_all_tokenizations(self, text):
        """
        Find all possible tokenizations of the input text using backtracking.

        Args:
            text: Input text to tokenize

        Returns:
            List of all possible tokenizations (each is a list of tokens)
        """
        n = len(text)
        memo = {}

        def _helper(start_pos):
            if start_pos == n:
                return [[]]  # Base case: one valid empty tokenization
            if start_pos in memo:
                return memo[start_pos]

            results = []
            first_char = text[start_pos]

            # Try all tokens that start with this character
            if first_char in self.tokens_by_first_char:
                for token_len in self.token_lengths_by_first_char[first_char]:
                    if start_pos + token_len > n:
                        continue

                    candidate = text[start_pos:start_pos + token_len]
                    if candidate in self.tokens_by_first_char[first_char][token_len]:
                        # Recursively get tokenizations for the rest of the text
                        rest_tokenizations = _helper(start_pos + token_len)
                        for rest in rest_tokenizations:
                            results.append([candidate] + rest)

            memo[start_pos] = results
            return results

        return _helper(0)

    def find_all_possible_uids(self, text, mapping_path):
        """
        Find all possible UIDs for a given text by exploring all tokenizations.

        Args:
            text: Input text to tokenize
            mapping_path: Path to token-to-UID mapping JSON file

        Returns:
            Set of all unique UIDs that could appear in any valid tokenization
        """
        # 1. Load mapping
        with open(mapping_path, 'r', encoding='utf-8') as f:
            token_to_uid = json.load(f)

        # 2. Find all possible tokenizations
        all_tokenizations = self._get_all_tokenizations(text)

        # 3. Collect all UIDs
        all_uids = set()
        for tokenization in all_tokenizations:
            for token in tokenization:
                if token in token_to_uid:
                    all_uids.add(token_to_uid[token])

        return all_uids

    def _normalize_rubbing_name(self, rub_name):
        """
        Normalize rubbing name to position code.

        Args:
            rub_name: Rubbing identifier (e.g., "合H11501", "合补6211", "花东34", "屯2414")

        Returns:
            Normalized position code (e.g., "H11501", "HB6211", "HD34", "TN2414")
        """
        for source_prefix, target_prefix in LOCATION_PREFIX_MAP:
            if rub_name.startswith(source_prefix):
                return f'{target_prefix}{rub_name[len(source_prefix):]}'
        return rub_name  # Already normalized or unknown format

    def _build_position_to_uids_index(self, variant_table_path):
        """
        Build reverse index: position_code → set of UIDs.

        Args:
            variant_table_path: Path to variant position table CSV

        Returns:
            Dictionary mapping position codes to sets of UIDs
        """
        df = pd.read_csv(variant_table_path, encoding='utf-8-sig')
        position_to_uids = {}

        for _, row in df.iterrows():
            uid = str(row['uid']).strip()
            raw_positions = row.get('异体字出现位置', '')

            if pd.isna(raw_positions) or raw_positions == '':
                continue

            positions = _map_variant_positions(raw_positions)
            for pos in positions:
                position_to_uids.setdefault(pos, set()).add(uid)

        return position_to_uids

    def _get_transcription_by_rub_name(self, rub_name, transcription_csv_path):
        """
        Get transcription text for a given rubbing name.

        Args:
            rub_name: Rubbing identifier (normalized or unnormalized)
            transcription_csv_path: Path to transcription CSV

        Returns:
            Transcription text string, or None if not found
        """
        df = pd.read_csv(transcription_csv_path)

        # Try normalized position code first
        normalized = self._normalize_rubbing_name(rub_name)

        # Check if there's a match in "来源" + "编号" columns
        matches = df[
            (df['来源'] + df['编号'].astype(str).str.replace('\.0', '', regex=True)) == normalized
        ]

        if not matches.empty:
            return matches.iloc[0]['释文']

        # Try direct rub_name match
        matches = df[
            (df['来源'] + df['编号'].astype(str).str.replace('\.0', '', regex=True)) == rub_name
        ]

        if not matches.empty:
            return matches.iloc[0]['释文']

        return None

    def find_all_possible_uids_for_rubbing(
        self,
        rub_name,
        mapping_path,
        transcription_csv_path=None,
        variant_table_path=None
    ):
        """
        Find all possible UIDs for a given rubbing from both transcription and variant positions.

        Args:
            rub_name: Rubbing identifier (e.g., "H2", "合11501", "合补6211", "花东34", "屯2414")
            mapping_path: Path to token-to-UID mapping JSON file
            transcription_csv_path: Path to Guoxue transcription CSV (optional)
            variant_table_path: Path to variant position table (optional)

        Returns:
            Set of all unique UIDs for the given rubbing
        """
        # Set default paths
        if transcription_csv_path is None:
            transcription_csv_path = 'data/国学大师/国学大师释文（过滤）.csv'
        if variant_table_path is None:
            variant_table_path = 'data/字头信息的补充材料/镜原字头信息对照表.csv'

        all_uids = set()
        normalized_name = self._normalize_rubbing_name(rub_name)

        # Source 1: Get UIDs from transcription
        transcription = self._get_transcription_by_rub_name(normalized_name, transcription_csv_path)
        if transcription:
            transcription_uids = self.find_all_possible_uids(transcription, mapping_path)
            all_uids.update(transcription_uids)

        # Source 2: Get UIDs from variant position table
        position_to_uids = self._build_position_to_uids_index(variant_table_path)
        variant_uids = position_to_uids.get(normalized_name, set())
        all_uids.update(variant_uids)

        return all_uids

if __name__ == "__main__":
    # 使用示例
    tokenizer = CustomTokenizer('国学大师词典.json')
    test_text = "戊午卜 𡧊（賓）鼎（貞） 王〔往〕 亡 才（在）"
    tokens, ids = tokenizer.tokenize(test_text)
    print("分词结果:", tokens)
    print("分词ID:", ids)

    # 测试反向编码
    reconstructed = tokenizer.detokenize(ids)
    print("反向编码结果:", reconstructed)

    # 测试过滤特殊字符
    filtered_tokens, filtered_ids = tokenizer.tokenize_and_filter(test_text)
    print("过滤后的分词:", filtered_tokens)
    print("过滤后的ID:", filtered_ids)