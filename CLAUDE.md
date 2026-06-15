# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This project converts "国学大师" (Guoxue Dashi) transcriptions of Oracle bone characters to standardized UIDs. The conversion is performed in four stages:

1. **Stage 1**: Sentence matching using Hungarian algorithm for minimum cost assignment, followed by voting mechanism to establish token-to-UID mappings
2. **Stage 2**: Refines mappings using co-occurrence statistics between unmatched tokens and UIDs
3. **Stage 3 (Final)**: Infers mappings for remaining tokens by breaking them down and matching breakdown parts to known UIDs
4. **Stage 3 (Reverse Lookup)**: Iterative reverse lookup from UIDs to tokens - for each UID, finds rubbings containing that UID, identifies unmapped tokens (only if exactly one unknown token per rubbing), votes on candidates, and validates with coverage calculation

## Data Structure

```
data/                     # Symlink to external OBIMD dataset
raw_pdf_data/            # Symlink to raw PDF materials
converter/               # Main conversion tools
  ├── base_converter.py      # Base class with data loading utilities
  ├── converter_stage1.py    # Stage 1: Hungarian algorithm + voting
  ├── converter_stage2.py    # Stage 2: Co-occurrence statistics
  ├── converter_final.py      # Stage 3: Breakdown inference
  └── converter_stage3.py    # Stage 3: Iterative reverse lookup
scraper/                 # Oracular website scraper for variant positions
  ├── scraper.py         # Main scraper (Selenium-based)
  └── extract_variants.py # HTML parser for extracting variants
utils/                   # Utility modules
  ├── label_reader.py    # Reads JSON label data
  ├── tokenizer.py       # Longest-match tokenizer
  └── token_coverage.py  # Calculates token-UID coverage statistics
configs/                 # Model configurations
```

## Running the Converters

### Stage 1: Hungarian Algorithm + Voting

```bash
python converter/converter_stage1.py
```

Outputs (in `data/国学大师/`):
- `国学大师第一阶段topvote_coverage_gt_0.json` - Accepted mappings (coverage > 0)
- `国学大师第一阶段接受的token.csv` - Detailed analysis of accepted tokens
- `国学大师第一阶段剩余的token.csv` - Remaining tokens for manual review

### Stage 2: Co-occurrence Statistics

```bash
python converter/converter_stage2.py
```

Outputs (in `data/国学大师/`):
- `国学大师第二阶段映射结果.json` - Mappings after co-occurrence refinement
- `国学大师第二阶段共现详情.json` - Co-occurrence details
- `国学大师第二阶段coverage.csv` - Coverage analysis

### Stage 3: Breakdown Inference

```bash
python converter/converter_final.py
```

Outputs (in `data/国学大师/`):
- `国学大师第三阶段映射结果.json` - Final mappings after breakdown inference
- `国学大师第三阶段候选.json` - High-confidence candidates for manual review

### Stage 3: Iterative Reverse Lookup

```bash
python converter/converter_stage3.py
```

Core algorithm:
1. For each UID, find rubbings containing that UID
2. In those rubbings, find unmapped tokens (only votes if exactly ONE unknown token)
3. Vote on candidates
4. Validate with coverage calculation (only accept coverage > 0)
5. Iteratively add new mappings and repeat until no new mappings found

Outputs (in `data/国学大师/`):
- `国学大师反向查找映射结果.json` - New mappings discovered by reverse lookup
- `国学大师反向查找详情.json` - Detailed info including votes, coverage, positions
- `国学大师反向查找结果.csv` - CSV summary (token, uid, votes, coverage, etc.)
- `国学大师合并映射结果.json` - Combined mappings (Stage 2 + Stage 3)

## Running the Scraper

The scraper extracts variant character occurrence positions from the Oracular website.

### Single worker (default):
```bash
cd /data/huxingjian/workspace/OBC_correction/scraper
python scraper.py
```

### Multiple workers:
```bash
python scraper.py --workers 4
```

### Test single UID:
```bash
python scraper.py --test-uid hxfd7qqttz --skip-precheck
```

### Dry run (no writes):
```bash
python scraper.py --dry-run --limit 10
```

Progress is saved to `scraper/progress.json` and results to `scraper/镜原字头信息对照表.csv`.

## Key Classes and Algorithms

### Hungarian Algorithm for Minimum Cost Assignment
Used in `converter.py` (`_minimum_cost_assignment`, `_hungarian_min_cost_assignment`) to match sentences between Guoxue transcriptions and label data with minimal edit distance cost.

### Coverage Calculation
`TokenCoverageCalculator` calculates the overlap between token occurrence positions and UID variant positions, expressed as a ratio between 0 and 1. This is used to validate mapping confidence.

### Location Code Mapping
Position codes are normalized:
- `合` → `H`
- `合补` → `HB`
- `花东` → `HD`
- `屯` → `TN`

This mapping is defined in `utils/token_coverage.py` (`LOCATION_PREFIX_MAP`).

## Input Data Files

- `data/国学大师/国学大师释文（过滤）.csv` - Filtered Guoxue transcriptions
- `data/国学大师/国学大师词典.json` - Token vocabulary for tokenizer
- `data/国学大师/国学大师映射结果.json` - Known token-to-UID mappings (seed for Stage 1)
- `data/国学大师/国学大师第二阶段映射结果.json` - Mappings from Stage 2 (input for Stage 3)
- `data/label_proc.json` - Label data with UID sequences (via symlink)
- `data/字头信息的补充材料/镜原字头信息对照表.csv` - UID to variant position mapping

## Development Notes

- The tokenizer uses longest-match strategy, sorting vocabulary by length in descending order
- Sentence matching in Stage 1 has a length difference threshold (`MAX_LENGTH_DIFF_FOR_FULL_EDIT_DISTANCE = 12`) to limit edit distance computation
- Coverage calculation only considers positions that exist in both the transcription and the variant table (shared positions)
- The scraper uses Selenium headless Chrome; adjust `REQUEST_WAIT_SECONDS` and `WORKER_COOLDOWN_SECONDS` for rate limiting
- Stage 3 (Reverse Lookup) uses iterative refinement: each iteration discovers new mappings, adds them to known mappings, and repeats until no new mappings are found. This allows sequential discovery where one mapping enables finding others
- Reverse lookup only votes when exactly one unknown token exists in a rubbing, avoiding ambiguous situations with multiple unknown tokens
- Typical iteration results: Round 1 (1000+ mappings), Round 2 (200-300), Round 3-6 (1-10 each), Round 7 (0, terminates)
