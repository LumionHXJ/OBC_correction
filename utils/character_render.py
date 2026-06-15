import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - fallback for minimal environments
    tqdm = None


class CharacterRenderer:
    """汉字字体渲染器，用于生成字体图像"""

    def __init__(self, font_path: str, font_size: int = 256):
        self.font_path = font_path
        self.font_size = font_size
        self.font = ImageFont.truetype(font_path, font_size)

    def get_char_size(self, char: str) -> tuple:
        bbox = self.font.getbbox(char)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        return width, height, bbox

    def render(
        self,
        char: str,
        margin: int = -1,
        bg_color: str = 'white',
        text_color: str = 'black',
    ) -> Image.Image:
        char_width, char_height, bbox = self.get_char_size(char)

        img_width = max(1, char_width + margin * 2)
        img_height = max(1, char_height + margin * 2)

        img = Image.new('RGB', (img_width, img_height), color=bg_color)
        draw = ImageDraw.Draw(img)

        x = margin - bbox[0]
        y = margin - bbox[1]

        draw.text((x, y), char, font=self.font, fill=text_color)
        return img


def normalize_cell(value) -> str:
    if pd.isna(value):
        return ''
    return str(value).strip()


def safe_filename(value: str) -> str:
    return ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in value)


def iter_uid_variants(csv_path: Path):
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    for _, row in df.iterrows():
        uid = normalize_cell(row.get('uid'))
        variants = normalize_cell(row.get('异体字'))
        if not uid or not variants:
            continue
        yield uid, variants



def iter_uid_heads(csv_path: Path):
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    for _, row in df.iterrows():
        uid = normalize_cell(row.get('uid'))
        head = normalize_cell(row.get('字头'))
        if not uid or not head:
            continue
        yield uid, head



def render_variant_images(
    csv_path: Path,
    font_path: Path,
    output_dir: Path,
    font_size: int = 256,
) -> tuple[int, int]:
    renderer = CharacterRenderer(str(font_path), font_size=font_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    uid_variants = list(iter_uid_variants(csv_path))
    total_images = sum(len(variants) for _, variants in uid_variants)

    rendered_uid_count = 0
    rendered_image_count = 0

    uid_iter = uid_variants
    image_pbar = None
    if tqdm is not None:
        uid_iter = tqdm(uid_variants, desc='渲染 uid', unit='uid')
        image_pbar = tqdm(total=total_images, desc='渲染图片', unit='img')

    try:
        for uid, variants in uid_iter:
            uid_dir = output_dir / safe_filename(uid)
            uid_dir.mkdir(parents=True, exist_ok=True)

            for index, char in enumerate(variants, start=1):
                image = renderer.render(char)
                image_path = uid_dir / f'{index:03d}_U+{ord(char):X}.png'
                image.save(image_path)
                rendered_image_count += 1
                if image_pbar is not None:
                    image_pbar.update(1)

            rendered_uid_count += 1
    finally:
        if image_pbar is not None:
            image_pbar.close()

    return rendered_uid_count, rendered_image_count



def render_head_images(
    csv_path: Path,
    font_path: Path,
    output_dir: Path,
    font_size: int = 256,
) -> tuple[int, int]:
    renderer = CharacterRenderer(str(font_path), font_size=font_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    uid_heads = list(iter_uid_heads(csv_path))
    total_images = len(uid_heads)

    rendered_uid_count = 0
    rendered_image_count = 0

    uid_iter = uid_heads
    image_pbar = None
    if tqdm is not None:
        uid_iter = tqdm(uid_heads, desc='渲染 uid', unit='uid')
        image_pbar = tqdm(total=total_images, desc='渲染图片', unit='img')

    try:
        for uid, head in uid_iter:
            image = renderer.render(head)
            image_path = output_dir / f'{safe_filename(uid)}.png'
            image.save(image_path)
            rendered_uid_count += 1
            rendered_image_count += 1
            if image_pbar is not None:
                image_pbar.update(1)
    finally:
        if image_pbar is not None:
            image_pbar.close()

    return rendered_uid_count, rendered_image_count


def parse_args():
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DEFAULT_CSV_PATH = PROJECT_ROOT / 'data/字头信息的补充材料/镜原字头信息对照表.csv'
    DEFAULT_FONT_PATH = PROJECT_ROOT / 'data/Oracular-Inverted.ttf'
    DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data/variant_renders'
    DEFAULT_HEAD_OUTPUT_DIR = PROJECT_ROOT / 'data/head_renders'

    parser = argparse.ArgumentParser(description='按 uid 批量渲染异体字或字头并保存为图片')
    parser.add_argument('--csv-path', type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument('--font-path', type=Path, default=DEFAULT_FONT_PATH)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--head-output-dir', type=Path, default=DEFAULT_HEAD_OUTPUT_DIR)
    parser.add_argument('--font-size', type=int, default=256)
    parser.add_argument(
        '--mode',
        choices=('variants', 'head'),
        default='variants',
        help='variants: 渲染异体字；head: 渲染字头',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == 'head':
        rendered_uid_count, rendered_image_count = render_head_images(
            csv_path=args.csv_path,
            font_path=args.font_path,
            output_dir=args.head_output_dir,
            font_size=args.font_size,
        )
        print(f'已渲染 {rendered_uid_count} 个 uid 字头，共 {rendered_image_count} 张图片')
        print(f'输出目录: {args.head_output_dir}')
        return

    rendered_uid_count, rendered_image_count = render_variant_images(
        csv_path=args.csv_path,
        font_path=args.font_path,
        output_dir=args.output_dir,
        font_size=args.font_size,
    )
    print(f'已渲染 {rendered_uid_count} 个 uid，共 {rendered_image_count} 张图片')
    print(f'输出目录: {args.output_dir}')


if __name__ == '__main__':
    main()
