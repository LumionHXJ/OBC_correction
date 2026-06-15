#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
判断字符是否是常见/常规字符（包括汉字、英文、数字、标点等）
排除PUA字符和特殊符号
"""


def is_regular_char(char):
    """
    判断单个字符是否是常见/常规字符
    
    包含：
    - CJK汉字（基本区+扩展A-H区）
    - 英文字母（大小写）
    - 数字
    - 常见标点符号
    - 常见符号
    
    排除：
    - PUA字符（私有使用区）
    - 控制字符
    - 特殊Unicode符号
    
    Args:
        char: 单个字符（字符串长度为1）
    
    Returns:
        bool: True表示是常见字符，False表示是非常规字符（如PUA字符）
    
    Example:
        >>> is_regular_char('人')
        True
        >>> is_regular_char('𪾏')
        True
        >>> is_regular_char('A')
        True
        >>> is_regular_char('1')
        True
        >>> is_regular_char(',')
        True
        >>> is_regular_char('򣹻')  # PUA字符
        False
    """
    if not isinstance(char, str) or len(char) != 1:
        raise ValueError("输入必须是单个字符")
    
    code_point = ord(char)
    
    # 定义常见字符的Unicode范围
    regular_ranges = [
        # CJK汉字区
        (0x4E00, 0x9FFF),    # CJK Unified Ideographs (基本区)
        (0x3400, 0x4DBF),    # CJK Extension A
        (0x20000, 0x2A6DF),  # CJK Extension B
        (0x2A700, 0x2B73F),  # CJK Extension C
        (0x2B740, 0x2B81F),  # CJK Extension D
        (0x2B820, 0x2CEAF),  # CJK Extension E
        (0x2CEB0, 0x2EBEF),  # CJK Extension F
        (0x30000, 0x3134F),  # CJK Extension G
        (0x31350, 0x323AF),  # CJK Extension H
        (0xF900, 0xFAFF),    # CJK Compatibility Ideographs
        (0x2F800, 0x2FA1F),  # CJK Compatibility Ideographs Supplement
        (0x2E80, 0x2EFF),    # CJK Radicals Supplement
        (0x2F00, 0x2FDF),    # Kangxi Radicals
        
        # 基本拉丁字母、数字、符号
        (0x0000, 0x007F),    # Basic Latin (ASCII)
        
        # 拉丁字母扩展
        (0x0080, 0x00FF),    # Latin-1 Supplement
        (0x0100, 0x017F),    # Latin Extended-A
        (0x0180, 0x024F),    # Latin Extended-B
        
        # 常见符号和标点
        (0x2000, 0x206F),    # General Punctuation
        (0x2070, 0x209F),    # Superscripts and Subscripts
        (0x20A0, 0x20CF),    # Currency Symbols
        (0x20D0, 0x20FF),    # Combining Diacritical Marks for Symbols
        (0x2100, 0x214F),    # Letterlike Symbols
        (0x2150, 0x218F),    # Number Forms
        (0x2190, 0x21FF),    # Arrows
        (0x2200, 0x22FF),    # Mathematical Operators
        (0x2300, 0x23FF),    # Miscellaneous Technical
        (0x2460, 0x24FF),    # Enclosed Alphanumerics
        (0x2500, 0x257F),    # Box Drawing
        (0x2580, 0x259F),    # Block Elements
        (0x25A0, 0x25FF),    # Geometric Shapes
        (0x2600, 0x26FF),    # Miscellaneous Symbols
        (0x2700, 0x27BF),    # Dingbats
        (0x27C0, 0x27EF),    # Miscellaneous Mathematical Symbols-A
        (0x27F0, 0x27FF),    # Supplemental Arrows-A
        (0x2800, 0x28FF),    # Braille Patterns
        (0x2900, 0x297F),    # Supplemental Arrows-B
        (0x2980, 0x29FF),    # Miscellaneous Mathematical Symbols-B
        (0x2A00, 0x2AFF),    # Supplemental Mathematical Operators
        (0x2B00, 0x2BFF),    # Miscellaneous Symbols and Arrows
        (0x2C60, 0x2C7F),    # Latin Extended-C
        (0x2C80, 0x2CFF),    # Coptic
        (0x2D00, 0x2D2F),    # Georgian Supplement
        (0x2D30, 0x2D7F),    # Tifinagh
        (0x2D80, 0x2DDF),    # Ethiopic Extended
        (0x2DE0, 0x2DFF),    # Cyrillic Extended-A
        (0x2E00, 0x2E7F),    # Supplemental Punctuation
        
        # CJK符号和标点
        (0x3000, 0x303F),    # CJK Symbols and Punctuation
        (0x3040, 0x309F),    # Hiragana
        (0x30A0, 0x30FF),    # Katakana
        (0x3100, 0x312F),    # Bopomofo
        (0x3130, 0x318F),    # Hangul Compatibility Jamo
        (0x3190, 0x319F),    # Kanbun
        (0x31A0, 0x31BF),    # Bopomofo Extended
        (0x31C0, 0x31EF),    # CJK Strokes
        (0x31F0, 0x31FF),    # Katakana Phonetic Extensions
        (0x3200, 0x32FF),    # Enclosed CJK Letters and Months
        (0x3300, 0x33FF),    # CJK Compatibility
        
        # 全角ASCII、片假名、半角片假名
        (0xFF00, 0xFFEF),    # Halfwidth and Fullwidth Forms
        
        # 其他常见字符
        (0xFE10, 0xFE1F),    # Vertical Forms
        (0xFE30, 0xFE4F),    # CJK Compatibility Forms
        (0xFE50, 0xFE6F),    # Small Form Variants
        (0xFE70, 0xFEFF),    # Arabic Presentation Forms-B
    ]
    
    for start, end in regular_ranges:
        if start <= code_point <= end:
            return True
    
    return False


def is_regular_cjk(char):
    """判断单个字符是否在常规汉字区内（CJK基本区+扩展A-H区）"""
    if not isinstance(char, str) or len(char) != 1:
        raise ValueError("输入必须是单个字符")
    
    code_point = ord(char)
    
    cjk_ranges = [
        (0x4E00, 0x9FFF),    # CJK Unified Ideographs (基本区)
        (0x3400, 0x4DBF),    # CJK Extension A
        (0x20000, 0x2A6DF),  # CJK Extension B
        (0x2A700, 0x2B73F),  # CJK Extension C
        (0x2B740, 0x2B81F),  # CJK Extension D
        (0x2B820, 0x2CEAF),  # CJK Extension E
        (0x2CEB0, 0x2EBEF),  # CJK Extension F
        (0x30000, 0x3134F),  # CJK Extension G
        (0x31350, 0x323AF),  # CJK Extension H
        (0xF900, 0xFAFF),    # CJK Compatibility Ideographs
        (0x2F800, 0x2FA1F),  # CJK Compatibility Ideographs Supplement
        (0x2E80, 0x2EFF),    # CJK Radicals Supplement
        (0x2F00, 0x2FDF),    # Kangxi Radicals
    ]
    
    for start, end in cjk_ranges:
        if start <= code_point <= end:
            return True
    
    return False


# 测试代码
if __name__ == "__main__":
    # 测试用例
    test_cases = [
        ('人', True),      # 基本区汉字
        ('𪾏', True),      # 扩展C区汉字
        ('卣', True),      # 基本区汉字
        ('凵', True),      # 基本区汉字
        ('A', True),       # 英文字母
        ('a', True),       # 英文字母
        ('1', True),       # 数字
        ('0', True),       # 数字
        (',', True),       # 标点符号
        ('。', True),      # 中文标点
        ('，', True),      # 中文标点
        ('！', True),      # 中文标点
        ('？', True),      # 中文标点
        ('「', True),      # 中文引号
        ('」', True),      # 中文引号
        ('（', True),      # 中文括号
        ('）', True),      # 中文括号
        (' ', True),       # 空格
        ('\t', True),      # 制表符
        ('\n', True),      # 换行符
        ('-', True),       # 连字符
        ('_', True),       # 下划线
        ('/', True),       # 斜杠
        ('\\', True),      # 反斜杠
        (':', True),       # 冒号
        (';', True),       # 分号
        ('"', True),       # 引号
        ("'", True),       # 单引号
        ('(', True),       # 括号
        (')', True),       # 括号
        ('[', True),       # 方括号
        (']', True),       # 方括号
        ('{', True),       # 花括号
        ('}', True),       # 花括号
        ('<', True),       # 尖括号
        ('>', True),       # 尖括号
        ('=', True),       # 等号
        ('+', True),       # 加号
        ('*', True),       # 乘号
        ('%', True),       # 百分号
        ('$', True),       # 美元符号
        ('@', True),       # @符号
        ('&', True),       # &符号
        ('#', True),       # #符号
        ('^', True),       # ^符号
        ('~', True),       # ~符号
        ('`', True),       # `符号
        ('|', True),       # |符号
        ('򣹻', False),     # PUA/非常规字符
        ('󾣃', False),     # PUA字符
        ('󿃝', False),     # PUA字符
    ]
    
    print("测试 is_regular_char 函数:")
    print("-" * 50)
    
    all_passed = True
    for char, expected in test_cases:
        result = is_regular_char(char)
        status = "✓" if result == expected else "✗"
        if result != expected:
            all_passed = False
        # 显示不可见字符的转义形式
        char_display = repr(char) if char.isspace() or ord(char) < 32 else f"'{char}'"
        print(f"{status} is_regular_char({char_display}) = {result} (期望: {expected})")
    
    print("-" * 50)
    if all_passed:
        print("所有测试通过！")
    else:
        print("有测试未通过，请检查！")
