import re

def is_special_token(token):
    SPECIAL_TOKEN = ['又=（有祐）', '（陽）甲', '帚（婦）', '又（有）害', '※白（伯）', '亡※（害）']
    return token in SPECIAL_TOKEN

def breakdown_obc_token(token):
    """
    将 OBC token 分解为原始字符和注音部分。
    例如：'（禦）' -> ('', '禦')
    """
    match = re.match(r'(.*)（([^）]*)）', token)
    if match:
        return [m for m in (match.group(1), match.group(2)) if m not in ['□', '■', '※']]
    else:
        return [token] if token not in ['□', '■', '※'] else []
