# 制度浏览接口和对话分发共享此模块。先看 catalog 如何从演示数据建目录，再看 search 的筛选顺序。
"""内置企业制度的本地查询。返回原文和文件名，不读取上传库，也不调用模型。"""
import re
import unicodedata
from decimal import Decimal

from src.evaluation.dataset import DOCUMENTS


_TOPICS = {
    "采购": r"采购",
    "退货": r"退货|退单",
    "仓库": r"仓库|盘点",
    "培训": r"培训|签到表",
    "售后": r"售后|投诉",
    "报销": r"报销|差旅",
}
_COMPANIES = ("星湾", "云川")
_RULE = re.compile(r"制度|规定|规则|条款|审批|批准|签批|权限|门槛|流程|复核|保管|交给|登记|由谁|谁负责")


# 把 DOCUMENTS 的文件名到正文映射转成带企业和分类的记录列表，依赖示例企业名称恰为两个字。
def catalog() -> list[dict]:
    # 每条原文都以“公司名 + 主题 + 制度：”开头。目录只保存索引信息，不另抄一份业务答案。
    rows = []
    for source, text in DOCUMENTS.items():
        company = text[:2]
        category = text[2:].split("制度：", 1)[0]
        rows.append(dict(company=company, category=category, source=source, text=text))
    return rows


# 将全角等兼容字符归一并去掉空白，返回便于正则匹配的查询文本，保留制度原文不动。
def _normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


# 返回是否适合直接走制度查询的布尔值。先排除订单、文档和办理意图，再组合主题与规则词。
def is_policy_query(question: str) -> bool:
    """只识别独立的制度问题。订单、上下文追问、个人文档及办理动作留给原分发器。"""
    q = _normalize(question)
    if re.search(r"(?<![a-z])po(?![a-z])|订单|单号|查单|[这那该此上]一?[笔张个单]|它|状态|进度"
                 r"|上传|所选|选中|文档|资料|文件|文章|合同|纪要|(?<!企业)知识库|\.(?:txt|md|pdf)"
                 r"|总结|提炼|提取|拆解|风险|提交|发起|创建|修改|更新|办理|驳回|撤销|删除|批准这|通过这"
                 r"|审批一下|审批通过|(?:帮我|替我|给我|我要|请)(?:直接)?(?:审批|批准|通过|申请)", q, re.I):
        return False
    topic = any(re.search(pattern, q) for pattern in _TOPICS.values())
    enterprise = "企业知识库" in q or any(name in q for name in _COMPANIES)
    return bool((topic and (_RULE.search(q) or enterprise)) or
                (enterprise and re.search("制度|规定|条款", q)))


# 将已提取的数词解析为元。调用者先剥离“元”等单位，数字路径用 Decimal 避免浮点比较误差。
def _value(number):
    # 支持 1.2万、10000、壹万元、九千九百元。数额来自问题，仅用于筛选已有条款。
    if number[0].isdigit():
        return Decimal(number.removesuffix("万")) * (10000 if number.endswith("万") else 1)
    value = digit = 0
    for char in number.replace("两", "二"):
        n = int(unicodedata.numeric(char))
        if n < 10:
            digit = 10 * digit + n
        elif n == 10000:
            # 逗号两边并行赋值，右侧先用旧值计算。“万”作用于前面累计的小节，随后清零待处理数字。
            value, digit = (value + digit or 1) * n, 0
        else:
            value, digit = value + (digit or 1) * n, 0
    return value + digit


# 用三种结果表示筛选条件。True 只保留高档，False 只保留低档，None 表示不限定档位。
def _amount_band(q):
    """内置金额制度均以 10000 元为界。若问题覆盖两个区间，保留全部相关条款。"""
    q = re.sub(r"(?<=\d),(?=\d{3})", "", q)
    values = list(re.finditer(r"\d+(?:\.\d+)?万?|[零〇一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟]+", q))
    values = [m for m in values if q[m.end():].startswith("元") or len(m[0]) >= 3
              or m[0].endswith(("万", "千", "百"))]
    if not values and "小额" in q:
        return False
    if len(values) != 1:
        return None
    match = values[0]
    n = _value(match[0])
    before, after = q[:match.start()], q[match.end():].removeprefix("元")
    # “不超过一万”包含一万本身，可能覆盖两档。“低于一万”严格排除边界，只命中低档。
    if re.search(r"(不超过|不高于|小于等于|至多|<=|≤)$", before) or after.startswith(("以下", "以内")):
        return False if n < 10000 else None
    if re.search(r"(不低于|不少于|不小于|大于等于)$", before):
        return True if n >= 10000 else None
    if re.search(r"(不满|未满|不足|低于|少于|小于|不到|<)$", before):
        return False if n <= 10000 else None
    if re.search(r"(满|达到|高于|大于|超过|至少|>=?|≥)$", before) or after.startswith("以上"):
        return True if n >= 10000 else None
    return n >= 10000


# 返回符合企业、主题与金额约束的制度记录。空问句可浏览目录，无相关依据则返回空列表。
def search(question: str, company: str = "") -> list[dict]:
    """企业筛选与问题中点名的公司取交集。无公司限定时展示各家原文，避免默认套用星湾制度。"""
    q = _normalize(question)
    companies = {name for name in _COMPANIES if name in q}
    rows = [r for r in catalog() if (not company or r["company"] == company)
            and (not companies or r["company"] in companies)]
    if not q or q in _COMPANIES or q in ("制度", "全部", "企业制度"):
        return rows
    if re.search(r"电话|手机|联系|邮箱|多少年|保留多久|保存多久", q):
        return []
    topics = {name for name, pattern in _TOPICS.items() if re.search(pattern, q)}
    if not topics:
        if re.search("审批|签批|批准", q):
            topics = {"采购", "报销"}
        elif companies and re.search("有哪些制度|全部制度|制度清单|^(星湾|云川)(?:公司)?制度$", q):
            return rows
        else:
            return [r for r in rows if q in r["text"] or q in r["source"]]
    high = _amount_band(q)
    result = []
    for row in rows:
        if row["category"] not in topics:
            continue
        # 必须显式比较 None，否则低档的 False 也会跳过筛选。条款识别依赖演示原文固定措辞。
        if high is not None and row["category"] in {"采购", "报销"}:
            if high != ("满10000元" in row["text"]):
                continue
        result.append(row)
    return result
