# ChatService 先判断是否承接制度话题，再调用 resolve 生成检索条件，结果交给本地展示或制度 QA。
# 阅读时分清页面选定的企业范围 scope、问题实际指向的 company 与本次检索的 rows。
"""企业制度对话只沿用用户明确的条件，每一轮都从固定目录重新取证。"""
import re

from src.service import policies


# 记住金额的上下界，不能把“低于一万”存成“一万”。排除“两家公司”“一台电脑”等数量。
_MONEY = re.compile(
    r"(?:不超过|不低于|不少于|不小于|不高于|小于等于|大于等于|未满|不满|低于|小于|大于|"
    r"少于|不足|不到|至少|至多|超过|高于|达到|满|[<>]=?|[≤≥])?"
    r"(?:\d+(?:\.\d+)?万?|[零〇一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟]+)"
    r"(?:元|块)?(?:以上|以下|以内)?"
)
_BOTH = re.compile(r"两家|两个公司|两公司|各家|两边|不同企业|不同公司|各公司")
_NAME = re.compile(r"星湾|云川")
_OUTSIDE = re.compile(
    r"(?<![a-z])PO(?![a-z])|单号|订单状态|查单|库存数量|我的年假|上传|个人文档|所选文档|"
    r"我的订单|我的文档|这份文件|\.(?:md|txt|pdf)(?![a-z0-9_])|"
    r"(?:帮我|请|替我|我要)(?:直接)?(?:审批|通过|驳回|批准)|(?:发起|提交).{0,8}申请|"
    r"(?:审批|批准|通过|驳回)这[个张笔]|修改订单|审批一下|驳回订单", re.I
)
_ASK = {
    "采购": "采购单应由谁审批", "报销": "差旅报销应由谁审批",
    "培训": "培训签到表由谁保管", "仓库": "季度盘点表交给谁",
    "退货": "退货单由谁复核", "售后": "投诉登记在哪里",
}


# 从问题提取带比较条件的金额短语列表。借助单位或位数减少把普通数量识别成金额的情况。
def _amounts(q):
    q = re.sub(r"(?<=\d),(?=\d{3})", "", q)
    return [m[0] for m in _MONEY.finditer(q) if re.search(r"元|块|[百千万佰仟]|\d{3}", m[0])]


# 综合助手用上一轮结构化记忆判断当前问题能否接续。返回真只代表可承接，仍需重新查原文。
def continues(question: str, memory: dict) -> bool:
    """全局助手只接管明确的制度省略句，不能把无关新问题送进旧公司的制度库。"""
    if not memory or memory.get("category") not in _ASK:
        return False
    q = policies._normalize(question).strip("，,。！!？?")
    if not q or _OUTSIDE.search(q):
        return False
    amounts = _amounts(q)
    if amounts and memory["category"] not in {"采购", "报销"}:
        return False
    remainder = q
    # 在副本中逐个移除已识别金额，再检查剩余句子。fullmatch 要求整句符合追问模式。
    for value in amounts:
        remainder = remainder.replace(value, "", 1)
    remainder = re.sub(r"^(?:那么|那|如果|要是|假如|请问|换成|换到|换作|若|改为|改成|金额|只有|是|在|,)+",
                       "", remainder)
    if not amounts and remainder.endswith("呢") and remainder[:-1] in _ASK:
        return True
    return bool(re.fullmatch(
        r"(?:星湾|云川|另一家|另外一家|这?两家|两边)?(?:公司|企业)?(?:的话|的)?[,，]?"
        r"(?:应该|需要|应当)?(?:由谁审批|谁来审批|谁审批|谁批准|审批人|找谁|谁负责|"
        r"有哪些区别|有什么区别|有什么不同|差别|依据是什么|为什么|具体哪条|有何区别|"
        r"原文|电话|联系方式|邮箱)?(?:呢|吗|啊)?", remainder
    ) and (remainder.strip("呢吗啊") or amounts))


# 根据当前问句、旧记忆与可选企业筛选返回决策字典，调用方按 message 是否为空选择提示或答题。
def resolve(question: str, memory: dict, company: str = "") -> dict:
    """company 是页面的硬边界。memory 来自同一会话同一模块，不含模型回答。"""
    q = policies._normalize(question)
    # 页面范围一旦改变就丢弃旧条件，避免在新企业下沿用上一家的隐含主题和金额。
    previous = memory if memory and memory.get("scope", "") == company else {}
    result = dict(query=question, memory=previous, rows=[], message="")

    # 闭包在调用时读取 result，浅拷贝并覆盖 message。不同拦截点返回的是当时已经解析出的状态。
    def stop(message):
        return {**result, "message": message}

    if _OUTSIDE.search(q):
        return stop("这里仅查询企业制度。查单请到「业务查询」，办理审批请到「办事大厅」，个人资料请到「我的文档」。")
    names = set(_NAME.findall(q))
    both = bool(_BOTH.search(q)) or len(names) > 1
    # 集合差集检测范围外的企业名称，即使问题同时提到允许的企业也不能越界。
    if company and (company not in policies._COMPANIES or both or names - {company}):
        return stop(f"当前查询范围仅限{company}，请切换企业或选择全部企业后再问。")

    topics = [key for key, pattern in policies._TOPICS.items() if re.search(pattern, q)]
    follow = continues(q, previous)
    old_topic = previous.get("category", "")
    if not topics and follow:
        topics = [old_topic]
    if not topics:
        return stop("根据现有制度无法确定。请说明要咨询的主题，例如采购、报销、退货、仓库、培训或售后。")
    topic = topics[0] if len(topics) == 1 else ""
    name = company or next(iter(names), "")
    if both:
        name = ""
    elif "另一家" in q or "另外一家" in q:
        if company or not previous.get("company"):
            return stop("请明确企业名称，并确认当前企业范围。")
        # “另一家”依赖当前仅有两家演示企业。扩容后多个候选不能再靠取第一项消歧。
        name = next(n for n in policies._COMPANIES if n != previous["company"])
    elif not name and (follow or q.startswith(("那", "那么"))):
        name = previous.get("company", "")

    amounts = _amounts(q)
    amount = "、".join(amounts) or ("小额" if "小额" in q else "")
    # 仅同主题省略句沿用金额，例如从采购切到培训时不能继续应用金额条件。
    if follow and topic == old_topic and not amount:
        amount = previous.get("amount", "")
    if not {"采购", "报销"}.intersection(topics):
        amount = ""
    result["memory"] = dict(scope=company, company=name, category=topic, amount=amount)

    context = f"{name or '星湾和云川'} · {'、'.join(topics)}" + (f" · {amount}" if amount else "")
    if re.search(r"电话|手机|联系方式|邮箱|保存多久|保留多久|多少年|姓名|住址", q):
        return stop(f"现有{context}制度未提供所问信息，无法确定。")
    # 查询条件决定取回哪些制度，query 则给问答链理解本轮意图，两者用途不同。
    rows = policies.search("、".join(topics) + amount, name)
    if not rows:
        return stop(f"没有适用于「{context}」的制度原文，无法确定。")

    # 对“那八千呢”补齐询问对象。覆盖多个企业时明确交代缺口，避免套用另一家的审批规则。
    query = f"查询范围：{context}。本轮问题：{question}"
    if follow and topic:
        # 对省略金额换算单位，让小模型能直接对照条款里的阿拉伯数字。
        value = amount.removesuffix("元").removesuffix("块")
        if re.fullmatch(r"\d+(?:\.\d+)?万?|[零〇一二两三四五六七八九十百千万]+", value):
            query = f"{name or '星湾和云川'}的{topic}金额为{policies._value(value)}元，{_ASK[topic]}？请引用对应原文。"
        else:
            query += f"（承接上一轮：{_ASK[topic]}）"
    if not name:
        query += "请分企业回答，缺少对应制度的企业须明确说明无法确定，不可相互套用。"
    return {**result, "query": query, "rows": rows}
