# ChatService 的只读业务分支。先看 respond 如何确定单号，再跟进试算解析、采购工具与制度匹配。
"""业务对话仅重查星湾采购单和对应审批条款。历史回答、用户给出的金额均不能替代订单。"""
import re
from time import perf_counter
from unicodedata import normalize

from src.procurement.client import query_order
from src.service.policies import _value
from src.state.approval import policy_for

_ORDER = re.compile(r"(?<![A-Z0-9-])PO-[0-9]{4}(?![A-Z0-9-])", re.I)
_AMOUNT = re.compile(r"[0-9]+(?:\.[0-9]+)?万?|[零〇一二两三四五六七八九十百千万]+")
_POLICY = re.compile(r"审批|批准|签批|谁(?:来)?[批审]|谁负责|主管|经理|制度|依据|条款|规定|为什么|为何")
_HELP = "我能查询星湾采购单的实际金额、状态和审批依据。试试“查 PO-1001”，再问“如果降到9000元呢？”"
_INVALID = "请一次提供一个有效采购单号，格式为 PO- 加四位数字，例如 PO-1001。"


# 统一返回给调度器的字段。默认 guard 表示需要澄清或受限，明确答复才显式标为 final。
def _reply(answer, memory, reason="guard", order_id=None):
    return dict(answer=answer, memory=memory, order_id=order_id, reason=reason)


# 解析移除单号后的文本。无假设返回 None，合法总额返回整数元，有歧义则抛错要求用户澄清。
def _scenario(text):
    """只有明确假设或“那八千呢”式追问才使用替代金额。拒绝差额、范围和多金额。"""
    if not re.search(r"如果|假如|假设|若|降到|降低到|涨到|提高到|变成|试算|"
                     r"^(?:那|那么)?(?:是)?(?:\d+元|[一二两三四五六七八九十百千万]+元?)呢", text):
        return None
    # 仅去掉符合千分位形式的逗号，不能直接删除所有分隔符，否则两个金额可能被拼成一个。
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    amounts = [m[0] for m in _AMOUNT.finditer(cleaned)
               if m[0][0].isdigit() or len(m[0]) > 1 or cleaned[m.end():].startswith("元")]
    if len(amounts) != 1 or len(amounts[0]) > 15:
        raise ValueError
    if re.search(r"(?<=\d),(?=\d)|[-负%]|超过|以下|以上|不足|低于|高于|增加(?!到)|减少(?!到)|降低(?!到)|"
                 r"美元|欧元|万亿|小时|天后", cleaned):
        raise ValueError
    n = _value(amounts[0])
    if n != int(n):
        raise ValueError
    return int(n)


# 根据问题、旧记忆和可选快查单号构造回复与下一轮状态。on_event 用于记录真实工具调用。
def respond(question: str, memory: dict, order_id: str | None = None, on_event=None) -> dict:
    """外层负责会话隔离和 use_procurement。显式单号优先，快查带入的单号仅用于选择目标。"""
    # NFKC 统一全角等写法。单号先去重再剔除，避免把 PO 后的数字当成试算金额。
    q = normalize("NFKC", question.strip())
    ids = set(_ORDER.findall(q.upper()))
    rest = re.sub(r"\s+", "", _ORDER.sub("", q))
    # 用户输入了残缺单号时禁止回退到旧订单，即使界面仍带着旧选择。
    selected = (order_id or "").strip().upper()
    old = memory.get("order_id")
    blocked = {"blocked": selected} if selected else {}
    if len(ids) > 1 or re.search(r"(?<![a-z])po(?![a-z])|(?:采购单|订单|单号)[:：为是]*\d", rest, re.I):
        return _reply(_INVALID, blocked)
    if re.fullmatch(r"(?:你好|您好|嗨|hi|hello|帮助|你能做什么|你是谁|谢谢)[吗呀啊!？?。]*", rest, re.I) and not ids:
        return _reply(_HELP, memory, "final")

    # or 从左到右取第一个真值。blocked 避免错误输入后又悄悄回到快查选中的旧订单。
    key = next(iter(ids), None) or (selected if selected != memory.get("blocked") else None) or old
    context = memory if not ids and not selected and key == old else blocked
    if re.search(r"文档|知识库|上传|文件|文章|总结|提取|拆解|年假|报销|云川|库存|工资|天气|考勤", rest):
        return _reply("这里只查询星湾采购订单。请到「企业知识库」查询制度，或到「我的文档」查阅上传资料。", context)
    # 这里仅判断意图并提示入口，不触发 LangGraph 审批流程。
    if re.search(r"驳回|提交|发起|撤销|取消|删除|修改|更新|创建|审批一下|批准一下|审批通过|审批这|批准这|"
                 r"^(?:审批|批准|通过)(?:该|此|采购单|订单)|帮我批[了下]|直接批|"
                 r"(?:帮我|替我|给我|请|直接|立即|确认)(?:审批|批准|通过|把)|^(?:审批|批准|通过)[!。]*$", rest):
        return _reply("业务查询只读，没有提交或修改任何数据。请在「办事大厅」核对订单并手动操作。", context)
    if re.search(r"供应商|采购了|采购的是什么|采购内容|商品|物料|买了|数量|价格明细|单价|采购人|经办|下单|申请人|"
                 r"日期|时间|何时|多久|哪天|电话|地址|合同|发货|明细|历史|记录|谁已|谁批的|审批过|实际审批人|"
                 r"所有|全部|多少笔|统计|总金额|合计|列表", rest):
        return _reply("当前接口只提供单号、金额和源订单状态，可按制度查询审批岗位。其他信息无法确定。", context)
    try:
        hypothetical = _scenario(rest)
    except ValueError:
        return _reply("请提供一个明确的假设总金额（整数元），例如“如果降到9000元呢？”", context)
    if hypothetical is None and re.search(r"\d", rest):
        return _reply("订单请使用完整单号 PO- 加四位数字。试算请说“如果金额为9000元呢？”", blocked)
    if not key:
        return _reply("请先提供采购单号，例如 PO-1001，或从快速查询带入订单。", blocked)
    if not _ORDER.fullmatch(key):
        return _reply(_INVALID, blocked)
    if not (ids or hypothetical is not None or _POLICY.search(rest) or
            re.search(r"金额|状态|多少钱|进度|查询|订单|采购单|这笔|这单|实际|原本|原来|现在|当前", rest)):
        return _reply(_HELP, context)

    start = perf_counter()
    # 每轮重新读取订单，历史只提供定位条件。即使调用失败也通过回调留下这一跳的记录。
    row = query_order(key)
    if on_event:
        on_event(dict(name="lookup_purchase_order", args={"order_id": key}, result=row,
                      step=1, origin="application", elapsed_s=perf_counter()-start))
    if "error" in row:
        return _reply(row["message"], blocked)

    key, actual = row["order_id"], row["amount_yuan"]
    new = {"order_id": key}
    answer = f"采购单 **{key}** 实际金额为 **{actual} 元**，源订单状态为 **{row['status']}**。"
    # “那 PO-1002 呢”可以延续审批问题，但新订单绝不继承旧订单的假设金额。
    same_topic = memory.get("ask_policy") and re.fullmatch(r"(?:那么?)?呢[?。]*", rest)
    ask_policy = _POLICY.search(rest) or same_topic
    if hypothetical is None and ask_policy and not re.search(r"实际|原本|原来|现在|当前|真实", rest):
        hypothetical = context.get("hypothetical_yuan")
    if hypothetical is not None or ask_policy:
        new["ask_policy"] = True
        # 用 is not None 区分“未试算”和数值 0。条款只说明应由谁审批，不能推断谁已经批准。
        amount = hypothetical if hypothetical is not None else actual
        start = perf_counter()
        policy = policy_for(amount)
        if on_event:
            passage = {"source": policy["source"], "text": policy["evidence"]}
            on_event(dict(name="search_policy", args={"amount_yuan": amount, "hypothetical": hypothetical is not None},
                          result={"passages": [passage]}, step=2, origin="application", elapsed_s=perf_counter()-start))
        prefix = "按实际金额"
        if hypothetical is not None:
            new["hypothetical_yuan"] = hypothetical
            prefix = f"假设金额为 **{hypothetical} 元**（仅试算，未修改订单）"
        answer += f"\n\n{prefix}，应由 **{policy['approver']}** 审批。\n\n依据《{policy['source']}》：{policy['evidence']}"
    return _reply(answer, new, "final", key)
