# 总结与风险链的共用执行器。先看调用方模板的 correction，再看这里的重试条件。任务链有独立 JSON 校验。
"""合并星期与业务校验，整条链最多重新生成一次。"""
import re

from src.llm.model import require_text


# 预编译常见中文星期表达式。非捕获组让 findall 保留完整限定词，例如“本周五前”。
_WEEKDAY = re.compile(r"(?:本|这|上上?|下下?)?(?:周|星期|礼拜)[一二三四五六日天](?:之?[前后]|以前|以后)?")


# 提取回答相对原文新增的星期表达，返回集合。长文风险和跨文档合并也用它检查局部证据。
def weekday_changes(source, answer):
    return set(_WEEKDAY.findall(answer)) - set(_WEEKDAY.findall(source))


# 接收可执行链和原文，返回检查后的正文。用集合差找回答新增的星期说法，不能检测日期遗漏或事件对调。
def invoke_document_chain(chain, content, check=None):
    source_dates = set(_WEEKDAY.findall(content))
    correction = ""
    # 两轮意味着首次生成加一次纠正机会。空正文和网络异常直接向上传播。
    for _ in range(2):
        message = chain.invoke({"content": content, "correction": correction})
        if message.response_metadata.get("done_reason") == "length":
            correction = "上次输出过长，请精简措辞，保留完整结构和依据。"
            changed = set()
            continue
        answer = require_text(message)
        # 例如原文只有“周五”，回答写“周五前”，差集留下后者。新提示仅供下一轮调用使用。
        changed = weekday_changes(content, answer)
        if not changed:
            # check 是调用方传来的函数。空字符串表示通过，非空提示会作为下一轮 correction 交给同一个模板。
            correction = check(answer) if check else ""
            if not correction:
                return answer
            continue
        allowed = "、".join(sorted(source_dates)) or "无"
        correction = (f"禁止沿用上次生成的错误日期：{'、'.join(sorted(changed))}。"
                      f"原文允许的完整星期表述只有：{allowed}。请逐字引用原句，不要添加前后缀。"
                      "风险描述、信息缺口与建议只写事项，不写星期。")
    if not changed:
        raise ValueError("输出校验失败，关键字段遗漏或建议不具体，请重试。")
    raise ValueError("生成结果改变了原文的星期表述，请重新生成。")
