# 先看 summary_checks 如何创建检查函数，再看 risk_check 直接检查文本；两者交给 document_output 的执行器调用。
"""仅拦截可以明确识别的遗漏和占位符。字符串匹配不能判断全部事实关系。"""
import re


# 总结链传入原文和关注点，返回一个可反复检查回答的闭包，方便纠正后沿用相同的核对依据。
def summary_checks(content, request):
    # 从原文提取明确要求的字段，避免把问题中未经证实的数字当成标准答案。
    fields = []
    if "负责人" in request:
        names = re.findall(r"负责人(?:为|是|[：:])\s*([\u4e00-\u9fff]{2,4})(?=[。，；、\s]|$)", content)
        fields.extend(dict.fromkeys(names))
    if "验收" in request:
        fields.extend(re.findall(r"(?:不高于|不超过|不得超过)\s*((?:千分之[一二三四五六七八九十]+|\d+(?:\.\d+)?[%‰]))", content))
    if re.search("时间|日期|改期", request):
        fields.extend(re.findall(r"(?:周|星期)[一二三四五六日天]", content))
    if re.search("经费|预算|金额", request):
        fields.extend(re.findall(r"[零一二三四五六七八九十百千万两\d.]+元", content))
    # 通过闭包访问 fields，按首次出现顺序去重。返回空串表示未发现缺项，未检查的内容仍可能有误。
    def check(answer):
        missing = [f for f in dict.fromkeys(fields) if f not in answer]
        return "请逐字保留原文中的这些字段值并解释其含义：" + "、".join(missing) if missing else ""
    return check


# 单批风险链用它初筛回答，返回纠正提示或空串。材料有限的指定答法可通过，常规答案要检查字段及建议。
def risk_check(answer):
    if "只能识别有限的潜在风险" in answer and "风险1" not in answer:
        return ""
    if not all(k in answer for k in ("原文依据", "影响", "信息缺口", "建议")):
        return "请补齐原文依据、影响、信息缺口、具体建议，证据不足时明确说明。"
    part = re.split(r"建议关注点|建议措施|建议[：:]", answer, maxsplit=1)[-1]
    actions = []
    for line in part.splitlines():
        # 去掉列表符号和编号再匹配空泛措辞，避免把“建议 1：跟进”当作具体措施。
        text = re.sub(r"^[\s*#\-\d.、：:]*", "", line)
        if not text:
            continue
        text = re.sub(r"^建议\s*\d*\s*[：:]?\s*", "", text)
        text = re.sub(r"风险\s*[一二三四五六七八九十\d]+|[\s*：:，。；、（）()]", "", text)
        if text in {"", "跟进", "关注", "处理", "持续跟进", "针对", "请跟进", "重点关注"}:
            return "每条建议都须明确动作和对象，例如核实缺失的具体材料，禁止只写风险编号或跟进编号。"
        actions.append(text)
    return "" if actions else "请提供可执行的具体建议。"
