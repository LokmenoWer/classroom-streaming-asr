"""Deterministic classroom semantic completeness, boundary, and term-risk rules."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CompletenessResult:
    status: str  # "complete" | "incomplete" | "ambiguous"
    reason: str
    confidence: float = 1.0
    should_withhold_period: bool = False


@dataclass(frozen=True)
class BoundaryDecision:
    action: str  # "continue_join" | "new_sentence" | "wait"
    retract_period: bool = False
    insert_period: bool = False
    reason: str = ""
    merged_text: str | None = None


@dataclass(frozen=True)
class PauseContinuationDecision:
    merge: bool
    reason: str = ""


@dataclass(frozen=True)
class TermRiskInfo:
    has_risk: bool
    has_number: bool
    has_negation: bool
    domain_terms: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


_OPEN_TAIL_PUNCT = set("，,、；;：:（(【[「『“\"‘'—–-")
_HARD_TERMINAL_PUNCT = set("！？!?")
_PERIOD_CHARS = set("。.")
_CLOSING_WRAPPERS = set("”’\"'）)】]」』")

_ABBREVIATIONS = (
    "e.g.", "i.e.", "etc.", "vs.", "mr.", "mrs.", "ms.", "dr.", "prof.", "fig.", "no.", "st.",
)

# Multi-char suffixes that reliably indicate an incomplete trailing clause.
_DANGLING_MULTI = (
    "也就是说", "换句话说", "换言之", "第一个条件是", "第二个条件是", "第三个条件是",
    "条件是", "结论是", "公式是", "答案是", "结果是", "方法是", "步骤是", "定义是",
    "特点是", "性质是", "目的是", "问题是", "关键是", "重点是", "难点是", "区别是",
    "关系是", "原因是", "意思是", "值是", "范围是", "主要是", "通常是", "首先是",
    "其次是", "最后是", "也就是", "是因为", "是由于", "指的是", "表示为", "定义为",
    "分解为", "转化为", "相当于", "类似于", "意味着", "看作", "视为", "记作",
    "比如", "例如", "譬如", "以及", "或者", "并且", "而且", "不仅", "不但",
    "虽然", "尽管", "即使", "因为", "由于", "如果", "假如", "假设", "只要",
    "只有", "除非", "无论", "不管", "既然", "为了", "关于", "对于", "至于",
    "根据", "按照", "通过", "除了", "包括", "等于", "叫做", "称为",
    "但是我们不", "我们不", "实际上", "其实", "甚至", "准备", "正在", "已经",
    "即将", "非常", "比较", "特别",
)

# Single-char dangling words (with exceptions checked below).
_DANGLING_SINGLE = set("的地得把被在对从向往到于与和跟及或但而若因为是让使将给由朝比按连不没很更最")

_MEI_VERB_EXCEPTIONS = ("淹没", "沉没", "湮没", "出没", "吞没", "覆没", "埋没", "隐没")
_GENG_EXCEPTIONS = ("变更", "打更", "三更", "五更")
_ZUI_EXCEPTIONS = ("之最",)

_DI_NOUN_EXCEPTIONS = (
    "土地", "场地", "各地", "地方", "天地", "实地", "原地", "阵地", "基地", "工地",
    "草地", "湿地", "山地", "平地", "高地", "盆地", "陆地", "极地", "目的地", "根据地",
    "余地", "田地", "质地", "境地", "腹地", "营地", "圣地",
)
_DE_VERB_EXCEPTIONS = ("值得", "记得", "舍得", "晓得", "懂得", "免得", "显得")
_ZAI_EXCEPTIONS = ("存在", "所在", "自在", "外在", "内在", "实在", "泛在", "现在", "不在")
_DUI_EXCEPTIONS = ("不对", "很对", "答对", "说对", "全对", "都对", "算对", "写对", "绝对", "相对", "一对", "反对", "配对", "核对", "面对")
_HE_EXCEPTIONS = ("求和", "总和", "之和", "的和", "平方和", "立方和", "部分和", "温和", "饱和", "和谐", "协和", "和平", "中和", "总合")
_BI_EXCEPTIONS = ("之比", "占比", "百分比", "对比", "比例", "同比", "环比", "正比", "反比", "类比", "配比", "公比", "速比")
_YU_EXCEPTIONS = ("参与", "给予", "赋予")
_WEI_EXCEPTIONS = ("行为", "作为", "人为", "所为", "修为")
_XIANG_EXCEPTIONS = ("方向", "倾向", "偏向", "导向", "取向", "动向", "趋向", "反向", "正向", "轴向", "切向", "法向", "径向")
_DAO_EXCEPTIONS = ("得到", "做到", "提到", "达到", "收到", "回到", "来到", "报道", "报到", "签到", "周到", "独到", "办到", "想到", "用到", "算到")

# Complete 是...的 / copula predicate exceptions ending in 的.
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?]+")
_CLEFT_CLAUSE_SPLIT_RE = re.compile(r"[，,；;：:]")
_CLEFT_COPULA_RE = re.compile(
    r"(?:^|[\u4e00-\u9fffA-Za-z0-9])"
    r"(?:不是|也是|都是|就是|还是|其实是|确实是|肯定是|一定是|通常是|一般是|主要是|显然是|恰恰是|正是|总是|却是|才是|仍是|是)"
    r"(?P<pred>[^，,；;。！？!?]{1,28})的$"
)
_BARE_DEGREE_BEFORE_DE_RE = re.compile(r"(?:非常|比较|特别|十分|极其|相当|挺|很|最|更)$")
_VERBAL_CLEFT_END_RE = re.compile(
    r"(?:换来|出来|下来|上来|回来|过来|过去|进去|下去|起来|得到|拿到|学到|看到|听到|找到|做到|达到|"
    r"形成|造成|引起|导致|产生|决定|确定|证明|推导|构成|组成|提出|总结|规定|要求|定义|发生|存在|"
    r"穿[^，,。]{1,4}|吃[^，,。]{1,4}|用[^，,。]{1,4}|做|干|写|说|讲|画|算|买|给|留|打|走|来|去|过|成|完|掉|住)的$"
)
_DANGLING_ADVERB_TAIL_RE = re.compile(
    r"(?:^|[，,；;。！？!?])[^，,。！？!?]{0,4}(?<![很太不更最挺蛮够真])直接$"
)
_MODIFIER_HEAD_DETERMINER_RE = re.compile(
    r"^(?:一个|一种|某个|某一个|这个|那个|这些|那些|一些|许多|很多|几个|一道|几道|一套|一项|一类|一种关于|关于|对于)"
)
_ADJECTIVAL_PRED_END_RE = re.compile(
    r"(?:对|错|正确|错误|连续|不连续|成立|不成立|相等|不等|唯一|不唯一|可行|不可行|"
    r"合法|有效|无效|存在|不存在|可能|不可能|必须|必要|一样|相同|不同|正|负|零|"
    r"奇|偶|有界|无界|可导|不可导|可积|不可积|单调|递增|递减|凸|凹|真|假|等价|"
    r"对应|相关|独立|固定|恒定|确定|不确定|清晰|清楚|简单|复杂|合理|不合理|重要|"
    r"关键|显然|明显|一样|一致|不一致|对称|不对称|收敛|发散|光滑|封闭|开放|有限|"
    r"无限|正交|线性|非线性|一样|很好|很大|很小|不错|可以|不行|没问题|足够|"
    r"这样|那样|如此|用来[^，,。]{1,8})的$"
)
_DEGREE_PRED_RE = re.compile(
    r"(?:很|非常|挺|蛮|够|还算|比较|相当|特别|十分|极其|确实|真的|的确|相当)[\u4e00-\u9fff]{1,6}的$"
)
_DANGLING_SHI_EXCEPTIONS = ("就是", "不是")  # handled carefully below

# Incomplete subordinate clause lead-in without a closing main clause.
_UNCLOSED_LEAD_RE = re.compile(
    r"^(?:如果|假如|假设|只要|只有|除非|无论|不管|虽然|尽管|即使|不仅|不但)"
)
_CLOSING_CORRELATIVE_RE = re.compile(
    r"(?:[，,].*(?:那么|就|才|所以|因此|于是|但是|可是|然而|却|仍然|依然|还是|而且|并且|也|都))"
)
_JIRAN_UNCLOSED_RE = re.compile(r"^既然")
_JIRAN_CORRELATIVE_RE = re.compile(r"(?:[，,].*(?:那么|就|那))")
_SOFT_UNCLOSED_LEAD_RE = re.compile(r"^(?:因为|由于)")
_SOFT_CORRELATIVE_RE = re.compile(r"(?:[，,].*(?:所以|因此|于是|那么|就|导致|说明|表明|证明))")
_TRAILING_LOCATIVE_FRAME_RE = re.compile(
    r"(?<![现存自外内实])在[^，,。！？!?]{1,12}[中上下里内]$"
)

# Ambiguous open predicate ending in a bare demonstrative + noun phrase.
_AMBIGUOUS_OPEN_TAIL_RE = re.compile(
    r"(?:这|那|该|某)(?:一?[个些种条道项组类套页章节题步点])"
    r"(?:函数|图像|方程|定理|公式|性质|条件|结论|定义|概念|问题|例子|例题|题目|"
    r"区间|序列|数列|矩阵|向量|集合|变量|参数|系数|表达式|不等式|积分|导数|极限|"
    r"级数|证明|步骤|方法|思路|部分|点|值|数|项|图|表|式子|关系|模型|算法|结构|"
    r"对象|类型|模块|协议|接口)$"
)
_AMBIGUOUS_YIXIA_RE = re.compile(r"(?:看一下|看下|算一下|求一下|写一下|想一下|讲一下|说一下|试一下)$")

_DANGLING_EN_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "if", "because", "although", "though",
    "while", "when", "since", "unless", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "about", "as", "into", "is", "are", "was", "were", "be", "been",
    "being", "that", "which", "who", "whom", "whose", "this", "these", "those",
    "very", "such", "than", "then",
})

# Boundary continuation / new sentence patterns.
_CONT_PREFIX_RE = re.compile(
    r"^(?:[，,、；;：:）)】\]」』”’]|"
    r"的(?!确|确是|确不)|"
    r"得(?!到|出|知|分)|"
    r"地(?!方|区|址|球|点|图|震|面|理|带|位)|"
    r"之(?!前|后|间|中|外|内|一|类))"
)
_CONT_PHRASE_PREFIX_RE = re.compile(
    r"^(?:以及|或者|还是|而且|并且|等于|叫做|称为|意味着|满足|位于|属于|大于|小于|不等于|"
    r"在.{0,10}(?:上|内|处|时|中|里|附近|领域))"
)
_NEW_SENTENCE_PREFIX_RE = re.compile(
    r"^(?:它|他|她|它们|他们|她们|这|那|这里|那里|这个|那个|这些|那些|"
    r"所以|因此|于是|那么|然后|接着|但是|可是|然而|不过|另外|同时|此外|"
    r"下面|接下来|现在|我们|大家|同学们|首先|其次|最后|因为|如果|虽然|尽管|"
    r"第[一二三四五六七八九十\d]+[题步条个点章节页]|"
    r"比如|例如|注意|显然|可见|总之|综上|换句话说|也就是说)"
)
_AMBIGUOUS_EXT_PREFIX_RE = re.compile(
    r"^(?:在|上|里|中|处|时|附近|方面|范围|里面|外面|左边|右边|上面|下面|前面|后面|内部|外部|之内|之外)"
)

_TOPIC_SHIFT_RE = re.compile(
    r"^(?:接下来(?:我们)?|下面(?:我们)?|下一[题步节章页个]|下个|下一个(?:问题|例题|知识点)?|"
    r"现在(?:我们)?|再来看|换一?[道个]题|回到|刚才|总结一下|最后(?:我们)?|"
    r"好[，,。!！]?(?:下面|接下来|我们来看|我们开始|请看|翻到|打开)|"
    r"请看|大家看|打开第|翻到第|翻开第|看第[一二三四五六七八九十\d]+[题页章节]|"
    r"OK\b|Okay\b|Alright\b|So next\b|Next problem\b|Moving on\b)",
    re.I,
)
_NON_CONTINUATION_RE = re.compile(
    r"^(?:不好意思|抱歉|对不起|刚才说到|说到哪|重新来|重新讲|休息|听得到吗|能听到吗|"
    r"听见吗|有问题吗|懂了吗|明白了吗|记好了|记下来|先暂停|继续上课|同学们|"
    r"能听懂了吗|能听懂了吧|听懂了吗|听懂了吧|听明白了吗|听清楚了吗|明白没有|懂没有|对不对|是不是|好不好|行不行)"
)
# An explicit sentence break before addressing the class, checking comprehension
# or summarizing should not be undone by a short acoustic window.
_CLASSROOM_TURN_RE = re.compile(
    r"^(?:[好嗯啊哎诶][，,\s]*)?(?:各位同学|同学们|大家注意|接下来我们|下面我们|"
    r"这就是|总结一下|总而言之|综上所述|(?:现在)?(?:能)?听(?:明白|清楚|懂|见|到)了?[吗吧]|"
    r"明白了吗|懂了吗|有问题吗)"
)
_QUESTION_LEAD_RE = re.compile(r"(?:为什么|为何|怎么|如何)[^，,。！？!?]{1,16}(?<![吗呢吧呀啊])(?:？|\?)$")
_QUESTION_PREDICATE_RE = re.compile(
    r"^(?:[嗯呃啊][，,\s]*)?(?:被|叫做|称为|等于|满足|属于|才能|能够)"
)
_PAUSE_CONT_PREFIX_RE = re.compile(
    r"^(?:[，,、；;：:]|"
    r"的(?!确|确是)|地(?!方|区|址|球|点)|得(?!到|出|知)|"
    r"在|对|于|从|到|向|往|与|和|及|或|把|被|让|使|将|由|比|为|是|有|无|"
    r"不|没|能|会|可|就|才|那么|则|所以|因此|于是|并且|而且|但是|可是|然而|"
    r"依然|仍然|也|都|还|连续|可导|可积|单调|递增|递减|收敛|发散|成立|等于|"
    r"大于|小于|正|负|零|奇|偶|无限|无穷|有界|无界|唯一)"
)

# Domain term extraction helpers.
_CONTEXT_STOPWORDS = frozenset({
    "中文", "课堂", "准确", "转写", "老师", "原话", "请", "使用", "常见", "术语",
    "课程", "内容", "以下", "包括", "注意", "标点", "输出", "直接", "不要", "解释",
    "等等", "以及", "这个", "那个", "这些", "那些", "我们", "大家", "他们", "它们",
    "今天", "下面", "接下来", "现在", "刚才", "然后", "因为", "所以", "如果", "那么",
    "但是", "虽然", "可以", "能够", "需要", "必须", "应该", "就是", "也就是", "不是",
    "没有", "一个", "一些", "一种", "什么", "怎么", "这里", "那里", "首先", "其次",
    "最后", "例如", "比如", "关于", "对于", "根据", "按照", "通过", "为了", "时候",
    "问题", "答案", "例子", "例题", "题目", "部分", "方面", "情况", "方法", "步骤",
    "东西", "意思", "地方", "老师原话", "准确转写", "中文课堂",
})
_TERM_QUOTED_RE = re.compile(r"[《“\"'‘（(]([^》”\"'’）)]{2,8})[》”\"'’）)]")
_TERM_BAD_INNER_RE = re.compile(r"[。，、！？；：,.!?;:\n\r]|什么|为什么|怎么|哪|吗|呢|吧|谁")
# Chinese characters are Unicode word characters, so \b misses “用Python写”.
_EN_TERM_RE = re.compile(r"(?<!\w)[A-Za-z](?:[\w-]*\w|\+\+|#)(?!\w)", re.ASCII)
_EN_STOPWORDS = frozenset({
    "the", "and", "for", "with", "this", "that", "from", "have", "has", "had",
    "been", "were", "was", "are", "is", "be", "will", "would", "could", "should",
    "what", "when", "where", "which", "who", "how", "why", "about", "into", "just",
    "also", "very", "some", "more", "most", "like", "know", "okay", "ok", "yeah",
    "yes", "no", "not", "but", "can", "all", "any", "one", "two", "you", "your",
    "our", "his", "her", "its", "they", "them", "their", "then", "than", "only",
    "even", "back", "after", "before", "first", "last", "next", "make", "take",
    "give", "over", "under", "such", "both", "each", "much", "many", "does", "did",
    "well", "good", "look", "here", "there", "now", "out", "off", "use", "let",
    "may", "might", "shall", "must", "too", "yet", "still", "because", "while",
    "although", "though", "unless", "until", "since", "between", "through",
    "right", "really", "actually", "basically", "already", "always", "never",
    "same", "other", "another", "again", "very", "quite", "rather",
})
_CONFIG_TERM_LIST_RE = re.compile(r"(?:术语|关键词|专有名词|词汇|terms?|keywords?)[：:]\s*([^\n。；;]+)", re.I)
_ZH_DOMAIN_EXACT_RE = re.compile(
    r"(?:导数|积分|极限|级数|斜率|切线|零点|区间|序列|数列|梯度|概率|方差|期望|"
    r"递归|并发|线程|进程|指针|哈希|回调|协议|接口|异步|同步|函数|方程|矩阵|向量|"
    r"集合|模型|算子|正则|特征值|行列式|幂函数|多项式|不等式|微分|极值|拐点|定义域|值域)"
)
_DANGLING_PREP_PRONOUN_RE = re.compile(
    r"(?:把|被|将|让|使|对|向|往|给|从|由|跟|和|与)"
    r"(?:它|他|她|这|那|我|你|它们|他们|她们|这个|那个|这些|那些)$"
)

# Risk detection regexes.
_NUMBER_RISK_RE = re.compile(
    r"(?:[+\-−负]?(?:\d+(?:\.\d+)?|\.\d+)[%％]?|"
    r"百分之[零〇一二两三四五六七八九十百千万亿]+(?:点[零〇一二三四五六七八九]+)?|"
    r"负[零〇一二两三四五六七八九十百千万亿]+(?:点[零〇一二三四五六七八九]+)?|"
    r"[零〇一二两三四五六七八九十百千万亿]+点[零〇一二三四五六七八九]+|"
    r"[零〇一二两三四五六七八九十百千万亿]+分之[零〇一二两三四五六七八九十百千万亿]+|"
    r"(?:(?<=等于)|(?<=答案是)|(?<=结果是))[零〇一二两三四五六七八九十百千万亿]+(?=[，,。！？!?；;\s]|$)|"
    r"第[零〇一二两三四五六七八九十百千万亿]+[页章节题步项条个次])"
)
_NEGATION_RISK_RE = re.compile(
    r"(?:并非|不是|没有|不能|不会|不可|不等于|不存在|不成立|不连续|不可导|不同|不对|"
    r"无解|无关|非零|非负|非正|非空|未曾|未能|未满|未定义|"
    r"(?<!并)非(?!常|凡|洲|得)|"
    r"不(?!仅|但|管|论|过|妨|然|错)|"
    r"没(?!事)|"
    r"无(?!论|疑|须|非|妨)|"
    r"未|别)"
)

_NORM_PUNCT_STRIP_RE = re.compile(r"[。，、！？；：,!?;:\"'“”‘’（）()【】\[\]《》—–…·\s]+")
_NON_DECIMAL_DOT_RE = re.compile(r"\.(?!\d)")
_TERMINAL_SPLIT_RE = re.compile(r"([。！？!?]+)")
_ASCII_ALNUM_END_RE = re.compile(r"[A-Za-z0-9]$")
_ASCII_ALNUM_START_RE = re.compile(r"^[A-Za-z0-9]")
_MODIFIER_RISK = re.compile(r"[负禁勿莫否免]|至多|至少|超过|大于|小于|等于|低于|高于|允许|必须|应当")
_ANY_NUMERAL_RE = re.compile(r"\d+(?:\.\d+)?%?|[零〇一二两三四五六七八九十百千万亿]+")
SPOKEN_FILLERS = "呃嗯啊哦哎"
_STRIP_FILLERS = str.maketrans("", "", SPOKEN_FILLERS)


def _join_text(left: str, right: str) -> str:
    left_s = left.rstrip()
    right_s = right.lstrip()
    if not left_s:
        return right_s
    if not right_s:
        return left_s
    if _ASCII_ALNUM_END_RE.search(left_s) and _ASCII_ALNUM_START_RE.match(right_s):
        return f"{left_s} {right_s}"
    return f"{left_s}{right_s}"


def _ends_with_abbreviation(text: str) -> bool:
    lower = text.rstrip().lower()
    return lower.endswith(_ABBREVIATIONS)


def strip_provisional_period(text: str) -> str:
    """Strip a trailing machine-inserted period while keeping ?/!/decimals/abbreviations."""
    stripped = text.rstrip()
    if not stripped:
        return ""
    if stripped.endswith("。"):
        return stripped.rstrip("。").rstrip()
    if stripped.endswith(".") and not _ends_with_abbreviation(stripped):
        # Do not strip ellipsis "..."
        if stripped.endswith(".."):
            return stripped
        # Avoid stripping a decimal point like "3." inside incomplete float;
        # strip a normal sentence-final dot (including after "3.14.").
        return stripped[:-1].rstrip()
    return stripped


def _is_complete_cleft_de(clause: str) -> bool:
    if not clause.endswith("的"):
        return False
    match = _CLEFT_COPULA_RE.search(clause)
    if match:
        pred = match.group("pred").strip()
        if not pred:
            return False
        if _MODIFIER_HEAD_DETERMINER_RE.match(pred):
            return False
        if _BARE_DEGREE_BEFORE_DE_RE.search(pred):
            return False
        if _ADJECTIVAL_PRED_END_RE.search(clause) or _VERBAL_CLEFT_END_RE.search(clause):
            return True
        if _DEGREE_PRED_RE.search(clause):
            return True
        # General short copula cleft such as "这是我们昨天学的" or "它不是这样做的"
        if len(pred) <= 10 and "的" not in pred:
            return True
        return False
    if _MODIFIER_HEAD_DETERMINER_RE.match(clause):
        return False
    if _DEGREE_PRED_RE.search(clause):
        return True
    return False


def _has_meaningful_content(text: str) -> bool:
    return any(c.isalnum() for c in text)


def assess_completeness(text: str) -> CompletenessResult:
    """Classify a clause/utterance as complete, incomplete, or ambiguous."""
    stripped = (text or "").strip()
    if not stripped or not _has_meaningful_content(stripped):
        return CompletenessResult(
            status="incomplete",
            reason="empty",
            confidence=1.0,
            should_withhold_period=True,
        )

    last_char = stripped[-1]
    if last_char in _OPEN_TAIL_PUNCT:
        return CompletenessResult(
            status="incomplete",
            reason="trailing_open_punctuation",
            confidence=1.0,
            should_withhold_period=True,
        )

    if last_char in _HARD_TERMINAL_PUNCT:
        return CompletenessResult(
            status="complete",
            reason="explicit_terminal_punctuation",
            confidence=1.0,
            should_withhold_period=False,
        )

    core = strip_provisional_period(stripped)
    if not core or not _has_meaningful_content(core):
        return CompletenessResult(
            status="incomplete",
            reason="empty",
            confidence=1.0,
            should_withhold_period=True,
        )

    if core[-1] in _OPEN_TAIL_PUNCT:
        return CompletenessResult(
            status="incomplete",
            reason="trailing_open_punctuation",
            confidence=1.0,
            should_withhold_period=True,
        )

    # Split on sentence delimiters FIRST, then clause delimiters, so we inspect
    # the actual trailing sentence/clause of a multi-sentence segment.
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(core) if s.strip()]
    last_sentence = sentences[-1] if sentences else core
    last_clause = _CLEFT_CLAUSE_SPLIT_RE.split(last_sentence)[-1].strip() or last_sentence

    # 1. Complete 是...的 cleft predicate check BEFORE single-char dangling 的 check.
    if last_clause.endswith("的") and _is_complete_cleft_de(last_clause):
        # Watch for unclosed subordinate lead-ins like "既然它是连续的" / "因为它是连续的"
        if _JIRAN_UNCLOSED_RE.match(last_sentence) and not _JIRAN_CORRELATIVE_RE.search(last_sentence):
            return CompletenessResult(
                status="incomplete",
                reason="unclosed_jiran_lead_in",
                confidence=0.88,
                should_withhold_period=True,
            )
        if _SOFT_UNCLOSED_LEAD_RE.match(last_sentence) and not _SOFT_CORRELATIVE_RE.search(last_sentence):
            return CompletenessResult(
                status="ambiguous",
                reason="unclosed_causal_lead_in",
                confidence=0.55,
                should_withhold_period=True,
            )
        if _UNCLOSED_LEAD_RE.match(last_sentence) and not _CLOSING_CORRELATIVE_RE.search(last_sentence):
            return CompletenessResult(
                status="incomplete",
                reason="unclosed_conditional_lead_in",
                confidence=0.85,
                should_withhold_period=True,
            )
        return CompletenessResult(
            status="complete",
            reason="cleft_de_predicate",
            confidence=0.95,
            should_withhold_period=False,
        )

    # 2. Multi-char dangling connectors / introducers / copulas / adverbs / auxiliaries.
    for token in _DANGLING_MULTI:
        if last_clause.endswith(token):
            return CompletenessResult(
                status="incomplete",
                reason=f"dangling_{token}",
                confidence=0.95,
                should_withhold_period=True,
            )

    if _DANGLING_ADVERB_TAIL_RE.search(last_clause):
        return CompletenessResult(
            status="incomplete",
            reason="dangling_直接",
            confidence=0.9,
            should_withhold_period=True,
        )

    # 3. Single-char dangling function words / negations / degree adverbs with lexical exceptions.
    tail_char = last_clause[-1]
    if tail_char in _DANGLING_SINGLE:
        skip = False
        if tail_char == "地" and last_clause.endswith(_DI_NOUN_EXCEPTIONS):
            skip = True
        elif tail_char == "得" and last_clause.endswith(_DE_VERB_EXCEPTIONS):
            skip = True
        elif tail_char == "在" and last_clause.endswith(_ZAI_EXCEPTIONS):
            skip = True
        elif tail_char == "对" and last_clause.endswith(_DUI_EXCEPTIONS):
            skip = True
        elif tail_char == "和" and last_clause.endswith(_HE_EXCEPTIONS):
            skip = True
        elif tail_char == "比" and last_clause.endswith(_BI_EXCEPTIONS):
            skip = True
        elif tail_char == "与" and last_clause.endswith(_YU_EXCEPTIONS):
            skip = True
        elif tail_char == "为" and last_clause.endswith(_WEI_EXCEPTIONS):
            skip = True
        elif tail_char == "向" and last_clause.endswith(_XIANG_EXCEPTIONS):
            skip = True
        elif tail_char == "到" and last_clause.endswith(_DAO_EXCEPTIONS):
            skip = True
        elif tail_char == "没" and last_clause.endswith(_MEI_VERB_EXCEPTIONS):
            skip = True
        elif tail_char == "更" and last_clause.endswith(_GENG_EXCEPTIONS):
            skip = True
        elif tail_char == "最" and last_clause.endswith(_ZUI_EXCEPTIONS):
            skip = True
        elif tail_char == "是" and len(last_clause) <= 2 and last_clause in _DANGLING_SHI_EXCEPTIONS:
            skip = True
        if not skip:
            return CompletenessResult(
                status="incomplete",
                reason=f"dangling_{tail_char}",
                confidence=0.92,
                should_withhold_period=True,
            )

    # 3b. Dangling ba/bei/preposition + bare pronoun ("把它", "对它").
    if _DANGLING_PREP_PRONOUN_RE.search(last_clause):
        return CompletenessResult(
            status="incomplete",
            reason="dangling_prep_pronoun",
            confidence=0.9,
            should_withhold_period=True,
        )

    # 3c. Trailing prepositional/locative frame without predicate ("我们在平型关大捷中").
    if _TRAILING_LOCATIVE_FRAME_RE.search(last_clause):
        return CompletenessResult(
            status="incomplete",
            reason="trailing_locative_frame",
            confidence=0.82,
            should_withhold_period=True,
        )

    # 4. English trailing function word.
    en_match = re.search(r"([A-Za-z]+)$", last_clause)
    if en_match and en_match.group(1).lower() in _DANGLING_EN_WORDS:
        return CompletenessResult(
            status="incomplete",
            reason=f"dangling_en_{en_match.group(1).lower()}",
            confidence=0.9,
            should_withhold_period=True,
        )

    # 4b. Unclosed 既然... lead-in without correlative (那么/就/那).
    if (_JIRAN_UNCLOSED_RE.match(last_sentence) or _JIRAN_UNCLOSED_RE.match(last_clause)) and not _JIRAN_CORRELATIVE_RE.search(last_sentence):
        return CompletenessResult(
            status="incomplete",
            reason="unclosed_jiran_lead_in",
            confidence=0.88,
            should_withhold_period=True,
        )

    # 5. Unclosed conditional / correlative clauses ("如果这个函数").
    if (_UNCLOSED_LEAD_RE.match(last_sentence) or _UNCLOSED_LEAD_RE.match(last_clause)) and not _CLOSING_CORRELATIVE_RE.search(last_sentence):
        return CompletenessResult(
            status="incomplete",
            reason="unclosed_conditional_lead_in",
            confidence=0.88,
            should_withhold_period=True,
        )

    # 6. Soft unclosed causal lead-ins ("因为这个函数连续").
    if (_SOFT_UNCLOSED_LEAD_RE.match(last_sentence) or _SOFT_UNCLOSED_LEAD_RE.match(last_clause)) and not _SOFT_CORRELATIVE_RE.search(last_sentence):
        return CompletenessResult(
            status="ambiguous",
            reason="unclosed_causal_lead_in",
            confidence=0.55,
            should_withhold_period=True,
        )

    # 7. Ambiguous open noun-phrase predicate ("我们先看这个函数").
    if _AMBIGUOUS_OPEN_TAIL_RE.search(last_clause) or _AMBIGUOUS_YIXIA_RE.search(last_clause):
        return CompletenessResult(
            status="ambiguous",
            reason="open_noun_phrase_tail",
            confidence=0.5,
            should_withhold_period=True,
        )

    return CompletenessResult(
        status="complete",
        reason="complete_clause",
        confidence=0.9,
        should_withhold_period=False,
    )


def normalize_words(text: str) -> str:
    """Ignore prose punctuation and case, retaining decimals, signs and operators."""
    lowered = _NON_DECIMAL_DOT_RE.sub("", (text or "").lower())
    return _NORM_PUNCT_STRIP_RE.sub("", lowered)


def _boundary_from_relisten(
    prev_clean: str,
    next_clean: str,
    relisten_joined_text: str,
    had_period: bool,
) -> BoundaryDecision | None:
    prev_anchor = normalize_words(prev_clean)[-6:]
    next_anchor = normalize_words(next_clean)[:6]
    if not prev_anchor or not next_anchor:
        return None
    norm_full, orig_indices = normalize_words_with_offsets(relisten_joined_text)

    # Try longest matching anchors down to 2 chars.
    for p_len in range(len(prev_anchor), 1, -1):
        p_sub = prev_anchor[-p_len:]
        p_pos = norm_full.find(p_sub)
        if p_pos < 0:
            continue
        p_end_norm = p_pos + p_len
        for n_len in range(len(next_anchor), 1, -1):
            n_sub = next_anchor[:n_len]
            n_pos = norm_full.find(n_sub, p_end_norm)
            if n_pos < 0 or n_pos - p_end_norm > 6:
                continue
            start_orig = orig_indices[p_end_norm - 1] + 1
            end_orig = orig_indices[n_pos]
            between = relisten_joined_text[start_orig:end_orig]
            if any(ch in "。！？.!?\n" for ch in between):
                return BoundaryDecision(
                    action="new_sentence",
                    retract_period=False,
                    insert_period=not had_period,
                    reason="relisten_split",
                    merged_text=None,
                )
            return BoundaryDecision(
                action="continue_join",
                retract_period=had_period,
                insert_period=False,
                reason="relisten_continuous",
                merged_text=relisten_joined_text.strip(),
            )
    return None


def decide_boundary(
    prev_text: str,
    next_text: str,
    *,
    pause_seconds: float = 0.0,
    relisten_joined_text: str | None = None,
) -> BoundaryDecision:
    """Decide whether next_text continues prev_text or starts a new sentence."""
    prev_raw = (prev_text or "").rstrip()
    next_raw = (next_text or "").lstrip()
    if not prev_raw or not next_raw:
        return BoundaryDecision(action="wait", reason="empty_side")

    had_period = prev_raw.endswith(("。", ".")) and not _ends_with_abbreviation(prev_raw)
    prev_clean = strip_provisional_period(prev_raw)
    next_clean = next_raw.lstrip("，,、 ")

    if not prev_clean or not next_clean:
        return BoundaryDecision(action="wait", reason="empty_side")

    # Respect explicit hard terminal punctuation (?, !).
    prev_unwrapped = prev_raw.rstrip("”’\"'）)】]」』 \t")
    # A model can end the chunk between the subject and predicate of
    # “为什么…被称为…？”. Let acoustic evidence resolve that narrow case.
    split_question = _QUESTION_LEAD_RE.search(prev_unwrapped) and _QUESTION_PREDICATE_RE.match(next_clean)
    if prev_unwrapped and prev_unwrapped[-1] in _HARD_TERMINAL_PUNCT and not split_question:
        return BoundaryDecision(
            action="new_sentence",
            retract_period=False,
            insert_period=False,
            reason="prev_hard_terminal",
        )

    if prev_unwrapped.endswith(("。", ".")) and _CLASSROOM_TURN_RE.match(next_clean):
        return BoundaryDecision(action="new_sentence", reason="classroom_turn")

    # Prefer direct evidence from cross-boundary audio re-listening.
    if relisten_joined_text and relisten_joined_text.strip():
        relisten_decision = _boundary_from_relisten(
            prev_clean, next_clean, relisten_joined_text, had_period
        )
        if relisten_decision is not None:
            return relisten_decision

    # Unambiguous continuation particle / suffix at the start of next_text
    # (e.g., "我们先看这个函数。" + "的图像" -> continue_join).
    if _CONT_PREFIX_RE.match(next_raw):
        return BoundaryDecision(
            action="continue_join",
            retract_period=had_period,
            insert_period=False,
            reason="next_starts_with_continuation",
            merged_text=_join_text(prev_clean, next_raw),
        )

    prev_comp = assess_completeness(prev_clean)

    if prev_comp.status == "incomplete":
        if _TOPIC_SHIFT_RE.match(next_clean) or _NON_CONTINUATION_RE.match(next_clean):
            return BoundaryDecision(
                action="new_sentence",
                retract_period=False,
                insert_period=False,
                reason="topic_shift_or_meta_after_incomplete",
            )
        return BoundaryDecision(
            action="continue_join",
            retract_period=had_period,
            insert_period=False,
            reason="prev_incomplete",
            merged_text=_join_text(prev_clean, next_raw),
        )

    if prev_comp.status == "ambiguous":
        if _CONT_PHRASE_PREFIX_RE.match(next_clean):
            return BoundaryDecision(
                action="continue_join",
                retract_period=had_period,
                insert_period=False,
                reason="ambiguous_continuation_phrase",
                merged_text=_join_text(prev_clean, next_raw),
            )
        if _NEW_SENTENCE_PREFIX_RE.match(next_clean):
            return BoundaryDecision(
                action="new_sentence",
                retract_period=False,
                insert_period=not had_period,
                reason="next_starts_new_sentence",
            )
        if pause_seconds < 1.5 and _AMBIGUOUS_EXT_PREFIX_RE.match(next_clean):
            return BoundaryDecision(
                action="continue_join",
                retract_period=had_period,
                insert_period=False,
                reason="ambiguous_tail_extended",
                merged_text=_join_text(prev_clean, next_raw),
            )
        return BoundaryDecision(
            action="new_sentence",
            retract_period=False,
            insert_period=not had_period,
            reason="ambiguous_resolved_as_split",
        )

    return BoundaryDecision(
        action="new_sentence",
        retract_period=False,
        insert_period=not had_period,
        reason="prev_complete",
    )


def decide_pause_continuation(
    pre_pause_text: str,
    post_pause_text: str,
    *,
    user_closed_boundary: bool = False,
) -> PauseContinuationDecision:
    """Decide whether post-pause speech should merge into an incomplete pre-pause clause."""
    if user_closed_boundary:
        return PauseContinuationDecision(merge=False, reason="user_closed_boundary")

    pre_raw = (pre_pause_text or "").rstrip()
    post_raw = (post_pause_text or "").lstrip()
    if not pre_raw or not post_raw:
        return PauseContinuationDecision(merge=False, reason="empty")

    if pre_raw[-1] in _HARD_TERMINAL_PUNCT or pre_raw.endswith("\n"):
        return PauseContinuationDecision(merge=False, reason="explicit_boundary")

    if _TOPIC_SHIFT_RE.match(post_raw):
        return PauseContinuationDecision(merge=False, reason="topic_shift")

    if _NON_CONTINUATION_RE.match(post_raw):
        return PauseContinuationDecision(merge=False, reason="non_continuation_meta")

    pre_comp = assess_completeness(pre_raw)
    if pre_comp.status != "incomplete":
        return PauseContinuationDecision(merge=False, reason=f"pre_pause_{pre_comp.status}")

    if _PAUSE_CONT_PREFIX_RE.match(post_raw):
        return PauseContinuationDecision(merge=True, reason="incomplete_pre_pause_continuation")

    return PauseContinuationDecision(merge=False, reason="ambiguous_post_pause")


def extract_domain_terms(context: str) -> list[str]:
    """Extract only high-signal domain terms and technical tokens from context text."""
    if not context or not context.strip():
        return []

    seen: set[str] = set()
    terms: list[str] = []

    def _add(raw_term: str):
        term = raw_term.strip(" \t\r\n。，、！？；：,.!?;:\"'“”‘’《》()（）[]【】")
        if len(term) < 2:
            return
        lower = term.lower()
        if term in _CONTEXT_STOPWORDS or lower in _CONTEXT_STOPWORDS or lower in _EN_STOPWORDS:
            return
        key = lower if term.isascii() else term
        if key not in seen:
            seen.add(key)
            terms.append(term)

    # 1. Short quoted/bracketed terms (<= 8 chars, no punctuation or question words inside).
    for match in _TERM_QUOTED_RE.finditer(context):
        candidate = match.group(1).strip()
        if 2 <= len(candidate) <= 8 and not _TERM_BAD_INNER_RE.search(candidate):
            _add(candidate)

    # 2. English identifiers/acronyms/terms (excluding stopwords).
    for match in _EN_TERM_RE.finditer(context):
        _add(match.group(0))

    # 3. Explicit curated Chinese domain terms only (never arbitrary 2-8 char chunks or noisy suffixes).
    for match in _ZH_DOMAIN_EXACT_RE.finditer(context):
        _add(match.group(0))

    return terms


def extract_configured_domain_terms(context: str) -> list[str]:
    """Extract domain terms from user-configured context, including explicit term lists."""
    terms = extract_domain_terms(context)
    if not context or not context.strip():
        return terms
    seen = {t.lower() if t.isascii() else t for t in terms}
    for match in _CONFIG_TERM_LIST_RE.finditer(context):
        raw_list = match.group(1)
        for piece in re.split(r"[、,，/]+", raw_list):
            term = piece.strip(" \t\r\n。，、！？；：,.!?;:\"'“”‘’《》()（）[]【】")
            if 2 <= len(term) <= 12 and not _TERM_BAD_INNER_RE.search(term):
                lower = term.lower()
                if term in _CONTEXT_STOPWORDS or lower in _CONTEXT_STOPWORDS or lower in _EN_STOPWORDS:
                    continue
                key = lower if term.isascii() else term
                if key not in seen:
                    seen.add(key)
                    terms.append(term)
    return terms


def normalize_words_with_offsets(text: str) -> tuple[str, list[int]]:
    """Same punctuation policy as normalize_words, with offsets for acoustic anchors."""
    norm_chars: list[str] = []
    orig_indices: list[int] = []
    for idx, ch in enumerate(text):
        if not ch.isalnum() and (
            _NORM_PUNCT_STRIP_RE.match(ch) or _NON_DECIMAL_DOT_RE.match(text, idx)
        ):
            continue
        lower = ch.lower()
        norm_chars.append(lower)
        # A Unicode lowercase conversion may expand one character (e.g. İ).
        orig_indices.append(idx)
        if len(lower) > 1:
            orig_indices.extend([idx] * (len(lower) - 1))
    return "".join(norm_chars), orig_indices


def _find_anchor_matches(
    source_norm: str, target_norm: str, *, min_len: int = 3
) -> list[tuple[int, int, int]]:
    """Return maximal exact matches (src_start, tgt_start, length) with length >= min_len."""
    if len(source_norm) < min_len or len(target_norm) < min_len:
        return []
    tgt_index: dict[str, list[int]] = {}
    for j in range(len(target_norm) - min_len + 1):
        gram = target_norm[j:j + min_len]
        tgt_index.setdefault(gram, []).append(j)
    matches: list[tuple[int, int, int]] = []
    seen_diags: set[tuple[int, int]] = set()
    for i in range(len(source_norm) - min_len + 1):
        gram = source_norm[i:i + min_len]
        positions = tgt_index.get(gram)
        if not positions:
            continue
        for j in positions:
            # Skip non-left-maximal seeds on the same diagonal.
            if i > 0 and j > 0 and source_norm[i - 1] == target_norm[j - 1]:
                continue
            length = min_len
            while (
                i + length < len(source_norm)
                and j + length < len(target_norm)
                and source_norm[i + length] == target_norm[j + length]
            ):
                length += 1
            key = (i, j)
            if key not in seen_diags:
                seen_diags.add(key)
                matches.append((i, j, length))
    return matches


def _is_internal_terminal_punct(bridge: str, idx: int) -> bool:
    ch = bridge[idx]
    if ch in "。！？!?":
        return any(c.isalnum() for c in bridge[idx + 1:])
    if ch == ".":
        prev_ch = bridge[idx - 1] if idx > 0 else ""
        next_ch = bridge[idx + 1] if idx + 1 < len(bridge) else ""
        if prev_ch.isdigit() and next_ch.isdigit():
            return False
        if prev_ch == "." or next_ch == ".":
            return False
        if _ends_with_abbreviation(bridge[:idx + 1]):
            return False
        return any(c.isalnum() for c in bridge[idx + 1:])
    return False


def patch_boundary_from_relisten(
    prev_text: str,
    next_text: str,
    relisten_text: str,
) -> tuple[str, str, bool] | None:
    """Surgically patch the boundary between prev_text and next_text using focused relisten_text.

    Locates >= 3 normalized-char anchors in the last ~40 chars of prev_text and first ~40 chars
    of next_text, preferring anchors separated by >= 2 chars from the cut so clipped/mispunctuated
    tokens fall inside the replaced bridge. Returns (new_prev, new_next, changed) or None.
    """
    if not prev_text or not next_text or not relisten_text:
        return None
    prev_raw = prev_text.rstrip()
    next_raw = next_text.lstrip()
    relisten_clean = relisten_text.strip()
    if not prev_raw or not next_raw or not relisten_clean:
        return None

    # Inspect tail ~40 chars of prev_text and head ~40 chars of next_text.
    prev_offset = max(0, len(prev_raw) - 44)
    prev_tail = prev_raw[prev_offset:]
    next_head_end = min(len(next_raw), 44)
    next_head = next_raw[:next_head_end]

    prev_norm, prev_map_local = normalize_words_with_offsets(prev_tail)
    prev_map = [prev_offset + idx for idx in prev_map_local]
    next_norm, next_map = normalize_words_with_offsets(next_head)
    rel_norm, rel_map = normalize_words_with_offsets(relisten_clean)

    if len(prev_norm) < 3 or len(next_norm) < 3 or len(rel_norm) < 6:
        return None

    left_matches = _find_anchor_matches(prev_norm, rel_norm, min_len=3)
    right_matches = _find_anchor_matches(next_norm, rel_norm, min_len=3)
    if not left_matches or not right_matches:
        return None

    # Pick the best (left_anchor, right_anchor) pair.
    best_score: float | None = None
    best_pair: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int]] | None = None
    # Each element: (p_start, r_start, effective_len) where for left/right we trim overly long
    # anchors only after scoring so we never overwrite distant unaffected text.
    for lp_start, lr_start, l_len in left_matches:
        lp_end = lp_start + l_len
        # Effective start in prev: prefer keeping anchor close enough to cut (<= 14 chars before end).
        l_anchor_len = min(l_len, 8)
        eff_lp_end = lp_end
        # If left anchor runs all the way to the cut and has room to pull back 2-4 chars, keep it
        # in the bridge so cut-adjacent punctuation/chars get corrected too.
        if l_len >= 5 and len(prev_norm) - lp_end == 0:
            pullback = min(3, l_len - 3)
            eff_lp_end = lp_end - pullback
        eff_lp_start = max(lp_start, eff_lp_end - l_anchor_len)
        eff_lr_start = lr_start + (eff_lp_start - lp_start)
        eff_lr_end = lr_start + (eff_lp_end - lp_start)
        eff_l_len = eff_lp_end - eff_lp_start
        if eff_l_len < 3:
            continue

        left_gap = len(prev_norm) - eff_lp_end
        if left_gap > 24:
            continue

        for np_start, nr_start, n_len in right_matches:
            np_end = np_start + n_len
            # Right anchor must start strictly later in relisten_text than left anchor ends
            # (or at least after eff_lr_start + eff_l_len).
            eff_np_start = np_start
            if n_len >= 5 and np_start == 0:
                push = min(3, n_len - 3)
                eff_np_start = np_start + push
            n_anchor_len = min(np_end - eff_np_start, 8)
            eff_np_end = eff_np_start + n_anchor_len
            eff_nr_start = nr_start + (eff_np_start - np_start)
            eff_nr_end = nr_start + (eff_np_end - np_start)
            eff_n_len = eff_np_end - eff_np_start
            if eff_n_len < 3:
                continue

            if eff_nr_start < eff_lr_end:
                continue
            right_gap = eff_np_start
            if right_gap > 24:
                continue

            prev_consumed = len(prev_norm) - eff_lp_start
            next_consumed = eff_np_end
            expected_bridge = prev_consumed + next_consumed
            actual_bridge = eff_nr_end - eff_lr_start

            # Bridge length sanity check to prevent large deletions or hallucinations.
            if actual_bridge < max(eff_l_len + eff_n_len, int(expected_bridge * 0.55)):
                continue
            if actual_bridge > int(expected_bridge * 1.65) + 4:
                continue
            if abs(actual_bridge - expected_bridge) > max(6, int(expected_bridge * 0.5)):
                continue

            # Scoring: reward anchor length, healthy 2-12 char gap from cut, tight length ratio,
            # and left/right anchor positions near the start/end of the cut window.
            score = (eff_l_len + eff_n_len) * 2.0
            if 2 <= left_gap <= 14:
                score += 6.0
            elif left_gap == 1:
                score += 2.0
            elif left_gap == 0:
                score -= 2.0 if len(prev_norm) >= 8 else 0.0
            else:
                score -= (left_gap - 14) * 0.5

            if 2 <= right_gap <= 14:
                score += 6.0
            elif right_gap == 1:
                score += 2.0
            elif right_gap == 0:
                score -= 2.0 if len(next_norm) >= 8 else 0.0
            else:
                score -= (right_gap - 14) * 0.5

            score -= abs(actual_bridge - expected_bridge) * 0.8
            # Mild preference for keeping bridge compact (avoid rewriting extra unaffected text).
            score -= (prev_consumed + next_consumed) * 0.1

            if best_score is None or score > best_score:
                best_score = score
                best_pair = (
                    (eff_lp_start, eff_lr_start, eff_l_len),
                    (eff_np_start, eff_nr_start, eff_n_len),
                    (np_start, nr_start),
                )

    if best_pair is None:
        return None

    (lp_start, lr_start, l_len), (np_start, nr_start, n_len), (raw_np_start, raw_nr_start) = best_pair
    nr_end = nr_start + n_len
    np_end = np_start + n_len

    prev_orig_start = prev_map[lp_start]
    next_orig_end = next_map[np_end - 1] + 1
    rel_orig_start = rel_map[lr_start]
    rel_orig_end = rel_map[nr_end - 1] + 1

    bridge = relisten_clean[rel_orig_start:rel_orig_end]
    if not bridge:
        return None

    # Estimated cut index inside bridge (in normalized chars relative to lr_start).
    prev_consumed = len(prev_norm) - lp_start
    expected_bridge = prev_consumed + np_end
    cut_ratio = prev_consumed / max(1, expected_bridge)
    cut_orig_est = cut_ratio * len(bridge)

    # Case A: bridge contains internal terminal punctuation (。/！/？, not at very end).
    terminal_candidates: list[int] = []
    for idx in range(len(bridge) - 1):
        if _is_internal_terminal_punct(bridge, idx):
            if any(c.isalnum() for c in bridge[:idx]):
                terminal_candidates.append(idx)

    split_idx: int | None = None
    if terminal_candidates:
        best_term = min(terminal_candidates, key=lambda idx: abs((idx + 1) - cut_orig_est))
        end = best_term + 1
        while end < len(bridge) and bridge[end] in "。！？!?":
            end += 1
        while end < len(bridge) and bridge[end] in _CLOSING_WRAPPERS:
            end += 1
        if any(c.isalnum() for c in bridge[end:]):
            split_idx = end

    # Case B: no internal terminal punctuation -> split after internal comma/semicolon near middle,
    # else split right before the right anchor with NO trailing period on new_prev.
    if split_idx is None:
        comma_candidates: list[int] = []
        for idx in range(len(bridge) - 1):
            if bridge[idx] in "，；、,;":
                if any(c.isalnum() for c in bridge[:idx]) and any(c.isalnum() for c in bridge[idx + 1:]):
                    if abs((idx + 1) - cut_orig_est) <= max(10, int(len(bridge) * 0.38)):
                        comma_candidates.append(idx)
        if comma_candidates:
            best_comma = min(comma_candidates, key=lambda idx: abs((idx + 1) - cut_orig_est))
            split_idx = best_comma + 1
        else:
            # Prefer the true start of next_text's matched head (when np_start==0 was pushed)
            # so continuous Case B retraction splits cleanly at the original segment boundary.
            cand_nr = raw_nr_start if (raw_np_start == 0 and raw_nr_start > lr_start) else nr_start
            right_anchor_orig_in_bridge = rel_map[cand_nr] - rel_orig_start
            if (
                0 < right_anchor_orig_in_bridge < len(bridge)
                and any(c.isalnum() for c in bridge[:right_anchor_orig_in_bridge])
                and any(c.isalnum() for c in bridge[right_anchor_orig_in_bridge:])
            ):
                split_idx = right_anchor_orig_in_bridge
            else:
                return None

    bridge_left = bridge[:split_idx].rstrip()
    bridge_right = bridge[split_idx:].lstrip()
    if not any(c.isalnum() for c in bridge_left) or not any(c.isalnum() for c in bridge_right):
        return None

    # In Case B (no terminal punct), ensure bridge_left never keeps a stray trailing period.
    if not terminal_candidates and bridge_left.endswith(("。", ".")) and not _ends_with_abbreviation(bridge_left):
        bridge_left = strip_provisional_period(bridge_left)
        if not any(c.isalnum() for c in bridge_left):
            return None

    new_prev = prev_raw[:prev_orig_start] + bridge_left
    new_next = bridge_right + next_raw[next_orig_end:]

    # Final sanity guard on combined normalized length.
    old_total_norm = len(normalize_words(prev_raw)) + len(normalize_words(next_raw))
    new_total_norm = len(normalize_words(new_prev)) + len(normalize_words(new_next))
    if old_total_norm > 0:
        if new_total_norm < int(old_total_norm * 0.7) or new_total_norm > int(old_total_norm * 1.35) + 4:
            return None

    changed = (new_prev != prev_raw) or (new_next != next_raw)
    return (new_prev, new_next, changed)


def check_term_risk(
    text: str, domain_terms: Iterable[str] | None = None
) -> TermRiskInfo:
    """Flag numbers, negations, and matching domain terms in a segment."""
    content = text or ""
    has_number = bool(_NUMBER_RISK_RE.search(content))
    has_negation = bool(_NEGATION_RISK_RE.search(content))

    matched_terms: list[str] = []
    if domain_terms:
        lower_content = content.lower()
        for term in domain_terms:
            if not term:
                continue
            if term.isascii():
                if re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", lower_content, re.ASCII):
                    matched_terms.append(term)
            elif term in content:
                matched_terms.append(term)

    reasons: list[str] = []
    if has_number:
        reasons.append("number")
    if has_negation:
        reasons.append("negation")
    if matched_terms:
        reasons.append("domain_term")

    return TermRiskInfo(
        has_risk=bool(reasons),
        has_number=has_number,
        has_negation=has_negation,
        domain_terms=tuple(matched_terms),
        reasons=tuple(reasons),
    )


def split_sentences_preserve_open_tail(text: str) -> list[str]:
    """Split text into sentences while preserving any unpunctuated trailing tail."""
    if not text or not text.strip():
        return []

    sentences: list[str] = []
    start = 0
    length = len(text)
    i = 0

    while i < length:
        ch = text[i]
        is_terminal = False
        if ch in "。！？!?":
            # Keep decimal points (handled below) and ASCII !/? or CJK 。！？.
            is_terminal = True
        elif ch == ".":
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < length else ""
            # Preserve decimal numbers (e.g., 3.14), ellipsis (...), and abbreviations.
            is_decimal = prev_ch.isdigit() and next_ch.isdigit()
            is_ellipsis = prev_ch == "." or next_ch == "."
            is_abbr = _ends_with_abbreviation(text[start:i + 1])
            if not (is_decimal or is_ellipsis or is_abbr):
                is_terminal = True

        if is_terminal:
            end = i + 1
            # Consume consecutive terminal marks and closing quotes/brackets.
            while end < length and text[end] in "。！？!?":
                end += 1
            while end < length and text[end] in _CLOSING_WRAPPERS:
                end += 1
            piece = text[start:end].strip()
            if piece:
                sentences.append(piece)
            start = end
            i = end
            continue
        i += 1

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def words_equivalent(a: str, b: str) -> bool:
    """Compare lexical content ignoring punctuation, whitespace, and ASCII case."""
    return normalize_words(a) == normalize_words(b)


def _canonical_boundary_signature(text: str) -> list[tuple[str, str]]:
    """Return sequence of (normalized_span, canonical_boundary_type) pairs."""
    if not text:
        return []
    result: list[tuple[str, str]] = []
    buf: list[str] = []
    i = 0
    length = len(text)

    def _flush(boundary_type: str):
        chunk = normalize_words("".join(buf))
        buf.clear()
        result.append((chunk, boundary_type))

    while i < length:
        ch = text[i]
        if ch == "\n":
            _flush("newline")
        elif ch in "。":
            _flush("period")
        elif ch == ".":
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < length else ""
            if prev_ch.isdigit() and next_ch.isdigit():
                buf.append(ch)
            else:
                _flush("period")
        elif ch in "！？!?":
            _flush("excl" if ch in "！!" else "quest")
        elif ch in "，,、；;：:":
            _flush("comma" if ch in "，,、" else ch)
        else:
            buf.append(ch)
        i += 1

    tail = normalize_words("".join(buf))
    if tail or not result:
        result.append((tail, "open"))
    return result


def _ends_with_false_period_candidate(piece: str) -> bool:
    """True when piece ends with a period (。 or .) eligible for false-period retraction."""
    s = (piece or "").rstrip()
    if not s:
        return False
    if s.endswith(("!", "！", "?", "？")):
        return False
    if s.endswith("。"):
        return True
    if s.endswith("."):
        if s.endswith(".."):
            return False
        if _ends_with_abbreviation(s):
            return False
        return True
    return False


def _ends_with_terminal_punct_piece(piece: str) -> bool:
    """True when piece ends with terminal punctuation (ignoring trailing closing wrappers)."""
    s = (piece or "").rstrip()
    while s and s[-1] in _CLOSING_WRAPPERS:
        s = s[:-1].rstrip()
    if not s:
        return False
    if s[-1] in "。！？!?":
        return True
    if s.endswith("."):
        if s.endswith("..") or _ends_with_abbreviation(s):
            return False
        return True
    return False


def retract_internal_false_periods(text: str) -> str:
    """Retract false internal periods between adjacent clauses that decide_boundary joins."""
    if not text or not text.strip():
        return text

    def _retract_line(line: str) -> str:
        parts = split_sentences_preserve_open_tail(line)
        if len(parts) < 2:
            return line
        merged: list[str] = [parts[0]]
        changed = False
        for right in parts[1:]:
            left = merged[-1]
            if _ends_with_false_period_candidate(left):
                decision = decide_boundary(left, right, pause_seconds=0.0)
                if decision.action == "continue_join":
                    merged[-1] = _join_text(strip_provisional_period(left), right)
                    changed = True
                    continue
            merged.append(right)
        if not changed:
            return line
        out = merged[0]
        for piece in merged[1:]:
            out = _join_text(out, piece)
        return out

    if "\n" not in text:
        return _retract_line(text)
    lines = text.split("\n")
    retracted_lines = [_retract_line(line) for line in lines]
    if retracted_lines == lines:
        return text
    return "\n".join(retracted_lines)


def split_complete_prefix_and_open_tail(text: str) -> tuple[str, str] | None:
    """Split text into longest complete terminal-punctuated prefix and remaining open tail."""
    if not text or not text.strip():
        return None
    parts = split_sentences_preserve_open_tail(text)
    if len(parts) < 2:
        return None
    if assess_completeness(parts[-1]).status == "complete":
        return None
    complete_count = 0
    for part in parts[:-1]:
        if _ends_with_terminal_punct_piece(part) and assess_completeness(part).status == "complete":
            complete_count += 1
        else:
            break
    if complete_count == 0:
        return None
    cursor = 0
    for part in parts[:complete_count]:
        pos = text.find(part, cursor)
        if pos < 0:
            return ("".join(parts[:complete_count]), "".join(parts[complete_count:]))
        cursor = pos + len(part)
    prefix = text[:cursor].strip()
    open_tail = text[cursor:].strip()
    if not prefix or not open_tail:
        return None
    return (prefix, open_tail)


def has_high_risk_word_diff(old_text: str, new_text: str) -> bool:
    """Return True if numbers, negation markers, or substantive words differ between texts."""
    old_norm = normalize_words(old_text)
    new_norm = normalize_words(new_text)
    if old_norm == new_norm:
        return False
    # Filler insertions/deletions can split a number or a negation.
    # This predicate only needs equality, not a quadratic alignment of repeated text.
    if old_norm.translate(_STRIP_FILLERS) != new_norm.translate(_STRIP_FILLERS):
        return True
    return (
        _ANY_NUMERAL_RE.findall(old_norm) != _ANY_NUMERAL_RE.findall(new_norm)
        or _NEGATION_RISK_RE.findall(old_norm) != _NEGATION_RISK_RE.findall(new_norm)
    )


def boundaries_equivalent(a: str, b: str) -> bool:
    """Compare both lexical content and sentence/clause boundary structure."""
    return _canonical_boundary_signature(a) == _canonical_boundary_signature(b)
