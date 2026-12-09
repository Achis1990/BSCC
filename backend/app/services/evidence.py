"""把匹配明细聚合成适合展示与评审的证据视图。

引擎输出的 matches 是逐块比对的原始结果，直接展示会有三个问题：短片段淹没长文本、
同一文本重复出现、排序按相似度几乎分不出轻重。这里统一做三件事：

1. 过滤过短片段：归一化后不足 ``min_chars`` 的片段不进入证据视图；
2. 合并重复：同一对文本多次命中合并为一条，并记录 ``occurrences``；
3. 按信息量排序：``weight = chars × similarity``，长且相似的排前面；表格行打折。

注意：本模块只影响“看什么”，不参与相似度计算。
"""
from __future__ import annotations

import re
from typing import Any, Iterable

EVIDENCE_MIN_CHARS = 20
EVIDENCE_MAX_DIGIT_RATIO = 0.6
EVIDENCE_TABLE_PENALTY = 0.3
PUNCT_RE = re.compile(r"[\s，。、《》？?！!；;：:,.()\[\]【】“”\"'`~\-_/\\]+")

TYPE_NAMES = {"exact": "完全一致", "rewrite": "改写", "semantic": "语义相近"}


def _norm(text: str | None) -> str:
    return PUNCT_RE.sub("", text or "").lower()


def _digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(1 for ch in text if ch.isdigit()) / len(text)


def build_evidence_view(
    matches: Iterable[dict[str, Any]],
    *,
    min_chars: int = EVIDENCE_MIN_CHARS,
    types: Iterable[str] | None = None,
    include_short: bool = False,
) -> dict[str, Any]:
    """把逐条匹配聚合成证据视图（未分页）。

    - ``types`` 为空表示不按类型筛选；
    - ``include_short`` 为真时保留短片段，仅用于人工核对；
    - 已判定为招标原文（``is_boilerplate``）的片段不作为雷同证据。
    """
    wanted = {t for t in (types or []) if t in TYPE_NAMES}
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    total_raw = 0
    boilerplate_excluded = 0
    short_excluded = 0
    type_excluded = 0

    for match in matches:
        total_raw += 1
        if match.get("is_boilerplate"):
            boilerplate_excluded += 1
            continue
        match_type = match.get("match_type")
        if wanted and match_type not in wanted:
            type_excluded += 1
            continue
        a_text = (match.get("a_text") or "").strip()
        b_text = (match.get("b_text") or "").strip()
        norm_a = _norm(a_text)
        chars = len(norm_a)
        if not include_short and (chars < min_chars or _digit_ratio(norm_a) >= EVIDENCE_MAX_DIGIT_RATIO):
            short_excluded += 1
            continue
        key = (norm_a, _norm(b_text))
        similarity = float(match.get("similarity") or 0)
        group = groups.get(key)
        if group is not None:
            group["occurrences"] += 1
            if similarity > group["similarity"]:
                group["similarity"] = similarity
            continue
        groups[key] = {
            "a_text": a_text,
            "b_text": b_text,
            "match_type": match_type,
            "match_type_name": TYPE_NAMES.get(match_type, match_type),
            "similarity": round(similarity, 4),
            "chars": chars,
            "occurrences": 1,
            "is_table": a_text.count("|") >= 3,
            "a_position": match.get("a_position"),
            "b_position": match.get("b_position"),
        }

    items = list(groups.values())
    for item in items:
        item["weight"] = round(item["chars"] * item["similarity"], 2)
        factor = EVIDENCE_TABLE_PENALTY if item["is_table"] else 1.0
        item["display_weight"] = round(item["weight"] * factor, 2)
    items.sort(key=lambda i: (-i["display_weight"], -i["chars"], -i["similarity"]))

    type_counts = {key: 0 for key in TYPE_NAMES}
    for item in items:
        if item["match_type"] in type_counts:
            type_counts[item["match_type"]] += 1

    return {
        "min_chars": min_chars,
        "include_short": include_short,
        "total_raw": total_raw,
        "boilerplate_excluded": boilerplate_excluded,
        "short_excluded": short_excluded,
        "type_excluded": type_excluded,
        "total": len(items),
        "types": type_counts,
        "items": items,
    }


def paginate_evidence(view: dict[str, Any], *, offset: int = 0, limit: int = 20) -> dict[str, Any]:
    """对证据视图分页，返回统计信息与当前页条目。"""
    items = view["items"]
    start = max(0, offset)
    size = max(1, limit)
    page = items[start : start + size]
    return {
        **{key: value for key, value in view.items() if key != "items"},
        "offset": start,
        "limit": size,
        "has_more": start + size < len(items),
        "items": page,
    }
