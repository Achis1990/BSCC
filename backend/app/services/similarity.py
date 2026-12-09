import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


PUNCT_RE = re.compile(r"[\s，。、《》？?！!；;：:,.()\[\]【】“”\"'`~\-_/\\]+")
SYNONYM_GROUPS = [
    ("售后服务", "售后团队", "服务团队", "运维团队", "服务保障"),
    ("及时响应", "快速响应", "及时处理", "立即响应", "响应处理"),
    ("问题", "故障", "异常", "反馈"),
    ("处理记录", "处置记录", "服务记录", "响应记录"),
    ("项目实施", "实施过程", "实施周期", "项目周期"),
    ("准备", "前期准备", "启动准备"),
    ("部署", "系统部署", "上线部署"),
    ("联调", "联合调试", "系统联调"),
    ("验收", "最终验收", "交付验收"),
    ("微服务架构", "微服务", "服务化架构"),
    ("身份认证", "用户认证", "统一认证"),
    ("权限管理", "权限控制", "授权管理"),
    ("日志审计", "审计日志", "日志留痕"),
    ("统一数据底座", "数据底座", "统一数据基础"),
]
DOMAIN_TERMS = {
    "售后",
    "服务",
    "响应",
    "故障",
    "问题",
    "记录",
    "实施",
    "准备",
    "部署",
    "联调",
    "验收",
    "微服务",
    "认证",
    "权限",
    "日志",
    "审计",
    "数据",
    "平台",
    "运维",
}
MIN_CONTINUOUS_EXACT_CHARS = 24
MIN_CONTINUOUS_EXACT_BLOCKS = 2
MAX_CONTINUOUS_EXACT_BLOCKS = 6

# 段落匹配分档阈值：低于 MIN 不进入结果，达到 REWRITE 归为改写，达到 EXACT 归为完全一致。
MATCH_MIN_SCORE = 0.62
MATCH_REWRITE_SCORE = 0.82
MATCH_EXACT_SCORE = 0.995

# 招标文件剔除相关阈值，详见 build_reference_matcher / apply_reference_filter。
REFERENCE_MIN_CHARS = 15
REFERENCE_MIN_SCORE = 0.82
REFERENCE_GRAM = 8
REFERENCE_CANDIDATES = 20
REFERENCE_SEPARATOR = "\u0001"
REFERENCE_COVERAGE_MIN_CHARS = 30
REFERENCE_COVERAGE_MIN = 0.80


def compare_documents(
    a_file_id: int,
    b_file_id: int,
    a_doc: dict[str, Any],
    b_doc: dict[str, Any],
    keywords: list[str],
    preview_limit: int,
) -> dict[str, Any]:
    a_blocks = a_doc["blocks"]
    b_blocks = b_doc["blocks"]
    matches = _match_sentences(a_blocks, b_blocks)
    a_total_chars = max(1, sum(len(_norm(block["text"])) for block in a_blocks))
    char_totals = {"exact": 0, "rewrite": 0, "semantic": 0}
    for match in matches:
        char_totals[match["match_type"]] += len(_norm(match["a_text"]))
    total_chars = sum(char_totals.values())
    keyword_hits = find_keyword_hits(a_file_id, a_blocks, keywords) + find_keyword_hits(b_file_id, b_blocks, keywords)
    format_results = compare_format(a_doc, b_doc)
    metadata_results = compare_metadata(a_doc.get("metadata", {}), b_doc.get("metadata", {}))
    return {
        "summary": {
            "total_similarity": round(total_chars / a_total_chars, 4),
            "exact_similarity": round(char_totals["exact"] / a_total_chars, 4),
            "rewrite_similarity": round(char_totals["rewrite"] / a_total_chars, 4),
            "semantic_similarity": round(char_totals["semantic"] / a_total_chars, 4),
            "sentence_similarity": round(len(matches) / max(1, len(a_blocks)), 4),
            "paragraph_similarity": round(
                len({m["a_position"]["paragraph"] for m in matches}) / max(1, a_doc.get("paragraph_count") or 1),
                4,
            ),
            "format_similarity": round(_average([item["similarity"] for item in format_results]), 4),
            "metadata_similarity": round(_metadata_score(metadata_results), 4),
            "keyword_hit_count": len(keyword_hits),
            "matched_sentence_count": len(matches),
            "matched_paragraph_count": len({m["a_position"]["paragraph"] for m in matches}),
        },
        "matches": matches,
        "preview_segments": matches[:preview_limit],
        "keyword_hits": keyword_hits,
        "format_results": format_results,
        "metadata_results": metadata_results,
    }


def build_reference_matcher(reference_doc: dict[str, Any]) -> dict[str, Any]:
    """构建招标文件索引：全文检索串 + 8 字滑窗倒排 + 段落特征。

    招标条款被标书改写（如“采购人”换成“甲方”）时，逐字包含校验会漏判，因此这里
    用倒排表召回候选段落，再用与查重引擎一致的特征打分判定是否同源。
    """
    blocks = reference_doc.get("blocks", [])
    norms = [_norm(block.get("text") or "") for block in blocks]
    postings: dict[str, set[int]] = {}
    for index, normalized in enumerate(norms):
        if len(normalized) < REFERENCE_GRAM:
            continue
        for start in range(len(normalized) - REFERENCE_GRAM + 1):
            postings.setdefault(normalized[start : start + REFERENCE_GRAM], set()).add(index)
    return {
        "joined": REFERENCE_SEPARATOR.join(norm for norm in norms if len(norm) >= 8),
        "norms": norms,
        "features": [_sentence_features(block.get("text") or "") for block in blocks],
        "postings": postings,
    }


def _reference_coverage(normalized: str, matcher: dict[str, Any]) -> float:
    """段落 8 字片段在招标文件倒排表中的命中比例。"""
    grams = list(_ngrams(normalized, REFERENCE_GRAM))
    if not grams:
        return 0.0
    postings = matcher["postings"]
    hits = sum(1 for gram in grams if gram in postings)
    return hits / len(grams)


def _from_reference(text: str, matcher: dict[str, Any]) -> bool:
    """判断一个 A 侧段落或匹配片段是否来自招标文件。"""
    normalized = _norm(text or "")
    if len(normalized) < REFERENCE_MIN_CHARS:
        return False
    if normalized in matcher["joined"]:
        return True
    # 标书常把招标文件里同一行表格合并成一段，招标文件则按单元格拆成多段，整段包含与
    # 整段相似度都会漏判，但该段碎片几乎全部来自招标文件。
    if (
        len(normalized) >= REFERENCE_COVERAGE_MIN_CHARS
        and _reference_coverage(normalized, matcher) >= REFERENCE_COVERAGE_MIN
    ):
        return True
    votes: dict[int, float] = {}
    postings = matcher["postings"]
    for gram in _ngrams(normalized, REFERENCE_GRAM):
        posting = postings.get(gram)
        if not posting:
            continue
        weight = 1.0 / (1.0 + len(posting) / 20.0)
        for index in posting:
            votes[index] = votes.get(index, 0.0) + weight
    if not votes:
        return False
    features = _sentence_features(text)
    for index, _ in sorted(votes.items(), key=lambda item: item[1], reverse=True)[:REFERENCE_CANDIDATES]:
        score, _ = _hybrid_similarity(features, matcher["features"][index])
        if score >= REFERENCE_MIN_SCORE:
            return True
    return False


def apply_reference_filter(
    result: dict[str, Any],
    matcher: dict[str, Any],
    a_doc: dict[str, Any],
) -> dict[str, Any]:
    """剔除与招标文件重复的内容，把 result 的总相似度改为“自写内容重复率”。

    - 分子：主标书命中片段若来自招标原文，标记 is_boilerplate，不计入重复字符；
    - 分母：主标书中来自招标原文的段落，不计入自写字符总量；
    - summary 保留原始口径（raw_*）与招标重复占比，便于结果页对照。
    """
    a_blocks = a_doc.get("blocks", [])
    a_total = max(1, sum(len(_norm(block["text"])) for block in a_blocks))
    reference_blocks: dict[str, bool] = {}
    a_reference_chars = 0
    for block in a_blocks:
        from_reference = _from_reference(block["text"], matcher)
        reference_blocks[block["block_id"]] = from_reference
        if from_reference:
            a_reference_chars += len(_norm(block["text"]))
    a_reference_chars = min(a_reference_chars, a_total)
    adjusted_base = max(1, a_total - a_reference_chars)

    matches = result["matches"]
    char_totals = {"exact": 0, "rewrite": 0, "semantic": 0}
    boiler_totals = {"exact": 0, "rewrite": 0, "semantic": 0}
    boiler_count = 0
    for match in matches:
        chars = len(_norm(match["a_text"]))
        char_totals[match["match_type"]] += chars
        is_boilerplate = reference_blocks.get(match["a_position"].get("block_id"), False) or _from_reference(
            match["a_text"], matcher
        )
        match["is_boilerplate"] = is_boilerplate
        if is_boilerplate:
            boiler_totals[match["match_type"]] += chars
            boiler_count += 1

    matched_chars = sum(char_totals.values())
    boiler_chars = sum(boiler_totals.values())
    adjusted_chars = max(0, min(matched_chars - boiler_chars, adjusted_base))
    summary = result["summary"]
    adjusted_similarity = round(adjusted_chars / adjusted_base, 4)

    summary.update(
        {
            "raw_total_similarity": summary["total_similarity"],
            "raw_exact_similarity": summary["exact_similarity"],
            "raw_rewrite_similarity": summary["rewrite_similarity"],
            "raw_semantic_similarity": summary["semantic_similarity"],
            "total_similarity": adjusted_similarity,
            "exact_similarity": round(max(0, char_totals["exact"] - boiler_totals["exact"]) / adjusted_base, 4),
            "rewrite_similarity": round(max(0, char_totals["rewrite"] - boiler_totals["rewrite"]) / adjusted_base, 4),
            "semantic_similarity": round(max(0, char_totals["semantic"] - boiler_totals["semantic"]) / adjusted_base, 4),
            "boilerplate_similarity": round(boiler_chars / a_total, 4),
            "boilerplate_match_count": boiler_count,
            "reference_char_ratio": round(a_reference_chars / a_total, 4),
            "adjusted_char_total": adjusted_base,
        }
    )
    result["reference_index_size"] = len(matcher["joined"])
    return result


def write_result_files(result: dict[str, Any], preview_path: Path, detail_path: Path) -> None:
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_text(
        json.dumps({"segments": result["preview_segments"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    detail_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def find_keyword_hits(file_id: int, blocks: list[dict[str, Any]], keywords: list[str]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for block in blocks:
        text = block["text"]
        for keyword in keywords:
            index = text.find(keyword)
            if index < 0:
                continue
            hits.append(
                {
                    "file_id": file_id,
                    "keyword": keyword,
                    "hit_text": text,
                    "position": {
                        "block_id": block["block_id"],
                        "page": block["page"],
                        "paragraph": block["paragraph"],
                        "sentence": block["sentence"],
                        "start": index,
                        "end": index + len(keyword),
                    },
                    "context_before": text[max(0, index - 20) : index],
                    "context_after": text[index + len(keyword) : index + len(keyword) + 20],
                }
            )
    return hits


def compare_format(a_doc: dict[str, Any], b_doc: dict[str, Any]) -> list[dict[str, Any]]:
    a_blocks = a_doc.get("blocks", [])
    b_blocks = b_doc.get("blocks", [])
    return [
        _format_item("段落数量", a_doc.get("paragraph_count"), b_doc.get("paragraph_count")),
        _format_item("句子数量", a_doc.get("sentence_count"), b_doc.get("sentence_count")),
        _format_item("页数", a_doc.get("page_count") or "无法判断", b_doc.get("page_count") or "无法判断"),
        _format_item("标题层级", _heading_count(a_blocks), _heading_count(b_blocks)),
        _format_item("目录结构", _toc_count(a_blocks), _toc_count(b_blocks)),
    ]


def compare_metadata(a_metadata: dict[str, Any], b_metadata: dict[str, Any]) -> list[dict[str, Any]]:
    fields = {
        "author": "作者",
        "created": "创建时间",
        "modified": "修改时间",
        "software": "软件",
        "template_source": "模板来源",
        "producer": "PDF 生成器",
    }
    results = []
    for key, label in fields.items():
        a_value = a_metadata.get(key)
        b_value = b_metadata.get(key)
        if not a_value or not b_value:
            similarity_type = "missing"
        elif str(a_value).strip() == str(b_value).strip():
            similarity_type = "same"
        elif str(a_value)[:10] == str(b_value)[:10]:
            similarity_type = "similar"
        else:
            similarity_type = "different"
        results.append(
            {
                "field_name": label,
                "a_value": a_value,
                "b_value": b_value,
                "similarity_type": similarity_type,
                "is_highlighted": similarity_type in {"same", "similar"},
            }
        )
    return results


def _length_bound(la: int, lb: int) -> float:
    """SequenceMatcher 与二元组 Dice 的长度上界：2·min/(la+lb)。"""
    return 2.0 * min(la, lb) / (la + lb) if la and lb else 0.0


def _multiset_bound(a_counts: Counter, b_counts: Counter, la: int, lb: int) -> float:
    """匹配字符数不超过两串字符多重集交集，据此给出 ratio 的严格上界。"""
    if len(a_counts) > len(b_counts):
        a_counts, b_counts = b_counts, a_counts
    matched = 0
    for char, count in a_counts.items():
        other = b_counts.get(char)
        if other:
            matched += count if count < other else other
    total = la + lb
    return 2.0 * matched / total if total else 0.0


def _pair_score(
    a_features: dict[str, Any],
    b_features: dict[str, Any],
    matcher_norm: SequenceMatcher,
    matcher_semantic: SequenceMatcher,
) -> tuple[float, str]:
    """带剪枝的混合相似度，返回值与 _hybrid_similarity 完全一致。

    先用长度、二元组、词项和字符多重集算出各种分量的严格上界；上界低于比较门槛
    0.62 的段落对不可能成为候选，直接跳过昂贵的 difflib 计算。
    """
    if a_features["norm"] == b_features["norm"]:
        return 1.0, "normalized_exact"
    gram_score = _dice(a_features["bigrams"], b_features["bigrams"])
    semantic_gram_score = _dice(a_features["semantic_bigrams"], b_features["semantic_bigrams"])
    term_score = _jaccard(a_features["terms"], b_features["terms"])
    seq_bound = _length_bound(len(a_features["norm"]), len(b_features["norm"]))
    sem_bound = _length_bound(len(a_features["semantic"]), len(b_features["semantic"]))
    cheap_bound = max(
        gram_score,
        semantic_gram_score * 0.96,
        seq_bound,
        sem_bound * 0.96,
        0.45 * seq_bound + 0.25 * gram_score + 0.30 * term_score,
        0.48 * sem_bound + 0.32 * semantic_gram_score + 0.20 * term_score,
    )
    if cheap_bound < MATCH_MIN_SCORE:
        return 0.0, "sequence"

    seq_bound = _multiset_bound(
        a_features["counts"], b_features["counts"], len(a_features["norm"]), len(b_features["norm"])
    )
    sem_bound = _multiset_bound(
        a_features["semantic_counts"],
        b_features["semantic_counts"],
        len(a_features["semantic"]),
        len(b_features["semantic"]),
    )
    tight_bound = max(
        seq_bound,
        gram_score,
        semantic_gram_score * 0.96,
        sem_bound * 0.96,
        0.45 * seq_bound + 0.25 * gram_score + 0.30 * term_score,
        0.48 * sem_bound + 0.32 * semantic_gram_score + 0.20 * term_score,
    )
    if tight_bound < MATCH_MIN_SCORE:
        return 0.0, "sequence"

    matcher_norm.set_seq1(a_features["norm"])
    sequence_score = matcher_norm.ratio()
    matcher_semantic.set_seq1(a_features["semantic"])
    semantic_sequence = matcher_semantic.ratio()
    score = max(
        sequence_score,
        gram_score,
        semantic_sequence * 0.96,
        semantic_gram_score * 0.96,
        (sequence_score * 0.45 + gram_score * 0.25 + term_score * 0.30),
        (semantic_sequence * 0.48 + semantic_gram_score * 0.32 + term_score * 0.20),
    )
    reason_scores = {
        "sequence": sequence_score,
        "ngram": gram_score,
        "semantic_sequence": semantic_sequence,
        "semantic_ngram": semantic_gram_score,
        "term_overlap": term_score,
    }
    return min(1.0, score), max(reason_scores, key=reason_scores.get)


def _with_counts(features: dict[str, Any]) -> dict[str, Any]:
    """为特征补充字符多重集，供剪枝上界计算使用。"""
    features["counts"] = Counter(features["norm"])
    features["semantic_counts"] = Counter(features["semantic"])
    return features


def _match_sentences(a_blocks: list[dict[str, Any]], b_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    exact_matches, used_a, used_b = _match_exact_sequences(a_blocks, b_blocks)
    matches: list[dict[str, Any]] = list(exact_matches)
    remaining_b = []
    for block in b_blocks:
        if block["block_id"] in used_b:
            continue
        features = _with_counts(_sentence_features(block["text"]))
        if len(features["norm"]) < 8:
            continue
        remaining_b.append(
            (
                features,
                block,
                SequenceMatcher(None, "", features["norm"]),
                SequenceMatcher(None, "", features["semantic"]),
            )
        )

    for a_block in a_blocks:
        if a_block["block_id"] in used_a:
            continue
        a_features = _with_counts(_sentence_features(a_block["text"]))
        if len(a_features["norm"]) < 8:
            continue
        best_score = 0.0
        best_block = None
        best_reason = ""
        for b_features, b_block, matcher_norm, matcher_semantic in remaining_b:
            score, reason = _pair_score(a_features, b_features, matcher_norm, matcher_semantic)
            if score > best_score:
                best_score = score
                best_block = b_block
                best_reason = reason
        if best_block is None or best_score < MATCH_MIN_SCORE:
            continue
        match_type = (
            "exact"
            if best_score >= MATCH_EXACT_SCORE and a_features["norm"] == _sentence_features(best_block["text"])["norm"]
            else "rewrite"
            if best_score >= MATCH_REWRITE_SCORE
            else "semantic"
        )
        matches.append(
            {
                "match_type": match_type,
                "similarity": round(best_score, 4),
                "reason": best_reason,
                "a_text": a_block["text"],
                "b_text": best_block["text"],
                "a_position": _position(a_block),
                "b_position": _position(best_block),
                "a_char_count": len(a_features["norm"]),
            }
        )
    matches.sort(key=lambda item: item["similarity"], reverse=True)
    return matches


def _match_exact_sequences(
    a_blocks: list[dict[str, Any]],
    b_blocks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    matches: list[dict[str, Any]] = []
    used_a: set[str] = set()
    used_b: set[str] = set()
    b_candidates_by_norm: dict[str, list[dict[str, Any]]] = {}

    for candidate in _sequence_candidates(b_blocks):
        b_candidates_by_norm.setdefault(candidate["norm"], []).append(candidate)

    for candidate in _sequence_candidates(a_blocks):
        norm = candidate["norm"]
        if norm not in b_candidates_by_norm:
            continue
        if _candidate_is_used(candidate, used_a):
            continue
        for other in b_candidates_by_norm[norm]:
            if _candidate_is_used(other, used_b):
                continue
            matches.append(
                {
                    "match_type": "exact",
                    "similarity": 1.0,
                    "reason": "continuous_exact",
                    "a_text": candidate["text"],
                    "b_text": other["text"],
                    "a_position": _position(candidate["blocks"][0]),
                    "b_position": _position(other["blocks"][0]),
                    "a_char_count": len(norm),
                }
            )
            used_a.update(block["block_id"] for block in candidate["blocks"])
            used_b.update(block["block_id"] for block in other["blocks"])
            break

    return matches, used_a, used_b


def _sequence_candidates(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    total = len(blocks)

    for start in range(total):
        start_block = blocks[start]
        sequence: list[dict[str, Any]] = []

        for end in range(start, min(total, start + MAX_CONTINUOUS_EXACT_BLOCKS)):
            current = blocks[end]
            if current["paragraph"] != start_block["paragraph"]:
                break

            sequence.append(current)
            if len(sequence) < MIN_CONTINUOUS_EXACT_BLOCKS:
                continue

            text = "".join(block["text"] for block in sequence)
            norm = _norm(text)
            if len(norm) < MIN_CONTINUOUS_EXACT_CHARS:
                continue

            candidates.append(
                {
                    "blocks": list(sequence),
                    "text": text,
                    "norm": norm,
                    "block_count": len(sequence),
                }
            )

    candidates.sort(key=lambda item: (len(item["norm"]), item["block_count"]), reverse=True)
    return candidates


def _candidate_is_used(candidate: dict[str, Any], used_block_ids: set[str]) -> bool:
    return any(block["block_id"] in used_block_ids for block in candidate["blocks"])


def _position(block: dict[str, Any]) -> dict[str, Any]:
    return {
        "block_id": block["block_id"],
        "page": block["page"],
        "paragraph": block["paragraph"],
        "sentence": block["sentence"],
    }


def _norm(text: str) -> str:
    return PUNCT_RE.sub("", text).lower()


def _semantic_norm(text: str) -> str:
    normalized = _norm(text)
    for index, group in enumerate(SYNONYM_GROUPS):
        canonical = f"同义{index}"
        for phrase in group:
            normalized = normalized.replace(_norm(phrase), canonical)
    return normalized


def _sentence_features(text: str) -> dict[str, Any]:
    norm = _norm(text)
    semantic = _semantic_norm(text)
    return {
        "norm": norm,
        "semantic": semantic,
        "bigrams": _ngrams(norm, 2),
        "semantic_bigrams": _ngrams(semantic, 2),
        "terms": {term for term in DOMAIN_TERMS if term in text or _norm(term) in norm},
    }


def _hybrid_similarity(a_features: dict[str, Any], b_features: dict[str, Any]) -> tuple[float, str]:
    if a_features["norm"] == b_features["norm"]:
        return 1.0, "normalized_exact"
    sequence_score = SequenceMatcher(None, a_features["norm"], b_features["norm"]).ratio()
    semantic_sequence = SequenceMatcher(None, a_features["semantic"], b_features["semantic"]).ratio()
    gram_score = _dice(a_features["bigrams"], b_features["bigrams"])
    semantic_gram_score = _dice(a_features["semantic_bigrams"], b_features["semantic_bigrams"])
    term_score = _jaccard(a_features["terms"], b_features["terms"])
    score = max(
        sequence_score,
        gram_score,
        semantic_sequence * 0.96,
        semantic_gram_score * 0.96,
        (sequence_score * 0.45 + gram_score * 0.25 + term_score * 0.30),
        (semantic_sequence * 0.48 + semantic_gram_score * 0.32 + term_score * 0.20),
    )
    reason_scores = {
        "sequence": sequence_score,
        "ngram": gram_score,
        "semantic_sequence": semantic_sequence,
        "semantic_ngram": semantic_gram_score,
        "term_overlap": term_score,
    }
    reason = max(reason_scores, key=reason_scores.get)
    return min(1.0, score), reason


def _ngrams(text: str, size: int) -> set[str]:
    if len(text) <= size:
        return {text} if text else set()
    return {text[index : index + size] for index in range(len(text) - size + 1)}


def _dice(a_values: set[str], b_values: set[str]) -> float:
    if not a_values or not b_values:
        return 0.0
    return (2 * len(a_values & b_values)) / (len(a_values) + len(b_values))


def _jaccard(a_values: set[str], b_values: set[str]) -> float:
    if not a_values or not b_values:
        return 0.0
    return len(a_values & b_values) / len(a_values | b_values)


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _metadata_score(results: list[dict[str, Any]]) -> float:
    weights = {"same": 1.0, "similar": 0.7, "different": 0.0, "missing": 0.0}
    return _average([weights[item["similarity_type"]] for item in results])


def _format_item(name: str, a_value: Any, b_value: Any) -> dict[str, Any]:
    similarity = _numeric_similarity(a_value, b_value)
    return {
        "item_name": name,
        "a_value": str(a_value),
        "b_value": str(b_value),
        "similarity": similarity,
        "description": "相似" if similarity >= 0.8 else "差异较大" if similarity < 0.5 else "部分相似",
    }


def _numeric_similarity(a_value: Any, b_value: Any) -> float:
    if not isinstance(a_value, int) or not isinstance(b_value, int):
        return 0.0 if a_value == "无法判断" or b_value == "无法判断" else float(a_value == b_value)
    if max(a_value, b_value) == 0:
        return 1.0
    return round(min(a_value, b_value) / max(a_value, b_value), 4)


def _heading_count(blocks: list[dict[str, Any]]) -> int:
    return sum(1 for block in blocks if re.match(r"^第?[一二三四五六七八九十\d]+[章节、.．]", block["text"]))


def _toc_count(blocks: list[dict[str, Any]]) -> int:
    return sum(1 for block in blocks if "目录" in block["text"] or re.search(r"\.{3,}\s*\d+$", block["text"]))
