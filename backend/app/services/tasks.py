import hashlib
import json
import logging
import secrets
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, UploadFile

from app.database import db_session
from app.services import reference_cache
from app.services.evidence import EVIDENCE_MIN_CHARS, build_evidence_view, paginate_evidence
from app.services.parser import (
    ERROR_MESSAGES,
    assert_readable_pdf,
    load_parsed_json,
    parse_document,
    parse_keywords,
    write_parsed_files,
)
from app.services.similarity import (
    apply_reference_filter,
    build_reference_matcher,
    compare_documents,
    write_result_files,
)
from app.services.storage import save_upload, task_storage_dir
from app.services.wechat_notify import notify_task_finished
from app.utils.time import days_from_now_iso, now, now_iso


logger = logging.getLogger("bscc.tasks")


def make_no(prefix: str) -> str:
    compact = now().strftime("%Y%m%d%H%M%S")
    return f"{prefix}{compact}{secrets.token_hex(2).upper()}"


async def create_task(
    a_file: UploadFile,
    b_files: list[UploadFile],
    keywords: str | None,
    background_tasks: BackgroundTasks | None = None,
    notify_openid: str | None = None,
    notify_unionid: str | None = None,
    tender_files: list[UploadFile] | None = None,
    internal: bool = False,
) -> dict[str, Any]:
    """创建查重任务，内部任务跳过 C 端付费解锁。"""
    if not b_files or len(b_files) > 10:
        raise ValueError("VALIDATION_ERROR:B 文件数量必须为 1 至 10 份")
    task_no = make_no("T")
    mode = "single" if len(b_files) == 1 else "multi"
    logger.info("创建查重任务 task_no=%s, mode=%s, b_file_count=%d, tender_file_count=%d, internal=%s",
                task_no, mode, len(b_files), len(tender_files or []), internal)
    with db_session() as conn:
        preview_limit = int(_setting(conn, "preview_segment_limit", "3"))
        retention_days = int(_setting(conn, "result_retention_days", "7"))
        free_b_file_limit = max(1, min(int(_setting(conn, "free_b_file_limit", "1")), 10))
        payment_required = (not internal) and len(b_files) > free_b_file_limit
        conn.execute(
            """
            INSERT INTO tasks (
              task_no, mode, status, unlock_status, keyword_text, b_file_count, preview_limit,
              storage_dir, progress, created_at, updated_at, expires_at,
              notify_openid, notify_authorized_at, notify_unionid
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task_no,
                mode,
                "uploaded",
                "locked" if payment_required else "free",
                keywords,
                len(b_files),
                preview_limit,
                str(task_storage_dir(task_no)),
                5,
                now_iso(),
                now_iso(),
                days_from_now_iso(retention_days),
                notify_openid or None,
                now_iso() if notify_openid else None,
                notify_unionid or None,
            ),
        )
        task_id = conn.execute("SELECT id FROM tasks WHERE task_no = ?", (task_no,)).fetchone()["id"]

    try:
        await _save_task_files(task_no, task_id, a_file, b_files, tender_files)
        _preflight_uploads(task_no, task_id)
        if background_tasks:
            background_tasks.add_task(process_task_safely, task_no)
        else:
            process_task_safely(task_no)
    except ValueError as exc:
        _mark_task_failed(task_no, str(exc))
        raise
    except Exception as exc:
        _mark_task_failed(task_no, str(exc))
        raise
    return get_status(task_no)


def process_task_safely(task_no: str) -> None:
    try:
        process_task(task_no)
    except Exception as exc:
        logger.exception("查重任务处理失败 task_no=%s", task_no)
        _mark_task_failed(task_no, str(exc))
        # 后台处理失败时用户大概率已离开，补发「查重异常」通知
        _notify_finished(task_no, "failed")


def _reference_matcher(reference_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """合并多个招标文件解析结果并构建统一 matcher，按合并内容哈希复用缓存。"""
    blocks: list[dict[str, Any]] = []
    for row in sorted(reference_rows, key=lambda item: item["id"]):
        blocks.extend(load_parsed_json(row["parsed_json_path"]).get("blocks", []))
    if not blocks:
        return None
    digest = reference_cache.bytes_digest(
        json.dumps(blocks, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )
    return reference_cache.get_or_build(digest, lambda: build_reference_matcher({"blocks": blocks}))


def process_task(task_no: str) -> None:
    # 阶段 1：标记解析中，取出文件清单（短事务，尽快释放写锁）
    with db_session() as conn:
        task = _task_by_no(conn, task_no)
        if not task:
            raise ValueError("TASK_NOT_FOUND")
        _update_task(conn, task["id"], status="parsing", progress=20)
        file_rows = conn.execute("SELECT * FROM task_files WHERE task_id = ? ORDER BY role, id", (task["id"],)).fetchall()

    # 阶段 2：解析每个文件（各自独立事务提交，文件级失败原因不会被任务失败回滚吞掉）
    parsed_by_id: dict[int, Any] = {}
    failures: list[dict[str, str]] = []
    for file_row in file_rows:
        updated, error = _parse_file(file_row, task_no)
        if updated is not None:
            parsed_by_id[file_row["id"]] = updated
        elif error:
            failures.append({"role": file_row["role"], "name": file_row["original_name"], "message": error})

    # 阶段 3：校验解析结果 -> 查重比较 -> 收尾（单事务）
    with db_session() as conn:
        task = _task_by_no(conn, task_no)
        if not task:
            raise ValueError("TASK_NOT_FOUND")
        a_row = next((row for row in file_rows if row["role"] == "A"), None)
        a_file = parsed_by_id.get(a_row["id"]) if a_row else None
        if a_file is None:
            a_failure = next((f for f in failures if f["role"] == "A"), None)
            raise ValueError(_parse_failure_error("主标书", a_failure))
        b_files = [parsed_by_id[row["id"]] for row in file_rows if row["role"] == "B" and row["id"] in parsed_by_id]
        if not b_files:
            b_failure = next((f for f in failures if f["role"] == "B"), None)
            raise ValueError(_parse_failure_error("对比文件", b_failure))

        # 招标文件（可选，可多个）：上传后用于剔除标书照抄的招标原文。
        # 使用解析后的文件行，parsed_json_path 在解析阶段才会写入。
        reference_rows = [parsed_by_id[row["id"]] for row in file_rows if row["role"] == "R" and row["id"] in parsed_by_id]
        reference_matcher = None
        if reference_rows:
            reference_failure = next((f for f in failures if f["role"] == "R"), None)
            if reference_failure is not None:
                raise ValueError(_parse_failure_error("招标文件", reference_failure))
            reference_matcher = _reference_matcher(reference_rows)
            if reference_matcher is None or len(reference_matcher["joined"]) < 50:
                raise ValueError("PARSE_FAILED:招标文件未提取到可用文字，无法剔除重复内容，请上传可复制文本的招标文件")

        _update_task(conn, task["id"], status="checking", progress=60)
        keywords = parse_keywords(task["keyword_text"])
        a_doc = load_parsed_json(a_file["parsed_json_path"])
        for b_file in b_files:
            b_doc = load_parsed_json(b_file["parsed_json_path"])
            result = compare_documents(
                a_file["id"],
                b_file["id"],
                a_doc,
                b_doc,
                keywords,
                task["preview_limit"],
            )
            if reference_matcher is not None:
                result = apply_reference_filter(result, reference_matcher, a_doc)
            _save_compare_result(conn, task, a_file, b_file, a_doc, b_doc, result)

        target_status = "awaiting_payment" if task["unlock_status"] == "locked" else "completed"
        _update_task(conn, task["id"], status=target_status, progress=100, completed_at=now_iso())

    _notify_finished(task_no, target_status)


def _notify_finished(task_no: str, status_key: str) -> None:
    """查重结束通知（含失败）：MP/订阅消息二选一，成功后记录发送时间，异常不外抛。"""
    try:
        if notify_task_finished(task_no, status_key):
            with db_session() as conn:
                conn.execute(
                    "UPDATE tasks SET notify_sent_at = ?, updated_at = ? WHERE task_no = ?",
                    (now_iso(), now_iso(), task_no),
                )
    except Exception:
        pass


def get_status(task_no: str) -> dict[str, Any]:
    with db_session() as conn:
        task = _task_by_no(conn, task_no)
        if not task:
            raise ValueError("TASK_NOT_FOUND")
        return {
            "task_no": task["task_no"],
            "mode": task["mode"],
            "status": task["status"],
            "unlock_status": task["unlock_status"],
            "progress": task["progress"],
            "message": _status_message(task["status"]),
            "error_message": _human_message(task["error_message"]),
        }


def get_summary(task_no: str) -> dict[str, Any]:
    with db_session() as conn:
        task = _task_by_no(conn, task_no)
        if not task:
            raise ValueError("TASK_NOT_FOUND")
        a_file = conn.execute("SELECT id, original_name FROM task_files WHERE task_id = ? AND role = 'A'", (task["id"],)).fetchone()
        reference_files = conn.execute(
            "SELECT id, original_name FROM task_files WHERE task_id = ? AND role = 'R' ORDER BY id",
            (task["id"],),
        ).fetchall()
        rows = conn.execute(
            """
            SELECT cr.*, tf.original_name AS b_file_name,
                   (SELECT COUNT(*) FROM matched_segments ms WHERE ms.compare_result_id = cr.id AND ms.match_type = 'exact') AS exact_count,
                   (SELECT COUNT(*) FROM matched_segments ms WHERE ms.compare_result_id = cr.id AND ms.match_type = 'rewrite') AS rewrite_count,
                   (SELECT COUNT(*) FROM matched_segments ms WHERE ms.compare_result_id = cr.id AND ms.match_type = 'semantic') AS semantic_count
            FROM compare_results cr
            JOIN task_files tf ON tf.id = cr.b_file_id
            WHERE cr.task_id = ?
            ORDER BY cr.total_similarity DESC
            """,
            (task["id"],),
        ).fetchall()
        return {
            "task_no": task["task_no"],
            "mode": task["mode"],
            "status": task["status"],
            "unlock_status": task["unlock_status"],
            "b_file_count": task["b_file_count"],
            "a_file": {"id": a_file["id"], "name": a_file["original_name"]} if a_file else None,
            "reference_files": [{"id": row["id"], "name": row["original_name"]} for row in reference_files],
            "results": [
                {
                    "compare_result_id": row["id"],
                    "b_file_id": row["b_file_id"],
                    "b_file_name": row["b_file_name"],
                    "total_similarity": row["total_similarity"],
                    "exact_similarity": row["exact_similarity"],
                    "rewrite_similarity": row["rewrite_similarity"],
                    "semantic_similarity": row["semantic_similarity"],
                    "format_similarity": row["format_similarity"],
                    "metadata_similarity": row["metadata_similarity"],
                    "keyword_hit_count": row["keyword_hit_count"],
                    "matched_sentence_count": row["matched_sentence_count"],
                    "matched_paragraph_count": row["matched_paragraph_count"],
                    "exact_count": row["exact_count"],
                    "rewrite_count": row["rewrite_count"],
                    "semantic_count": row["semantic_count"],
                    "raw_total_similarity": row["raw_total_similarity"],
                    "boilerplate_similarity": row["boilerplate_similarity"] or 0,
                    "boilerplate_match_count": row["boilerplate_match_count"] or 0,
                    "reference_char_ratio": row["reference_char_ratio"] or 0,
                    "adjusted_char_total": row["adjusted_char_total"],
                }
                for row in rows
            ],
            "payment_required": task["unlock_status"] == "locked",
            "expires_at": task["expires_at"],
        }


def get_preview(task_no: str, compare_result_id: int) -> dict[str, Any]:
    with db_session() as conn:
        _require_compare_in_task(conn, task_no, compare_result_id)
        row = conn.execute("SELECT preview_json_path FROM compare_results WHERE id = ?", (compare_result_id,)).fetchone()
        payload = json.loads(Path(row["preview_json_path"]).read_text(encoding="utf-8"))
        return {"compare_result_id": compare_result_id, "segments": payload["segments"]}


def get_detail(
    task_no: str,
    compare_result_id: int,
    *,
    include_blocks: bool = True,
    limit: int | None = None,
    match_offset: int = 0,
    keyword_offset: int = 0,
) -> dict[str, Any]:
    with db_session() as conn:
        task, compare_row = _require_compare_in_task(conn, task_no, compare_result_id)
        if task["unlock_status"] == "locked":
            raise PermissionError("ORDER_NOT_PAID")
        a_file = conn.execute("SELECT * FROM task_files WHERE id = ?", (compare_row["a_file_id"],)).fetchone()
        b_file = conn.execute("SELECT * FROM task_files WHERE id = ?", (compare_row["b_file_id"],)).fetchone()
        detail = json.loads(Path(compare_row["detail_json_path"]).read_text(encoding="utf-8"))
        a_document = {"file_id": a_file["id"], "name": a_file["original_name"]}
        b_document = {"file_id": b_file["id"], "name": b_file["original_name"]}
        if include_blocks:
            a_document["blocks"] = load_parsed_json(a_file["parsed_json_path"])["blocks"]
            b_document["blocks"] = load_parsed_json(b_file["parsed_json_path"])["blocks"]
        matches = detail["matches"]
        keyword_hits = detail["keyword_hits"]
        match_end = match_offset + limit if limit is not None else None
        keyword_end = keyword_offset + limit if limit is not None else None
        result = {
            "compare_result_id": compare_result_id,
            "a_document": a_document,
            "b_document": b_document,
            "matches": matches[match_offset:match_end],
            "metadata_results": detail["metadata_results"],
            "format_results": detail["format_results"],
            "keyword_hits": keyword_hits[keyword_offset:keyword_end],
        }
        if limit is not None or match_offset or keyword_offset:
            result["pagination"] = {
                "matches": _page_info(len(matches), match_offset, limit),
                "keyword_hits": _page_info(len(keyword_hits), keyword_offset, limit),
            }
        return result


def get_evidence(
    task_no: str,
    compare_result_id: int,
    *,
    min_chars: int = EVIDENCE_MIN_CHARS,
    types: list[str] | None = None,
    include_short: bool = False,
    offset: int = 0,
    limit: int = 20,
    internal: bool = False,
) -> dict[str, Any]:
    """证据视图：过滤短片段、合并重复、按信息量排序后分页返回。

    只改变展示口径，不参与相似度计算；剔除后的百分比仍来自引擎的完整匹配。
    """
    logger.info("获取雷同证据 task_no=%s, compare_result_id=%d, min_chars=%d, limit=%d, internal=%s",
                task_no, compare_result_id, min_chars, limit, internal)
    with db_session() as conn:
        task, compare_row = _require_compare_in_task(conn, task_no, compare_result_id)
        if not internal and task["unlock_status"] == "locked":
            raise PermissionError("ORDER_NOT_PAID")
        detail = json.loads(Path(compare_row["detail_json_path"]).read_text(encoding="utf-8"))
    view = build_evidence_view(
        detail["matches"], min_chars=min_chars, types=types, include_short=include_short
    )
    return {"compare_result_id": compare_result_id, **paginate_evidence(view, offset=offset, limit=limit)}


def _make_upload(filename: str, data: bytes) -> UploadFile:
    """从内存字节构造可重复读取的 UploadFile，供批量两两查重复用同一文件。"""
    return UploadFile(
        file=BytesIO(data),
        filename=filename,
        headers={"content-type": "application/octet-stream"},
    )


async def create_pairwise(
    bidder_files: list[UploadFile],
    tender_files: list[UploadFile] | None,
    keywords: str | None,
    background_tasks: BackgroundTasks | None = None,
) -> dict[str, Any]:
    """N 家投标人两两比对：每家都作为 A，与其余每家比对一次。

    无状态：只负责拆任务并返回映射，批次归属、持久化与进度聚合由调用方负责。
    共发起 N 个任务、覆盖 N(N-1) 组有向组合。
    """
    if not 2 <= len(bidder_files) <= 10:
        raise ValueError("VALIDATION_ERROR:投标文件必须为 2 至 10 份")

    # 先读入内存，保证同一份文件可以被复用到不同任务（作为 A 或 B）。
    bidder_payloads = [(upload.filename or "", await upload.read()) for upload in bidder_files]
    tender_payloads = [(upload.filename or "", await upload.read()) for upload in (tender_files or [])]
    names = [name for name, _ in bidder_payloads]
    logger.info("开始批量两两查重 bidder_count=%d, tender_file_count=%d",
                len(names), len(tender_payloads))

    tasks_result: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    for index, (name, data) in enumerate(bidder_payloads):
        b_names = [other_name for other_index, (other_name, _) in enumerate(bidder_payloads) if other_index != index]
        b_uploads = [
            _make_upload(other_name, other_data)
            for other_index, (other_name, other_data) in enumerate(bidder_payloads)
            if other_index != index
        ]
        tender_uploads = [_make_upload(t_name, t_data) for t_name, t_data in tender_payloads]
        entry: dict[str, Any] = {"a_name": name, "b_names": b_names, "task_no": None, "error": None}
        try:
            created = await create_task(
                _make_upload(name, data),
                b_uploads,
                keywords,
                background_tasks,
                None,
                None,
                tender_uploads,
                internal=True,
            )
            entry["task_no"] = created.get("task_no")
        except Exception as exc:
            entry["error"] = str(exc)
            logger.error("批量两两查重单家任务创建失败 a_name=%s, error=%s", name, exc)
        tasks_result.append(entry)
        if entry["task_no"]:
            for b_name in b_names:
                pairs.append({"a_name": name, "b_name": b_name, "task_no": entry["task_no"]})

    result = {
        "bidders": names,
        "tender_files": [name for name, _ in tender_payloads],
        "pair_total": len(names) * (len(names) - 1),
        "failed_task_count": sum(1 for item in tasks_result if item["error"]),
        "pairs": pairs,
        "tasks": tasks_result,
    }
    logger.info("批量两两查重创建完成 pair_total=%d, failed_task_count=%d",
                result["pair_total"], result["failed_task_count"])
    return result


def summarize_tasks(task_nos: list[str]) -> dict[str, Any]:
    """无状态批量查询：按任务号返回每对的剔除后/原始相似度与结果编号。"""
    if not 1 <= len(task_nos) <= 10:
        raise ValueError("VALIDATION_ERROR:一次最多查询 10 个任务")
    logger.info("批量聚合雷同结果 task_count=%d", len(task_nos))
    tasks_result: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    for task_no in task_nos:
        try:
            summary = get_summary(task_no)
        except ValueError as exc:
            tasks_result.append({"task_no": task_no, "status": "unavailable", "error": str(exc)})
            continue
        try:
            progress = get_status(task_no).get("progress")
        except ValueError:
            progress = None
        a_name = (summary.get("a_file") or {}).get("name")
        rows = summary.get("results") or []
        for row in rows:
            pairs.append({
                "task_no": task_no,
                "a_name": a_name,
                "b_name": row.get("b_file_name"),
                "compare_result_id": row.get("compare_result_id"),
                "adjusted_similarity": row.get("total_similarity"),
                "raw_similarity": row.get("raw_total_similarity"),
                "boilerplate_match_count": row.get("boilerplate_match_count"),
                "a_valid_chars": row.get("adjusted_char_total"),
                "matched_chars": (
                    round(row["total_similarity"] * row["adjusted_char_total"])
                    if row.get("adjusted_char_total")
                    else None
                ),
            })
        tasks_result.append({
            "task_no": task_no,
            "a_name": a_name,
            "status": summary.get("status"),
            "progress": progress,
            "result_count": len(rows),
        })
    done = sum(1 for pair in pairs if pair["compare_result_id"] is not None)
    failed = any(item["status"] in {"failed", "unavailable"} for item in tasks_result)
    overall = "completed" if pairs and done == len(pairs) else ("partial" if failed else "running")
    result = {
        "status": overall,
        "pair_total": len(pairs),
        "pair_done": done,
        "pairs": pairs,
        "tasks": tasks_result,
    }
    logger.info("批量聚合雷同结果完成 status=%s, pair_done=%d, pair_total=%d",
                overall, done, len(pairs))
    return result


def batch_status(task_nos: list[str]) -> dict[str, Any]:
    """批量查询任务状态，单个任务失败不中断整体请求。"""
    if not 1 <= len(task_nos) <= 10:
        raise ValueError("VALIDATION_ERROR:一次最多查询 10 个任务")
    logger.info("批量查询任务状态 task_count=%d", len(task_nos))
    items: list[dict[str, Any]] = []
    for task_no in task_nos:
        try:
            items.append(get_status(task_no))
        except ValueError as exc:
            message = _human_message(str(exc)) or str(exc)
            items.append({"task_no": task_no, "error": {"code": str(exc).partition(":")[0], "message": message}})
    logger.info("批量查询任务状态完成 count=%d", len(items))
    return {"items": items}


def _page_info(total: int, offset: int, limit: int | None) -> dict[str, int | None]:
    next_offset = offset + limit if limit is not None and offset + limit < total else None
    return {"offset": offset, "limit": limit, "total": total, "next_offset": next_offset}


def recover(task_no: str | None, order_no: str | None, contact: str | None) -> dict[str, Any]:
    with db_session() as conn:
        if order_no:
            row = conn.execute(
                """
                SELECT t.*, o.order_no, o.status AS order_status, o.contact AS order_contact
                FROM orders o JOIN tasks t ON t.id = o.task_id
                WHERE o.order_no = ?
                """,
                (order_no,),
            ).fetchone()
        elif task_no:
            row = conn.execute(
                """
                SELECT t.*, o.order_no, o.status AS order_status, o.contact AS order_contact
                FROM tasks t LEFT JOIN orders o ON o.task_id = t.id
                WHERE t.task_no = ?
                """,
                (task_no,),
            ).fetchone()
        else:
            raise ValueError("VALIDATION_ERROR")
        if not row:
            raise ValueError("TASK_NOT_FOUND")
        if contact and row["order_contact"] and contact != row["order_contact"]:
            raise ValueError("VALIDATION_ERROR")
        return {
            "task_no": row["task_no"],
            "order_no": row["order_no"],
            "mode": row["mode"],
            "task_status": row["status"],
            "unlock_status": row["unlock_status"],
            "order_status": row["order_status"],
            "can_view_detail": row["unlock_status"] != "locked",
            "expires_at": row["expires_at"],
        }


async def _save_task_files(
    task_no: str,
    task_id: int,
    a_file: UploadFile,
    b_files: list[UploadFile],
    tender_files: list[UploadFile] | None = None,
) -> None:
    with db_session() as conn:
        for index, upload in enumerate(tender_files or [], start=1):
            path, size = await save_upload(task_no, "R", upload, index)
            _insert_file(conn, task_id, "R", upload, path, size)
        a_path, a_size = await save_upload(task_no, "A", a_file)
        _insert_file(conn, task_id, "A", a_file, a_path, a_size)
        for index, upload in enumerate(b_files, start=1):
            path, size = await save_upload(task_no, "B", upload, index)
            _insert_file(conn, task_id, "B", upload, path, size)
        _update_task(conn, task_id, status="queued", progress=10)


def _insert_file(conn, task_id: int, role: str, upload: UploadFile, path: Path, size: int) -> None:
    conn.execute(
        """
        INSERT INTO task_files (
          task_id, role, original_name, stored_name, file_path, file_ext, mime_type, file_size,
          created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            task_id,
            role,
            upload.filename,
            path.name,
            str(path),
            path.suffix.lower(),
            upload.content_type,
            size,
            now_iso(),
            now_iso(),
        ),
    )


def _parse_file(file_row, task_no: str) -> tuple[Any | None, str | None]:
    """解析单个文件并落库（独立事务，成功/失败各自提交）。

    成功返回 (更新后的文件行, None)；失败返回 (None, 用户可读错误)。
    文件级结果单独提交，任务后续失败回滚也不会丢失具体失败原因。
    """
    file_id = file_row["id"]
    try:
        parsed = parse_document(Path(file_row["file_path"]), file_row["file_ext"])
        parsed_dir = task_storage_dir(task_no) / "parsed"
        stem = f"file-{file_id}"
        text_path = parsed_dir / f"{stem}.txt"
        json_path = parsed_dir / f"{stem}.json"
        write_parsed_files(parsed, text_path, json_path)
        with db_session() as conn:
            conn.execute(
                """
                UPDATE task_files
                SET parse_status = 'success', parsed_text_path = ?, parsed_json_path = ?, page_count = ?,
                    word_count = ?, sentence_count = ?, paragraph_count = ?, error_message = NULL, updated_at = ?
                WHERE id = ?
                """,
                (
                    str(text_path),
                    str(json_path),
                    parsed.page_count,
                    parsed.word_count,
                    parsed.sentence_count,
                    parsed.paragraph_count,
                    now_iso(),
                    file_id,
                ),
            )
            return conn.execute("SELECT * FROM task_files WHERE id = ?", (file_id,)).fetchone(), None
    except Exception as exc:
        message = _file_parse_error(exc)
        with db_session() as conn:
            conn.execute(
                "UPDATE task_files SET parse_status = 'failed', error_message = ?, updated_at = ? WHERE id = ?",
                (message, now_iso(), file_id),
            )
        return None, message


def _file_parse_error(exc: Exception) -> str:
    """把解析异常转换为统一 "CODE:说明" 格式的用户可读错误。"""
    raw = str(exc)
    code = raw.split(":", 1)[0]
    if code in ERROR_MESSAGES:
        return raw if ":" in raw else f"{code}:{ERROR_MESSAGES[code]}"
    return f"PARSE_FILE_FAILED:{ERROR_MESSAGES['PARSE_FILE_FAILED']}（{type(exc).__name__}）"


def _human_message(raw: str | None) -> str | None:
    """把 "CODE:用户可读说明" 剥离为纯中文；纯错误码也映射为中文；其余原样返回。"""
    if not raw:
        return None
    code, _, rest = raw.partition(":")
    if rest:
        return rest if code in ERROR_MESSAGES else raw
    return ERROR_MESSAGES.get(code, raw)


def _preflight_uploads(task_no: str, task_id: int) -> None:
    """上传后立即探测 PDF 文字层：扫描件/图片型/损坏文件在后台任务前给出明确提示。"""
    with db_session() as conn:
        files = conn.execute(
            "SELECT id, role, original_name, file_path, file_ext FROM task_files WHERE task_id = ? ORDER BY role, id",
            (task_id,),
        ).fetchall()
    for file_row in files:
        if (file_row["file_ext"] or "").lower() != ".pdf":
            continue
        try:
            assert_readable_pdf(Path(file_row["file_path"]))
        except ValueError as exc:
            with db_session() as conn:
                conn.execute(
                    "UPDATE task_files SET parse_status = 'failed', error_message = ?, updated_at = ? WHERE id = ?",
                    (str(exc), now_iso(), file_row["id"]),
                )
            label = {"A": "主标书", "R": "招标文件"}.get(file_row["role"], "对比文件")
            reason = _human_message(str(exc)) or "不支持该 PDF 文件"
            code = str(exc).partition(":")[0]
            if code not in {"SCAN_PDF_NOT_SUPPORTED", "PDF_INVALID", "TXT_ENCODING_INVALID"}:
                code = "PARSE_FAILED"
            raise ValueError(f"{code}:{label}（{file_row['original_name']}）无法用于查重：{reason}") from exc


def _parse_failure_error(label: str, failure: dict[str, str] | None) -> str:
    if not failure:
        return f"PARSE_FAILED:{label}文件缺失或无法解析，请重新上传后重试"
    reason = _human_message(failure["message"]) or "文件解析失败"
    return f"PARSE_FAILED:{label}（{failure['name']}）解析失败：{reason}"


def _save_compare_result(conn, task, a_file, b_file, a_doc, b_doc, result: dict[str, Any]) -> None:
    summary = result["summary"]
    cursor = conn.execute(
        """
        INSERT INTO compare_results (
          task_id, a_file_id, b_file_id, status, total_similarity, exact_similarity,
          rewrite_similarity, semantic_similarity, sentence_similarity, paragraph_similarity,
          format_similarity, metadata_similarity, keyword_hit_count, matched_sentence_count,
          matched_paragraph_count, raw_total_similarity, boilerplate_similarity,
          boilerplate_match_count, reference_char_ratio, adjusted_char_total, created_at, updated_at
        )
        VALUES (?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            task["id"],
            a_file["id"],
            b_file["id"],
            summary["total_similarity"],
            summary["exact_similarity"],
            summary["rewrite_similarity"],
            summary["semantic_similarity"],
            summary["sentence_similarity"],
            summary["paragraph_similarity"],
            summary["format_similarity"],
            summary["metadata_similarity"],
            summary["keyword_hit_count"],
            summary["matched_sentence_count"],
            summary["matched_paragraph_count"],
            summary.get("raw_total_similarity"),
            summary.get("boilerplate_similarity", 0),
            summary.get("boilerplate_match_count", 0),
            summary.get("reference_char_ratio", 0),
            summary.get("adjusted_char_total"),
            now_iso(),
            now_iso(),
        ),
    )
    compare_result_id = cursor.lastrowid
    result_dir = task_storage_dir(task["task_no"]) / "results"
    preview_path = result_dir / f"compare-{compare_result_id}-preview.json"
    detail_path = result_dir / f"compare-{compare_result_id}-detail.json"
    write_result_files(result, preview_path, detail_path)
    conn.execute(
        "UPDATE compare_results SET preview_json_path = ?, detail_json_path = ? WHERE id = ?",
        (str(preview_path), str(detail_path), compare_result_id),
    )
    for index, match in enumerate(result["matches"]):
        conn.execute(
            """
            INSERT INTO matched_segments (
              compare_result_id, match_type, similarity, a_text, b_text, a_position_json,
              b_position_json, a_char_count, is_preview, is_boilerplate, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                compare_result_id,
                match["match_type"],
                match["similarity"],
                match["a_text"],
                match["b_text"],
                json.dumps(match["a_position"], ensure_ascii=False),
                json.dumps(match["b_position"], ensure_ascii=False),
                match["a_char_count"],
                1 if index < task["preview_limit"] else 0,
                1 if match.get("is_boilerplate") else 0,
                now_iso(),
            ),
        )
    for hit in result["keyword_hits"]:
        conn.execute(
            """
            INSERT INTO keyword_hits (
              task_id, file_id, keyword, hit_text, position_json, context_before, context_after, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task["id"],
                hit["file_id"],
                hit["keyword"],
                hit["hit_text"],
                json.dumps(hit["position"], ensure_ascii=False),
                hit["context_before"],
                hit["context_after"],
                now_iso(),
            ),
        )
    for item in result["metadata_results"]:
        conn.execute(
            """
            INSERT INTO metadata_results (
              compare_result_id, field_name, a_value, b_value, similarity_type, is_highlighted, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                compare_result_id,
                item["field_name"],
                item["a_value"],
                item["b_value"],
                item["similarity_type"],
                1 if item["is_highlighted"] else 0,
                now_iso(),
            ),
        )
    for item in result["format_results"]:
        conn.execute(
            """
            INSERT INTO format_results (compare_result_id, item_name, a_value, b_value, similarity, description, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                compare_result_id,
                item["item_name"],
                item["a_value"],
                item["b_value"],
                item["similarity"],
                item["description"],
                now_iso(),
            ),
        )


def _require_compare_in_task(conn, task_no: str, compare_result_id: int):
    row = conn.execute(
        """
        SELECT t.*, cr.id AS compare_id, cr.a_file_id, cr.b_file_id, cr.detail_json_path, cr.preview_json_path
        FROM tasks t JOIN compare_results cr ON cr.task_id = t.id
        WHERE t.task_no = ? AND cr.id = ?
        """,
        (task_no, compare_result_id),
    ).fetchone()
    if not row:
        raise ValueError("TASK_NOT_FOUND")
    return row, row


def _task_by_no(conn, task_no: str):
    return conn.execute("SELECT * FROM tasks WHERE task_no = ?", (task_no,)).fetchone()


def _setting(conn, key: str, default: str) -> str:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def _update_task(conn, task_id: int, **fields) -> None:
    fields["updated_at"] = now_iso()
    assignments = ", ".join(f"{key} = ?" for key in fields)
    conn.execute(f"UPDATE tasks SET {assignments} WHERE id = ?", (*fields.values(), task_id))


def _mark_task_failed(task_no: str, message: str) -> None:
    with db_session() as conn:
        task = _task_by_no(conn, task_no)
        if task:
            # completed_at 作为任务结束时间，失败任务也落值以供通知模板「结束时间」字段使用
            _update_task(
                conn,
                task["id"],
                status="failed",
                progress=100,
                error_message=_human_message(message) or message,
                completed_at=now_iso(),
            )


def _status_message(status: str) -> str:
    return {
        "uploaded": "文件已上传",
        "queued": "任务排队中",
        "parsing": "正在解析文档",
        "checking": "正在查重",
        "awaiting_payment": "查重完成，等待支付解锁",
        "completed": "查重完成",
        "failed": "任务失败",
        "deleted": "任务数据已删除",
    }.get(status, status)
