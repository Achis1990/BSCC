import logging

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, Request, UploadFile

from app.config import INTERNAL_TOKEN
from app.schemas import TaskNosRequest
from app.services import tasks as task_service
from app.services.parser import ERROR_MESSAGES
from app.utils.api import fail, ok


logger = logging.getLogger("bscc.internal")

router = APIRouter(tags=["internal"])


def _require_internal_token(request: Request) -> None:
    """校验内部服务间令牌，配置为空时内部接口不可用。"""
    if not INTERNAL_TOKEN:
        raise fail("INTERNAL_TOKEN_DISABLED", "内部接口未配置访问令牌", 503)
    provided = request.headers.get("X-Internal-Token", "")
    if provided != INTERNAL_TOKEN:
        raise fail("INTERNAL_UNAUTHORIZED", "内部访问令牌无效", 401)


@router.post("/internal/tasks-pairwise")
async def create_pairwise(
    request: Request,
    background_tasks: BackgroundTasks,
    _auth: None = Depends(_require_internal_token),
    bidder_files: list[UploadFile] = File(...),
    tender_files: list[UploadFile] | None = File(None),
    keywords: str | None = Form(None),
):
    """批量两两查重：每家投标人创建一个任务，与其余每家比对。"""
    try:
        return ok(await task_service.create_pairwise(
            bidder_files, tender_files, keywords, background_tasks
        ))
    except ValueError as exc:
        code, message = _split_error(str(exc))
        raise fail(code, message)


@router.post("/internal/tasks/summary-batch")
def summarize_tasks(
    payload: TaskNosRequest,
    _auth: None = Depends(_require_internal_token),
):
    """批量聚合多个任务的雷同检测结果。"""
    try:
        return ok(task_service.summarize_tasks(payload.task_nos))
    except ValueError as exc:
        code, message = _split_error(str(exc))
        raise fail(code, message)


@router.post("/internal/tasks/status")
def batch_status(
    payload: TaskNosRequest,
    _auth: None = Depends(_require_internal_token),
):
    """批量查询任务状态，单个任务失败不中断整体。"""
    try:
        return ok(task_service.batch_status(payload.task_nos))
    except ValueError as exc:
        code, message = _split_error(str(exc))
        raise fail(code, message)


@router.get("/internal/tasks/{task_no}/results/{compare_result_id}/detail-extend")
def result_evidence(
    task_no: str,
    compare_result_id: int,
    request: Request,
    _auth: None = Depends(_require_internal_token),
    min_chars: int = Query(20, ge=0, le=500),
    types: str | None = Query(None, description="逗号分隔的匹配类型：exact,rewrite,semantic"),
    include_short: bool = Query(False),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """内部雷同证据查询，带内部令牌时绕过 C 端支付解锁。"""
    try:
        type_list = [t.strip() for t in (types or "").split(",") if t.strip()]
        return ok(task_service.get_evidence(
            task_no,
            compare_result_id,
            min_chars=min_chars,
            types=type_list or None,
            include_short=include_short,
            offset=offset,
            limit=limit,
            internal=True,
        ))
    except ValueError:
        raise fail("TASK_NOT_FOUND", "任务或结果不存在", 404)


def _split_error(raw: str) -> tuple[str, str]:
    if ":" in raw:
        code, message = raw.split(":", 1)
        return code, message
    messages = {
        **ERROR_MESSAGES,
        "VALIDATION_ERROR": "请求参数错误",
        "TASK_NOT_FOUND": "任务不存在",
        "ORDER_NOT_PAID": "订单未支付",
    }
    return raw, messages.get(raw, raw)
