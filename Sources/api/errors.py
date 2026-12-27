"""Safe HTTP errors: codes/messages only, never raw exception inputs."""

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from Sources.application.run_models import RunOperationError

ERRORS = {
    "RETRY_NOT_ALLOWED": (409, "Chỉ có thể thử lại lần thất bại hoặc bị hủy gần nhất của câu hỏi cuối."),
    "INVALID_EVENT_CURSOR": (400, "Mốc sự kiện không hợp lệ."),
    "EVENT_CURSOR_EXPIRED": (410, "Lịch sử sự kiện đã hết hạn. Hãy tải trạng thái lượt chạy."),
    "STREAM_LIMIT": (429, "Đã đạt giới hạn kết nối theo dõi."),
    "INVALID_CURSOR": (400, "Con trỏ phân trang không hợp lệ."),
    "NOT_FOUND": (404, "Không tìm thấy tài nguyên."),
    "ACTIVE_RUN_EXISTS": (409, "Bạn đang có một câu hỏi được xử lý."),
    "IDEMPOTENCY_CONFLICT": (409, "Khóa yêu cầu đã được dùng với nội dung khác."),
    "INVALID_IDEMPOTENCY_KEY": (400, "Idempotency-Key phải là UUID v4 hợp lệ."),
    "RUN_ALREADY_RUNNING": (409, "Lượt chạy đang được thực thi hoặc đã được nhận thực thi."),
    "RUN_NOT_EXECUTABLE": (409, "Lượt chạy không còn ở trạng thái có thể thực thi."),
    "QUEUE_FULL": (429, "Hàng đợi đã đầy. Vui lòng thử lại sau."),
    "SERVICE_UNAVAILABLE": (503, "Dịch vụ tạm không khả dụng."),
}


def error_response(request_id: str, status: int, code: str, message: str,
                   details: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {
        "code": code, "message": message, "retryable": status in {429, 503},
        "details": details or {},
    }, "request_id": request_id})


async def operation_error(request: Request, exc: RunOperationError) -> JSONResponse:
    status, message = ERRORS.get(exc.code, (500, "Không thể xử lý yêu cầu."))
    return error_response(request.state.request_id, status, exc.code, message, exc.details)


async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default response echoes body inputs and validator context.
    return error_response(request.state.request_id, 422, "VALIDATION_ERROR", "Dữ liệu yêu cầu không hợp lệ.")


async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    codes = {400: "INVALID_REQUEST", 404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED",
             406: "NOT_ACCEPTABLE", 413: "PAYLOAD_TOO_LARGE"}
    return error_response(request.state.request_id, exc.status_code,
                          codes.get(exc.status_code, "INVALID_REQUEST"), "Không thể xử lý yêu cầu HTTP.")
