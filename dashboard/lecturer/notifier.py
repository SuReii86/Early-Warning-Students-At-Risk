"""Gửi thông báo và lưu lịch sử hẹn gặp tách biệt hoàn toàn khỏi dataset.

- Chưa cấu hình biến môi trường SMTP -> chạy ở chế độ dev: ghi file `.eml` vào
  `dashboard/lecturer_storage/dev_outbox/` và ghi nhận rõ chưa gửi email thật.
- KHÔNG bao giờ tự động gửi: chỉ gọi hàm gửi sau khi giảng viên xem trước và xác nhận.
- Hạn chế log thông tin nhạy cảm: che một phần email trong file lịch sử JSONL,
  không lưu bất kỳ thuộc tính nhân khẩu học nào.
"""
from __future__ import annotations

import json
import os
import re
import smtplib
import uuid
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STORAGE_DIR = PROJECT_ROOT / "dashboard" / "lecturer_storage"
HISTORY_PATH = STORAGE_DIR / "sent_notifications.jsonl"
DEV_OUTBOX_DIR = STORAGE_DIR / "dev_outbox"

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def smtp_configured() -> bool:
    return bool(os.environ.get("SMTP_HOST") and os.environ.get("SMTP_FROM"))


def mask_email(email: str) -> str:
    """Che một phần địa chỉ email để giảm lưu trữ thông tin cá nhân trong log."""
    email = email.strip()
    if "@" not in email:
        return "***"
    local, domain = email.split("@", 1)
    if len(local) <= 2:
        masked_local = local[0] + "***"
    else:
        masked_local = local[:2] + "***" + local[-1]
    return f"{masked_local}@{domain}"


def build_default_email(
    id_student: int,
    course_name: str,
    code_module: str,
    presentation: str,
    week: int,
    reasons: list[dict[str, Any]],
) -> tuple[str, str]:
    """Sinh tiêu đề và nội dung email mặc định mang giọng văn hỗ trợ, không dán nhãn."""
    subject = f"Hỏi thăm tình hình học tập môn {course_name} ({code_module}) – Tuần {week}"
    bullets = [f"- {r['email_bullet']}" for r in reasons[:3]]
    bullets_txt = "\n".join(bullets) if bullets else (
        f"- Thầy/cô muốn trao đổi nhanh về tiến độ học tập môn {course_name} tính đến tuần {week}."
    )
    body = (
        f"Chào em (MSSV {id_student}),\n\n"
        f"Thầy/cô gửi email này để hỏi thăm tình hình học tập của em ở môn "
        f"{course_name} ({code_module}, học kỳ {presentation}) tính đến tuần {week}. "
        f"Một vài điểm thầy/cô ghi nhận gần đây:\n\n"
        f"{bullets_txt}\n\n"
        "Mục đích của buổi trao đổi là lắng nghe khó khăn em đang gặp phải "
        "và cùng tìm cách hỗ trợ kịp thời, không phải đánh giá năng lực của em. "
        "Rất mong em sắp xếp thời gian trao đổi cùng thầy/cô theo lịch gợi ý bên dưới "
        "hoặc phản hồi lại khung giờ thuận tiện hơn.\n\n"
        "Thân mến,\n"
        "Giảng viên phụ trách môn học"
    )
    return subject, body


def validate_notification_form(
    instructor_name: str,
    recipient_email: str,
    subject: str,
    body: str,
    meeting_dt: datetime,
    location: str,
    now: datetime | None = None,
) -> list[str]:
    """Kiểm tra dữ liệu form; trả về danh sách thông báo lỗi tiếng Việt."""
    errors: list[str] = []
    ref_now = now or datetime.now()

    if not instructor_name.strip():
        errors.append("Vui lòng nhập tên giảng viên gửi thông báo.")
    if not recipient_email.strip() or not EMAIL_RE.match(recipient_email.strip()):
        errors.append("Địa chỉ email sinh viên không hợp lệ.")
    if not subject.strip():
        errors.append("Vui lòng nhập tiêu đề thông báo.")
    if not body.strip():
        errors.append("Vui lòng nhập nội dung thông báo.")
    if meeting_dt <= ref_now:
        errors.append("Ngày giờ hẹn gặp phải ở trong tương lai.")
    if not location.strip():
        errors.append("Vui lòng nhập địa điểm hoặc hình thức gặp (phòng/link).")
    return errors


def compose_full_body(
    body: str,
    meeting_dt: datetime,
    location: str,
    notes: str,
    instructor_name: str,
) -> str:
    meeting_str = meeting_dt.strftime("%H:%M ngày %d/%m/%Y")
    extra = (
        f"\n\n---\n"
        f"Đề xuất lịch hẹn trao đổi:\n"
        f"• Thời gian: {meeting_str}\n"
        f"• Địa điểm / Hình thức: {location.strip()}\n"
    )
    if notes.strip():
        extra += f"• Ghi chú thêm: {notes.strip()}\n"
    extra += f"• Người gửi: {instructor_name.strip()}"
    return body.strip() + extra


def send_notification(
    instructor_name: str,
    recipient_email: str,
    subject: str,
    body: str,
    meeting_dt: datetime,
    location: str,
    notes: str,
    id_student: int,
    code_module: str,
    presentation: str,
    week: int,
    reason_ids: list[str],
) -> dict[str, Any]:
    """Thực thi gửi (SMTP nếu có biến môi trường, ngược lại chế độ dev ghi file .eml).

    Ghi lịch sử vào `dashboard/lecturer_storage/sent_notifications.jsonl` — tách biệt
    hoàn toàn khỏi `new_dataset/` và `artifacts_uit*`.
    """
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    nid = uuid.uuid4().hex[:10]
    sent_at = datetime.now().isoformat(timespec="seconds")
    full_body = compose_full_body(body, meeting_dt, location, notes, instructor_name)

    msg = EmailMessage()
    msg["Subject"] = subject.strip()
    msg["To"] = recipient_email.strip()
    msg["From"] = os.environ.get("SMTP_FROM", "giangvien-dev@uit.local")
    msg.set_content(full_body)

    if smtp_configured():
        host = os.environ["SMTP_HOST"]
        port = int(os.environ.get("SMTP_PORT", "587"))
        user = os.environ.get("SMTP_USER", "")
        password = os.environ.get("SMTP_PASS", "")
        use_tls = os.environ.get("SMTP_USE_TLS", "1").strip() != "0"

        with smtplib.SMTP(host, port, timeout=15) as server:
            if use_tls:
                server.starttls()
            if user:
                server.login(user, password)
            server.send_message(msg)
        mode = "smtp"
        status = "Đã gửi qua máy chủ email (SMTP)"
        dev_file = None
    else:
        DEV_OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = DEV_OUTBOX_DIR / f"{stamp}_{id_student}_{nid}.eml"
        out_file.write_bytes(msg.as_bytes())
        mode = "dev"
        status = "Chế độ thử nghiệm (dev): chưa gửi email thật, đã lưu tệp xem trước"
        dev_file = str(out_file.relative_to(PROJECT_ROOT))

    record = {
        "notification_id": nid,
        "sent_at": sent_at,
        "instructor_name": instructor_name.strip(),
        "mode": mode,
        "status": status,
        "recipient_email_masked": mask_email(recipient_email),
        "id_student": int(id_student),
        "code_module": code_module,
        "code_presentation": presentation,
        "cutoff_week": int(week),
        "subject": subject.strip(),
        "meeting_at": meeting_dt.isoformat(timespec="minutes"),
        "location": location.strip(),
        "notes": notes.strip(),
        "reason_ids": list(reason_ids),
        "body_preview": full_body[:400],
        "dev_file": dev_file,
    }
    with HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_notification_history(id_student: int | None = None) -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    items: list[dict[str, Any]] = []
    with HISTORY_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if id_student is None or int(rec.get("id_student", -1)) == int(id_student):
                items.append(rec)
    items.reverse()
    return items
