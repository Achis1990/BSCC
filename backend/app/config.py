from pathlib import Path
import os

from dotenv import load_dotenv

# 先加载 .env，再读取环境变量，保证本地 .env 配置生效。
load_dotenv()


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
DB_PATH = DATA_DIR / "bscc.sqlite3"
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///" + str(DB_PATH))
# 内部服务间调用令牌，用于雷同检测等内部接口鉴权；为空时内部接口不可用。
INTERNAL_TOKEN = os.getenv("BSCC_INTERNAL_TOKEN", "")
# 本地开发可关闭“支付宝优惠订单过期关单”后台任务，避免数据库网络抖动时反复刷错误日志。
DISABLE_PROMO_WORKER = os.getenv("BSCC_DISABLE_PROMO_WORKER", "").strip().lower() in {"1", "true", "yes"}

DEFAULT_SETTINGS = {
    "price_per_b_file_cents": "1000",
    "free_b_file_limit": "1",
    "promo_enabled": "false",
    "promo_price_per_b_file_cents": "100",
    "promo_order_countdown_seconds": "300",
    "promo_ends_at": "",
    "promo_note": "限时活动，仅限当前批次查重任务",
    "promo_badge": "限时特惠",
    "promo_countdown_enabled": "true",
    "promo_loss_aversion_text": "错过后将恢复原价",
    "preview_segment_limit": "3",
    "result_retention_days": "7",
    "customer_service_wechat": "customer_service_wechat",
    "customer_service_email": "support@example.com",
    "system_notice": "",
    "site_base_url": "",
    "site_title": "标书查重系统",
    "home_tags": '["无需登陆","基础免费","不限页数","不限大小","开箱即用"]',
    "threshold_exact": "1.0",
    "threshold_rewrite": "0.82",
    "threshold_semantic": "0.68",
    "alipay_enabled": "false",
    "alipay_gateway": "",
    "alipay_app_id": "",
    "alipay_notify_url": "",
    "alipay_private_key": "",
    "alipay_public_key": "",
    "wechat_enabled": "false",
    "wechat_app_id": "",
    "wechat_mch_id": "",
    "wechat_api_v2_key": "",
    "wechat_notify_url": "",
    "notify_enabled": "true",
    "notify_template_id": "0EWR6EdE5PZwTy3op4CIwxMH950vcLvBdPT5tBD1jkA",
    "wechat_app_secret": "",
    "wechat_mini_app_id": "",
    "mp_notify_enabled": "false",
    "mp_app_id": "",
    "mp_app_secret": "",
    "mp_verify_token": "",
    "mp_notify_template_id": "",
    "mp_qrcode_url": "",
}
