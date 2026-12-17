"""Nguồn sự thật duy nhất về cấu hình.

Mọi địa chỉ DB, đường dẫn dữ liệu và tham số mặc định đều khai ở đây.
Không file nào khác được đọc os.environ.
"""
import os
from pathlib import Path
from typing import List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """Nạp .env vào os.environ. Tự viết vì python-dotenv không có trong .pydeps.

    Biến đã có sẵn trong môi trường thì KHÔNG ghi đè — cho phép ép giá trị khác
    lúc chạy test hay lúc chạy container mà không phải sửa file.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


# ── Databases ────────────────────────────────────────────────────────────
# Stack "app-*" là stack duy nhất có dữ liệu (đã kiểm tra 2026-08-06):
#   Mongo 11.760 frames / ES 11.487 docs / Milvus siglip_frames 11.760 rows.
# Cảnh báo: milvus-standalone publish ra 19531, KHÔNG phải 19530 (19530 là một
# Milvus rỗng không liên quan). Trỏ nhầm port sẽ ra 0 kết quả mà không báo lỗi.
MONGO_URI = _env("MONGO_URI", "mongodb://root:rootpass@localhost:27018/?authSource=admin")
MONGO_DB = _env("MONGO_DB", "videoindex")
ELASTIC_URI = _env("ELASTICSEARCH_URI", "http://localhost:19201")
ELASTIC_INDEX = _env("ELASTICSEARCH_INDEX", "frame_text")

# BM25P-NC (He et al. 2011), full frame-corpus snapshot. k1/k3 are paper
# defaults; b/alpha/window are AIC starting values, not fitted paper results.
ASR_CORPUS_PATH = Path(_env("ASR_CORPUS_PATH", str(BACKEND_ROOT / "data" / "asr_corpus.sqlite")))
BM25P_K1 = float(_env("BM25P_K1", "1.2"))
BM25P_K3 = float(_env("BM25P_K3", "1000"))
BM25P_B1 = float(_env("BM25P_B1", "0.75"))
BM25P_B2 = float(_env("BM25P_B2", "0.75"))
BM25P_ALPHA1 = float(_env("BM25P_ALPHA1", "1"))
BM25P_ALPHA2 = float(_env("BM25P_ALPHA2", "1"))
BM25P_WINDOW = int(_env("BM25P_WINDOW", "8"))
MILVUS_URI = _env("MILVUS_URI", "http://localhost:19531")

# DB riêng của backend cho giỏ đáp án — tách khỏi videoindex để không lẫn dữ liệu ingest.
BASKET_DB = _env("BASKET_DB", "aic_backend")

# ── Dữ liệu trên đĩa ─────────────────────────────────────────────────────
# DATA_ROOT chứa dataset/ và output/ (mặc định gốc repo, xem offline/paths.sh). Video gốc nằm ở
# dataset/<batch>/..., mọi thứ preprocessing sinh ra ở output/<batch>/. image_path trong Mongo do
# services/indexing ghi TƯƠNG ĐỐI VỚI DATA_ROOT ("output/batch1/layer_2/keyframes/pipeline_g/<video_id>/<kf>.jpg")
# nên chỉ cần DATA_ROOT; PIPELINE_G_ROOT/<video_id>/ còn giữ cho bản ghi cũ chỉ có
# tên file trần — xem MongoStore.resolve_image_path.
DATA_ROOT = Path(_env("DATA_ROOT", str(REPO_ROOT)))
PIPELINE_G_ROOT = DATA_ROOT / "output" / "batch1" / "layer_2" / "keyframes" / "pipeline_g"
KEYFRAME_ROOTS: List[Path] = [DATA_ROOT]
VIDEO_ROOTS: List[Path] = [DATA_ROOT / "output" / "video_faststart" / b for b in ("batch1", "batch2")]
# Bản phát 720p faststart (tuỳ chọn) — CHỈ cho /frame/video; không có file thì dùng video gốc.
PLAYBACK_ROOT = DATA_ROOT / "output" / "video_720"
# pts_ms thật (ffprobe) cho video VFR — chỉ bộ AIC2026 cũ (N001–N100) cần. Xem core/vfr_pts.py.
N_PTS_MS_PATH = DATA_ROOT / "output" / "n_pts_ms.jsonl"
# Thumbnail keyframe tạo sẵn bởi make_thumbs.py, đúng khổ lưới của UI
# (GRID_THUMB_WIDTH trong App.tsx) — /frame/image?w=THUMB_WIDTH đọc thẳng file,
# không decode/resize lúc chạy. Đổi một bên thì phải đổi bên kia và chạy lại script.
# Gộp mỗi video một file .pack (xem video.write_thumb_pack).
THUMB_WIDTH = 480
THUMB_ROOT = Path(_env("THUMB_ROOT", str(DATA_ROOT / "output" / "thumbs_480")))

# ── Model ────────────────────────────────────────────────────────────────
# SigLIP đã cache sẵn ở đây; trỏ HF_HOME vào để không phải tải lại 3,3 GB.
HF_HOME = _env("HF_HOME", str(REPO_ROOT / "offline" / "04_embedding_extraction" / ".model_cache" / "huggingface"))

# Máy dùng chung 8× RTX 2080 Ti 11 GB. Không được hardcode GPU 0 — nó thường đã
# bị người khác chiếm. Đặt SIGCLIP_GPU_ID để ép một card cụ thể cho retriever.
SIGCLIP_GPU_ID = os.environ.get("SIGCLIP_GPU_ID")
# fp16 giảm SigLIP so400m từ ~3,5 GB xuống ~1,8 GB, đủ để lọt vào phần VRAM còn
# trống trên máy chung. Sai số fp16 không đáng kể với retrieval (chỉ xếp hạng).
MODEL_DTYPE = _env("MODEL_DTYPE", "float16")
# Ngưỡng VRAM trống tối thiểu để dám nạp lên GPU; dưới mức này thì chạy CPU.
MIN_FREE_VRAM_MB = int(_env("MIN_FREE_VRAM_MB", "2500"))
# Model dịch Việt→Anh chạy tại chỗ, dự phòng cho /rewrite khi Gemini treo (xem
# core/models/translate.py). Nạp fp32 ~1.060 MB nên ngưỡng thấp hơn SigLIP.
TRANSLATE_MODEL_ID = _env("TRANSLATE_MODEL_ID", "VietAI/envit5-translation")
# Bản CTranslate2 của model trên, tạo bằng backend/prepare_translate.py.
TRANSLATE_CT2_DIR = _env("TRANSLATE_CT2_DIR", str(REPO_ROOT / "offline" / "04_embedding_extraction" / ".model_cache" / "envit5-ct2"))
MIN_FREE_VRAM_MB_TRANSLATE = int(_env("MIN_FREE_VRAM_MB_TRANSLATE", "1500"))
# Ghim model dịch vào một card cụ thể, tách khỏi card retriever tự chọn. Bỏ
# trống thì nó tự chọn card trống nhất như trước.
TRANSLATE_GPU_ID = os.environ.get("TRANSLATE_GPU_ID")


class GpuUnavailableError(Exception):
    """Không có GPU nào đủ VRAM trống — máy dùng chung đang bị chiếm hết.

    Cố tình KHÔNG lùi về CPU: trên máy 40 core dùng chung, CPU thường đã bị
    các pipeline khác chiếm hết (load average có lúc >300), nên encode trên
    CPU chậm hơn GPU hàng chục lần thay vì vài lần — coi như treo. Thà báo
    lỗi rõ ràng để retry/GPU watcher xử lý, còn hơn âm thầm chạy chậm.
    """


def pick_device(min_free_mb: int = None) -> str:
    """Chọn GPU còn nhiều VRAM nhất; ném lỗi nếu không card nào đủ chỗ.

    `min_free_mb` để nơi gọi tự khai nhu cầu của model mình nạp; bỏ trống thì
    dùng MIN_FREE_VRAM_MB.
    """
    need = MIN_FREE_VRAM_MB if min_free_mb is None else min_free_mb
    if SIGCLIP_GPU_ID:
        return "cuda:%s" % SIGCLIP_GPU_ID
    import subprocess

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            timeout=10,
        ).decode()
    except Exception as e:
        raise GpuUnavailableError("Khong goi duoc nvidia-smi: %s" % e)

    best_idx, best_free = None, -1
    for line in out.strip().splitlines():
        idx, free = [x.strip() for x in line.split(",")]
        if int(free) > best_free:
            best_idx, best_free = idx, int(free)
    if best_idx is not None and best_free >= need:
        return "cuda:%s" % best_idx
    raise GpuUnavailableError(
        "Khong co GPU nao con >= %dMB trong (may dang dung chung)" % need
    )


def pick_translate_device() -> str:
    """Card cho model dịch: TRANSLATE_GPU_ID nếu có, không thì tự chọn."""
    if TRANSLATE_GPU_ID:
        return "cuda:%s" % TRANSLATE_GPU_ID
    return pick_device(MIN_FREE_VRAM_MB_TRANSLATE)


def gpu_free_mb() -> dict:
    """VRAM trống hiện tại của từng card, {index: MB}. {} nếu không hỏi được.

    Dùng cho /health: người khác trên máy dùng chung phải tra được backend này
    đang giữ card nào và card đó còn lại bao nhiêu, thay vì phải tự đoán.
    """
    import subprocess

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            timeout=10,
        ).decode()
    except Exception:
        return {}
    return dict(
        (parts[0].strip(), int(parts[1]))
        for parts in (line.split(",") for line in out.strip().splitlines())
    )


with open(BACKEND_ROOT / "config" / "models.yaml") as f:
    MODEL_CONFIG = yaml.safe_load(f)

RETRIEVER = MODEL_CONFIG["search"]["retriever"]

# ── DRES (server chấm điểm cuộc thi) ────────────────────────────────────
DRES_BASE_URL = _env("DRES_BASE_URL", "https://eventretrieval.one")
DRES_USERNAME = _env("DRES_USERNAME", "")
DRES_PASSWORD = _env("DRES_PASSWORD", "")
# Server có thể có NHIỀU evaluation ACTIVE cùng lúc (run thật + run test), lúc đó
# "cái ACTIVE đầu tiên" là may rủi — đặt ID ở đây để chốt đúng run cần nộp.
DRES_EVALUATION_ID = _env("DRES_EVALUATION_ID", "")

# Số khung cố định của mỗi khối TRAKE trên team-strip (UI không chỉnh được).
TRAKE_SLOTS = int(_env("TRAKE_SLOTS", "7"))

# ── Gemini ───────────────────────────────────────────────────────────────
# Dịch vụ NGOÀI duy nhất của backend. Thiếu key thì mọi tính năng LLM tự tắt và
# hệ thống chạy y như trước — không được để nó thành phụ thuộc bắt buộc.
GEMINI_API_KEY = _env("GEMINI_API_KEY", "")
GEMINI_TIMEOUT = float(_env("GEMINI_TIMEOUT", "30"))
# DEPRECATED (2026-09-18): /rewrite giờ dùng model dịch tại chỗ, không còn gọi
# Gemini. Giữ lại biến để .env cũ không lỗi, nhưng giá trị không dùng ở đâu.
GEMINI_REWRITE_TIMEOUT = float(_env("GEMINI_REWRITE_TIMEOUT", "1.5"))

# ── AIC2026 Read API (services/indexing) ──────────────────────────────────────────
# Wrapper HTTP quanh CÙNG MỘT Milvus mà backend này cũng nối trực tiếp (cổng
# 19531 = milvus-standalone). Dùng làm đường tắt tuỳ chọn khi search chỉ còn
# đúng một video_id (xem core/read_api.py) — lỗi/không chạy thì tự lùi về
# Milvus tại chỗ, không phải phụ thuộc bắt buộc.
READ_API_BASE_URL = _env("READ_API_BASE_URL", "http://localhost:8021")
READ_API_KEY = _env("READ_API_KEY", "")

# ── Process ảnh/video riêng (image_main.py) ─────────────────────────────
# /frame/* (đọc đĩa + decode mp4, xem core/video.py) tách khỏi process search
# để không tranh GIL với các lượt /search CPU-bound (đo ở AGENTS.md §3.4:
# nhiều người search cùng lúc tuần tự hoá HOÀN TOÀN trên 1 GIL). Process này
# chỉ nghe localhost — main.py (process search) proxy /frame/* sang đây qua
# httpx nên UI vẫn chỉ thấy MỘT cổng 8445 ra ngoài.
IMAGE_BACKEND_URL = _env("IMAGE_BACKEND_URL", "http://127.0.0.1:8447")

# ── Tham số tìm kiếm mặc định ────────────────────────────────────────────
# Độ sâu retrieval, áp cho MỌI nhánh như nhau — vector lẫn text.
TOP_K = int(_env("TOP_K", "5000"))
# Trần `top_k` lúc validate request, khớp giới hạn của Milvus/services/indexing.
MILVUS_MAX_TOP_K = 16384
# Ô loại trừ: ẩn mọi frame có cosine SigLIP2 ≥ ngưỡng này với frame kéo vào.
# Đo 2026-09-25 trên 15 intro/trường quay: logo/hoạt hình ở 0.95 chỉ trúng chính
# nó, 0.97 sót tới 80% frame của vài intro, 0.85 ẩn nhầm cảnh thật cùng chủ đề
# (intro hạt gạo → cảnh gạo trong bản tin). Người dùng chọn 0.90. Cảnh trường
# quay thì ngưỡng nào cũng kéo theo người dẫn khác tập — UI hiện frame bị ẩn.
EXCLUDE_SIMILARITY = float(_env("EXCLUDE_SIMILARITY", "0.90"))
# Elasticsearch BÁO LỖI chứ không cắt bớt khi `size` vượt index.max_result_window.
# Chặn size của nhánh ocr/asr và của bộ lọc object.
ES_MAX_RESULT_WINDOW = 10000
MAX_ANSWERS = 100                            # trần cứng của đề: tối đa 100 dòng/truy vấn
# Trần "Load more" ở UI (2026-09-15) — CHỈ để duyệt/tìm ảnh đúng khi nó rớt
# ngoài top 100, KHÔNG liên quan điểm số (điểm chỉ tính R@1..R@100, tức
# MAX_ANSWERS). `results = ranked[:limit]` đã cắt từ `top_k` (5000) ứng viên
# CÓ SẴN nên xin thêm không tốn thêm tính toán gì, chỉ là trả về nhiều hơn.
MAX_ANSWERS_BROWSE = int(_env("MAX_ANSWERS_BROWSE", "500"))

# ── Late fusion (RRF) của mode simi ──────────────────────────────────────
# score(frame) = Σ weight / (RRF_K + rank). Chỉ TỈ LỆ giữa các weight có tác
# dụng, không cần cộng lại thành 1. Cố ý chỉ nằm ở config, không bao giờ thành
# tham số request — xem core/fusion.py.
#
# Weight trả lời đúng một câu: "hit hạng 1 của nhánh này đáng bằng hit hạng mấy
# của milvus?" — vì w/(60+1) = 1/(60+r) nên r = 61/w − 60. Với w=0.6 là hạng 42,
# w=0.4 là hạng 92.
#
# Vì sao OCR > ASR (đảo lại 2026-08-11, trước đó OCR 0.3 / ASR 0.5): **chữ OCR
# nằm TRONG frame, còn lời ASR thuộc về cả shot**. Transcript được copy cho mọi
# keyframe cùng shot (đo: 88.501 shot / 178.035 frame ≈ 2 frame chung một lời),
# nên ASR định vị được vùng chứ không phân biệt nổi frame — mà điểm thi ăn nặng
# ở R@1. Đo trên 40 frame ngẫu nhiên sau khi siết cách match (xem
# core/stores/elastic.py): OCR đưa frame đúng lên hạng 1 được 32%, ASR 28%.
RRF_K = int(_env("RRF_K", "60")) #he so muot
RRF_W_MILVUS = float(_env("RRF_W_MILVUS", "9"))
RRF_W_OCR = float(_env("RRF_W_OCR", "9"))
RRF_W_ASR = float(_env("RRF_W_ASR", "10"))
# Ba nhánh caption (BM25 + bge-m3 + Vietnamese_Embedding, cùng một weight). Đo hệ thống thật 2026-11-22 (60 câu, cả kho):
# short 0,360/0,415/0,377; long 0,567/0,736/0,741; user 0,340/0,497/0,517; short+chữ OCR 0,820/0,780/0,596.
# w=9 lấn nhánh OCR (9) nên chọn 3. 0 = tắt cả ba nhánh.
RRF_W_CAPTION = float(_env("RRF_W_CAPTION", "3"))
# `min_match` mặc định = tỉ lệ này nhân số query, làm tròn lên.
DEFAULT_MIN_MATCH_RATIO = float(_env("DEFAULT_MIN_MATCH_RATIO", "0.5"))

# Ràng buộc khoảng cách frame giữa 2 giai đoạn liên tiếp của TRAKE.
# 12 frame ~ 0,4s ở 30fps: đủ để hai keyframe khác nhau nhưng không quá gần.
TRAKE_MIN_GAP = int(_env("TRAKE_MIN_GAP", "12"))
TRAKE_MAX_GAP = int(_env("TRAKE_MAX_GAP", "9000"))   # ~5 phút ở 30fps
# Đơn vị frame_idx, port từ search_module/api/config/settings.py. Chuỗi càng
# dàn trải thời gian càng bị chiết khấu (0.5**(gap/half_life)) — xem
# core/align.py::chain_score.
CHAIN_DECAY_HALF_LIFE = int(_env("CHAIN_DECAY_HALF_LIFE", "5000"))
