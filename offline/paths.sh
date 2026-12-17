# Đường dẫn dữ liệu dùng chung cho mọi bước offline (source, không chạy trực tiếp).
# Mỗi bước chỉ ĐỌC dataset/ và output của bước trước, mọi thứ sinh ra ghi vào output/<batch>/.
#   BATCH=batch2 ./run.sh                  # đổi batch
#   DATA_ROOT=/path VIDEO_DIR=/path ...    # dữ liệu nằm ngoài repo
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT}"
BATCH="${BATCH:-batch1}"
VIDEO_DIR="${VIDEO_DIR:-$DATA_ROOT/dataset/$BATCH/videos}"
OUT="${OUT:-$DATA_ROOT/output/$BATCH}"
