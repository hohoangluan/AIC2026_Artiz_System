"""Truy cập Elasticsearch, hai vai trò tách bạch.

- `search_ocr` / `search_asr` / `search_objects` trả DANH SÁCH XẾP HẠNG theo
  BM25, làm nhánh cho late fusion (mode simi, xem core/fusion.py).
- `filter_keys` trả TẬP KHOÁ không thứ tự, làm bộ lọc cứng (mode chain).

Điểm BM25 không bao giờ được cộng thẳng vào điểm cosine: hai thang khác bản
chất (BM25 không chặn trên, cosine trong [-1,1]). RRF giải chuyện đó bằng cách
chỉ dùng thứ hạng, nên ES góp được vào xếp hạng mà không cần chỉnh trọng số
theo từng truy vấn.

⚠️ **Tokenizer đổi từ `vi_tokenizer` sang `standard` cho cả `vi_analyzer` và
`vi_analyzer_strict` (2026-09-15), index `frame_text` đã reindex xong (195.823
doc, 0 lỗi).** Lý do: `vi_tokenizer` ghép cụm nhiều âm tiết KHÔNG liền kề trong
câu thành MỘT token khi phân tích câu truy vấn (vd query "cá bột" → 1 token
`"cá bột"`), trong khi transcript thật có "cá" và "bột" nằm cách xa nhau nên
được tách thành 2 token riêng — hai bên không khớp nhau → **0 kết quả tuyệt
đối** dù cả hai từ đều có trong dữ liệu (đo trên ES sống: `search_asr("cá",…)`
20 hit, `search_asr("bột",…)` 20 hit, `search_asr("cá bột",…)` 0 hit, kể cả
`match` trần không ràng buộc gì). `standard` tách đúng từng từ một
(`"cá bột"` → `["cá","bột"]`), sửa triệt để ca này.

Mọi đoạn docstring bên dưới nói về hành vi GHÉP CỤM của `vi_tokenizer` (ví dụ
"châu đốc" → token `"chau doc"`, "thực hiện" → `"thuc hien"`) là **lịch sử của
tokenizer CŨ, không còn đúng với index sống hiện tại** — giữ lại nguyên văn vì
đó là log quyết định thật (không xoá), nhưng đừng suy luận hành vi hiện tại từ
chúng. Hệ quả cần biết: lý luận fuzziness=1 dựa trên "một token ghép mất đúng
1 ký tự có dấu = edit-distance 1" (xem docstring `search_asr`/`search_ocr`)
không còn áp dụng nguyên vẹn vì token giờ ngắn hơn (từng từ) — **chưa benchmark
lại R@k sau đổi tokenizer**, theo văn hoá của file này nên đo trước khi tin có
lợi/hại thật.

⚠️ **`fuzziness` đổi lại từ `1` (cố định) sang `AUTO`, 2026-09-15, NGAY SAU khi
đổi tokenizer ở trên — theo yêu cầu người dùng, hệ quả trực tiếp của đổi
tokenizer.** Lý do `fuzziness=1` từng được chọn (2026-08-21, xem cảnh báo dưới
từng hàm) là để tránh `AUTO` cho edit-distance-2 trên token ĐÃ GHÉP 2+ âm tiết
bởi `vi_tokenizer` (vd `"chau doc"`, 8 ký tự) — token dài kiểu đó tha 2 ký tự
dễ khớp nhầm sang nghĩa khác. Từ khi tokenizer đổi sang `standard` (tách từng
từ, token giờ ngắn — phần lớn từ tiếng Việt 2-6 ký tự sau bỏ dấu), tiền đề đó
không còn: `AUTO` map độ dài token → độ tha lỗi (0 ký tự cho token ≤2, 1 ký tự
cho 3-5, 2 ký tự cho ≥6) đúng theo TỪNG TỪ riêng thay vì một cụm ghép dài giả
tạo. **Chưa benchmark lại R@k cho thay đổi này** — cùng tình trạng "chưa đo"
như đổi tokenizer ở trên, nên đo cả hai cùng lúc nếu cần con số thật.
"""
import re
import hashlib
import json
import threading
import unicodedata
from typing import List, Optional, Sequence, Set

from elasticsearch import Elasticsearch

from config import settings
from core.asr_ranking import BM25PConfig
from core.errors import RetrievalUnavailable
from core.stores.asr_corpus import AsrCorpus
from core.schemas import Filters


def _strip_diacritics(text: str) -> str:
    """Bỏ dấu tiếng Việt — `ocr_text` thô luôn KHÔNG dấu (xem docstring
    `search_ocr`), nên gõ có dấu bị vi_tokenizer tách từ ghép khác hẳn cách
    tách của văn bản không dấu (đo trên ES sống 2026-08-27: "múi câu" có dấu
    tách thành 2 token `mui`+`cau` rời, không dấu gộp thành 1 token `mui cau`
    — hai token set không khớp nhau, mọi should/must đều trượt). Chỉ dùng cho
    `search_ocr`, KHÔNG dùng cho `search_asr` — `transcript` (Whisper) có dấu
    chuẩn, strip đi sẽ hỏng khớp đúng ở đó.
    """
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", text).replace("đ", "d").replace("Đ", "D")


class ElasticStore:
    def __init__(self, uri: str = None, index: str = None):
        self.index = index or settings.ELASTIC_INDEX
        self.client = Elasticsearch(uri or settings.ELASTIC_URI, request_timeout=30)
        self._corpus_lock = threading.Lock()
        self._corpus_reader = None
        self._corpus_stamp = None

    def _ranked(
        self, query: dict, top_k: int, video_ids: Optional[Sequence[str]] = None
    ) -> List[str]:
        """Chạy một truy vấn có chấm điểm, trả frame_key theo đúng thứ tự BM25.

        `video_ids` phải đẩy xuống ES chứ không lọc ở Python: nhánh text không đi
        qua Milvus nên không hưởng được phạm vi video đã đẩy xuống ở nhánh vector,
        bỏ qua thì chọn video rồi thêm OCR lại lòi ra frame ngoài phạm vi.
        """
        return ["%s:%d" % (h["fields"]["video_id"][0], h["fields"]["frame_idx"][0])
                for h in self._ranked_hits(query, top_k, video_ids)]

    def _ranked_hits(self, query, top_k, video_ids=None):
        if video_ids:
            query = {"bool": {"must": [query, {"terms": {"video_id": list(video_ids)}}]}}
        res = self.client.search(
            index=self.index,
            query=query,
            size=min(top_k, settings.ES_MAX_RESULT_WINDOW),
            # Đọc _source buộc ES giải nén cả caption/OCR/transcript của từng hit: nhánh caption
            # 2000 hit mất 150ms, chỉ đọc doc values còn 53ms, cùng thứ tự (đo 2026-12-17).
            source=False,
            stored_fields="_none_",
            docvalue_fields=["video_id", "frame_idx"],
        )
        return res["hits"]["hits"]

    def _ranked_scored(self, query, top_k, video_ids=None):
        return [("%s:%d" % (h["fields"]["video_id"][0], h["fields"]["frame_idx"][0]), h["_score"])
                for h in self._ranked_hits(query, top_k, video_ids)]

    def search_ocr(
        self, text: str, top_k: int, video_ids: Optional[Sequence[str]] = None
    ) -> List[str]:
        """BM25 trên chữ hiện trong khung hình. `must` minimum_should_match "2<75%" + hai `should` boost.

        Mặc định của `multi_match` là OR + fuzzy, và trên kho này nó hỏng thật:
        logo đài, thanh chữ chạy, chú thích lặp ở hàng chục nghìn frame, nên
        "CHÙA MỘT CỘT" khớp mọi frame chỉ cần có chữ "CHÙA". Đo 2026-08-11 (40
        frame ngẫu nhiên, gõ đúng chữ của CHÍNH frame đó): OR+fuzzy đưa frame
        đúng lên hạng 1 được 22% và vào top5 32%; `operator=and` không fuzzy đạt
        **32% / 42%**. Ban đầu bỏ fuzzy luôn vì tưởng nó chỉ nới thêm tập khớp
        vốn đã quá rộng.

        ⚠️ Sửa lại 2026-08-11 (cùng ngày, sau khi đo trên dữ liệu batch1 SỐNG):
        phép đo trên giả định `ocr_api` (bản đã phục hồi dấu) có sẵn, nhưng thực
        tế `ocr_api` mới phủ **0,4% kho** (707/178.035 — job phục hồi
        `offline/03_ocr/ocr/corrector.py` chưa chạy hết batch1). 99,6% frame chỉ
        còn `ocr_text` thô, tự mô tả là "MẤT KÝ TỰ và MẤT DẤU" — ví dụ đo được:
        `ocr_text` = "...THC HIEN PHAP LUAT..." (thiếu chữ U), gõ đúng chính tả
        "thực hiện pháp luật" thì `operator=and` không fuzzy **loại thẳng frame
        này** (0/244 kết quả). Thêm `fuzziness=AUTO` (vẫn giữ `operator=and`,
        khác hẳn tổ hợp OR+fuzzy cũ) tha được lỗi 1 ký tự trong khi vẫn đòi đủ
        MỌI từ khớp — đo lại "chùa một cột": OR+fuzzy 12.960 hit (vỡ trận),
        `operator=and` suông 0 hit (quá tay), `operator=and` + fuzzy 20 hit.
        Không phải thuốc chữa hết: `vi_tokenizer` gộp từ ghép tiếng Việt thành
        MỘT token trước khi so khớp ("thực hiện" → token `"thuc hien"`), OCR vỡ
        1 ký tự có thể đổi luôn ranh giới tách từ ("THC HIEN" tách thành 2 token
        `thc`+`hien` riêng biệt) — lúc đó fuzzy ở cấp token không cứu được vì nó
        so khớp từng token, không so khớp lại ranh giới câu.

        Thêm 2026-08-15: bọc thành `bool` với một `should` KHÔNG fuzzy (boost=3)
        để frame khớp chính xác xếp trên frame chỉ khớp nhờ fuzzy — `operator=and`
        chỉ đếm đủ từ, không phân biệt từ nào phải sửa chính tả mới khớp. Recall
        không đổi (`should` chỉ cộng điểm). Đo trên ES sống cùng ngày (3 câu):
        **top5 y hệt bản không có should** — trên nhánh OCR nó trung tính, giữ lại
        vì bên `search_asr` đo được có lợi thật và hai nhánh nên cùng hình dạng.

        ⚠️ **ĐÃ THỬ VÀ BỎ 2026-08-15 (lần 1): đổi `must` sang OR + `should` `2<75%`
        boost 5 theo đúng cấu trúc `services/indexing/indexdb/read.py`, KHÔNG giữ AND ở đâu
        cả.** Ý tưởng là "must lo recall, should lo xếp hạng" để tránh bẫy gõ DƯ
        từ của `operator=and`. Đo trên ES sống thì nó **TỆ HƠN** ở đúng ca định
        cứu: query 5 từ "chùa một cột hà nội", frame mốc `L21_V005:14811` đang
        **hạng 1** với `operator=and` tụt xuống **hạng 9**, 8 chỗ đầu bị rác
        chiếm. Lý do: `2<75%` của 5 từ = 3, nên frame chỉ khớp 3 từ phổ biến
        ("một"/"hà"/"nội") vẫn ăn trọn boost, mà BM25 chuẩn hoá độ dài đẩy frame
        OCR ngắn lên trên.

        ⚠️ **`must=and` VẪN LÀ RÀO CẢN CỨNG THẬT — sửa lại 2026-08-15 (lần 2)
        sau khi đo đúng chỗ lần 1 bỏ sót.** Lần 1 đo bằng `size=100` trên đúng
        câu cắt từ OCR của chính frame đó nên AND luôn khớp — không đo được cái
        `must=and` thật sự làm: LOẠI HẲN candidate trước khi RRF kịp thấy. Đo lại
        ở **`size=5000` (= `TOP_K` thật của hệ thống)**, 40 query ngẫu nhiên:
        `operator=and` trả **trung vị 473 candidate**, có 5/40 query trả DƯỚI 20
        — tức nhánh OCR gần như tắt hẳn cho query đó trước khi RRF chạy, bất kể
        `should` boost cỡ nào. Đổi `must` sang OR (giữ nguyên toàn bộ điều kiện
        AND cũ nhưng dời xuống `should`, boost=20) thì **tìm thấy nhiều hơn**
        (29→38/40 lọt top100) mà **không đánh đổi độ chính xác** (R@1 7=7,
        R@20 20=20 khi cùng đo ở size=5000) — kết luận "recall 20→12.960 hit
        không mua được gì" ở lần 1 chỉ đúng khi so ở `size=100`; đo đúng `TOP_K`
        thật thì recall đó chính là cái RRF cần để không loại oan candidate ngay
        từ vòng ES.

        ⚠️ Cái giá đã biết lúc đổi sang OR trần: ES round-trip trung vị 47ms (AND)
        → 266ms (OR), vì OR phải chấm điểm nhiều candidate hơn hẳn — `should`
        không lọc bớt gì cả nên `size=5000` gần như LUÔN kịch trần (trung vị đúng
        5000/5000 candidate trả về, tức ES phải chấm điểm toàn bộ 178.035 doc mà
        chỉ có 1 từ khớp fuzzy). **Đừng đổi tiếp mà không đo lại `size=5000`** —
        mọi phép đo ở `size=100` trên nhánh này đều đánh giá SAI việc `must`
        loại candidate.

        ⚠️ **`must` đổi từ OR TRẦN sang `minimum_should_match="2<75%"` (2026-08-15,
        LẦN BA cùng ngày, theo đề xuất người dùng "không nên AND, nên
        minimum_should_match").** OR trần hoá ra để lọt QUÁ nhiều — với `size=5000`
        gần như mọi query đều kịch trần vì chỉ cần 1 từ khớp fuzzy là đủ vào
        candidate, kể cả frame chỉ trùng ngẫu nhiên một âm tiết phổ biến. Đo lại
        40 query ở `size=5000`, so `must`=OR trần vs `must`=`2<75%`:

            OR trần        candidate trung_vị=5000  R@1=7 R@5=12 R@20=16 R@100=23  tìm_thấy=38/40
            msm "2<75%"    candidate trung_vị=4683  R@1=7 R@5=12 R@20=16 R@100=23  tìm_thấy=36/40

        R@k GIỐNG HỆT NHAU — `minimum_should_match` không mất độ chính xác gì so
        với OR trần, chỉ mất 2/40 ca rơi ra ngoài top100 (không ảnh hưởng 5 mốc
        chấm điểm của giải, tất cả ≤R@100). Đổi lại: ES round-trip trung vị
        **275ms → 173ms**, và trên ca cụ thể "Việt Nam ơi" OCR vỡ thành "OL"
        (`L21_V014:4095`, query "ca khuc viet nam oi") — hạng **13** với `2<75%`
        so với hạng 17 với OR trần, ES chỉ phải chấm **173 candidate** thay vì
        5000. `minimum_should_match` vẫn đòi khớp PHẦN LỚN từ (không phải chỉ 1
        như OR) nên lọc rác hiệu quả hơn mà không đụng tới ràng buộc CỨNG khiến
        AND loại oan candidate.

        ⚠️ **`fuzziness` đổi từ `AUTO` sang `1` (cố định), 2026-08-21 — bug thật
        do người dùng phát hiện qua ảnh chụp UI.** `vi_tokenizer` gộp cụm 2 âm
        tiết thành MỘT token trước khi so khớp (`"châu đốc"` → token `"chau
        doc"`, 8 ký tự — xem cảnh báo `vi_tokenizer` ở trên). `fuzziness=AUTO`
        cho token >5 ký tự cho phép sai lệch **2 ký tự**, nhưng 2 ký tự trên một
        token đã gộp 2 từ là quá lỏng: `"chau doc"` cách `"cham soc"` (= "chăm
        sóc", nghĩa khác hẳn) đúng 2 ký tự (`u→m`, `d→s`) nên fuzzy coi là khớp
        — không phải lỗi OCR, mà là NHẦM SANG TỪ KHÁC. Đo trên ES sống, query
        "lên châu đốc" (`len` + `chau doc` sau tokenize, `minimum_should_match
        "2<75%"` với đúng 2 token nghĩa là bắt buộc khớp CẢ HAI): hạng 2-5/25
        (`L22_V016_*`, `L22_V009_*`, điểm 138-142, sát nút hạng 1 = 148) là các
        frame nói về "chăm sóc y tế"/"kết quả bầu cử" — **không hề nhắc Châu
        Đốc** — lọt qua nhờ `"chau doc"`→`"cham soc"` và `"len"`→`"lon"` (3 ký
        tự, sai 1) cùng fuzzy khớp. `_explain` xác nhận: frame hạng 7
        (`L28_V011_000234_kf0001`, 116đ, lặp "Chau Doc" thật ~5-6 lần) **không
        hề chứa chữ "lên"** — lọt `must` chỉ vì token `"leo"` (từ "Leo dinh
        Nghệ An", không liên quan) fuzzy khớp `"len"` (sai 1 ký tự, đúng ngưỡng
        AUTO cho token 3 ký tự). Đổi `fuzziness: 1` (thay vì bỏ hẳn fuzzy — bỏ
        hẳn tái hiện đúng lỗi "operator=and suông 0 hit" đã ghi ở trên) xoá sạch
        8/25 hit rác này khỏi cùng truy vấn, hạng 1 không đổi (148.68 — vẫn tìm
        được, chỉ khác không còn rác cạnh tranh điểm).

        ⚠️ **Benchmark 40 câu (2026-08-21, cắt 6 từ liên tiếp từ chính ocr_text
        rồi tìm lại, so `fuzziness=AUTO` cũ vs `fuzziness=1` mới):**

            AUTO (cũ)            R@1=20 R@5=35 R@20=40 R@100=40  tìm_thấy=40/40
            fuzziness=1 (mới)    R@1=20 R@5=34 R@20=40 R@100=40  tìm_thấy=40/40

        Gần như trung tính (mất đúng 1/40 ở R@5, không mất gì ở R@1/20/100,
        không mất recall — 40/40 cả hai bản). Hợp lý: benchmark này cắt
        NGUYÊN VĂN từ chính OCR của frame nên không cần fuzzy mới tìm lại
        được — nó đo "siết fuzzy có làm mất recall của khớp CHÍNH XÁC không",
        không đo trực tiếp việc chặn false-positive (đã đo riêng ở trên bằng
        `_explain`). Kết luận: cái giá của việc vá bug fuzzy-nhầm-từ là gần
        như bằng 0 trên câu tìm kiếm thông thường.

        ⚠️ **Cả 3 `should` đổi từ `multi_match` thường sang `constant_score`
        (2026-08-21, theo yêu cầu người dùng)** — cùng bug đã vá bên
        `search_asr` (xem cảnh báo "should operator=and boost=5 đổi sang
        constant_score" ở đó): `multi_match` BM25 thường không đòi vị trí, nên
        một `ocr_text` DÀI (banner/chữ chạy tích luỹ nhiều dòng, hoặc OCR gộp
        nhiều khung phụ đề liên tiếp) chứa RẢI RÁC đủ từ khớp vẫn được cộng
        điểm theo term-frequency, ăn ngang hoặc hơn một frame khớp đúng nhưng
        `ocr_text` ngắn — người dùng phát hiện qua ảnh chụp UI thật (ảnh có
        nhiều lần chữ trùng truy vấn xếp trên ảnh khớp đúng một lần). Bọc
        `constant_score` biến cả 3 thành tín hiệu NHỊ PHÂN (đúng boost cố định
        20/5/3, không hơn), giữ nguyên thứ bậc `operator=and+fuzzy` (20) >
        `minimum_should_match` (5) > `operator=and` không fuzzy (3) — chỉ khác
        không còn phụ thuộc độ dài văn bản. `must` KHÔNG đổi — cùng lý do đã
        giải thích ở `search_asr`: nó vừa lọc vừa là tín hiệu xếp hạng dự
        phòng khi không frame nào khớp đủ một `should` nào.
        **Chưa benchmark 40 câu cho riêng thay đổi này** — đo lại R@k trước
        khi tin nó có lợi thật, theo đúng văn hoá của file.

        ⚠️ **Boost cả 3 `should` nhân ×10 (20/5/3 → 200/50/30), 2026-08-27,
        theo yêu cầu người dùng, phát hiện qua ảnh chụp UI thật.** `must`
        KHÔNG bọc `constant_score` (cố ý, xem lý do ở trên — nó vừa là bộ lọc
        vừa là tín hiệu xếp hạng dự phòng) nên vẫn cộng điểm BM25 THEO ĐỘ DÀI
        VĂN BẢN — một `ocr_text` DÀI (banner tích luỹ nhiều dòng) lặp lại vài
        từ của truy vấn nhiều lần vẫn ăn điểm `must` rất cao nhờ term-frequency,
        đủ để áp đảo boost cố định 20/5/3 của `should` — ca thật: query "ca
        chua cat mui cau", một frame OCR dài (banner AJINOMOTO, chứa "CA CHUA"
        lặp 3 lần, KHÔNG chứa "cắt"/"câu" nên `operator=and` ở cả 3 `should`
        đều trượt, should=0) xếp TRÊN frame OCR ngắn khớp gần đúng nguyên cụm
        (should ăn đủ cả 3 tầng). Nhân boost lên đủ lớn để should=28 cũ không
        còn đấu lại nổi must dài, mà KHÔNG đụng `must`/không đổi thứ bậc giữa
        3 tầng should (giữ nguyên tỉ lệ 20:5:3 → 200:50:30). **Chưa benchmark
        40 câu cho riêng thay đổi này** — theo đúng văn hoá của file, đo lại
        R@k trước khi tin nó có lợi thật, và trước khi cân nhắc đồng bộ
        `services/indexing/indexdb/read.py` (xem §7 AGENTS.md — file đó có cấu trúc
        should khác, minimum_should_match "2<75%" boost 5, chưa chắc dính
        cùng bệnh).

        ⚠️ **Thêm `should` thứ 4: `match_phrase` boost 500 (2026-08-27), theo
        yêu cầu người dùng.** Trước đó (2026-08-15, xem docstring `search_asr`)
        đã thử và bỏ vì bộ đo 40 câu ở `size=100` (KHÔNG phải `size=5000` chuẩn
        hiện tại) cho R@1 7→6 (nhiễu, chỉ lệch 1/40 ca), R@5 11→13, R@20 17→17
        — kết luận "không có lợi" khi đó dựa trên mẫu quá nhỏ và đo sai độ sâu,
        cùng loại sai lầm đã lặp lại ba lần ở lịch sử `must` phía trên. Về bản
        chất `match_phrase`/`multi_match type=phrase` là `should` CỘNG điểm nên
        không thể làm mất recall, chỉ có thể đổi thứ hạng — rủi ro thật là
        banner dạng chữ chạy (ticker) có thể tình cờ chứa đúng cụm truy vấn
        liền mạch mà không phản ánh nội dung khung hình, cùng bản chất với bug
        "văn bản dài ăn điểm" của `must`/3 `should` kia. Bọc `constant_score`
        để tránh chính bug đó lặp lại trong bản thân clause mới. Boost 500 đặt
        cao nhất trong 4 tầng vì phrase match chặt hơn `operator=and+fuzzy`
        (đòi cả đủ từ LẪN đúng vị trí liền kề). **Chưa benchmark 40 câu ở
        `size=5000` cho thay đổi này** — đây là việc cần làm trước khi tin nó
        có lợi thật, không phải đã xác nhận.

        ⚠️ **Bỏ dấu tiếng Việt khỏi `text` TRƯỚC khi dựng query (2026-08-27),
        theo yêu cầu người dùng.** Không phải chỉ để tiện gõ — đo trực tiếp
        trên ES sống phát hiện gõ CÓ DẤU làm `vi_tokenizer` tách từ ghép
        KHÁC HẲN so với không dấu: `"múi câu"` (có dấu) tách thành 2 token rời
        `mui`+`cau`, còn `"mui cau"` (không dấu, đúng dạng `ocr_text` thô)
        gộp thành 1 token `"mui cau"`. Hai token-set khác nhau khiến
        `operator=and`/`match_phrase` trượt HOÀN TOÀN dù cùng một cụm — case
        đo được: query có dấu cho cùng frame khớp đúng **0 điểm** (so với
        64đ khi gõ không dấu, dù cùng ý nghĩa). An toàn cho cả `ocr_api` (đã
        phục hồi dấu): field đó dùng CHUNG analyzer với `ocr_text`, mà
        analyzer tự ascii-fold ở lúc INDEX nên nội dung `ocr_api` cũng đã bị
        bỏ dấu thành token — vế query bỏ dấu hay không không đổi gì cho việc
        so khớp với field này. **CHỈ áp cho `search_ocr`** — `search_asr`
        KHÔNG đụng tới vì `transcript` (Whisper) có dấu chuẩn, bỏ dấu ở đó
        sẽ làm hỏng khớp đúng.

        ⚠️ **Thêm 2 `should` trên `ocr_text.exact` (giữ dấu), 2026-09-23, theo
        yêu cầu người dùng "không dấu vẫn khớp nhưng đúng cả dấu thì cao điểm
        hơn"** — OCR chuyển sang Gemma 4 (`offline/05_gemma_ocr_caption`), đọc đúng dấu.
        `ocr_text.exact` là sub-field `vi_analyzer_strict` (không asciifolding);
        mọi clause cũ ở trên KHÔNG đổi nên recall và thứ bậc cũ giữ nguyên, hai
        clause mới chỉ CỘNG thêm: cụm liền mạch đúng dấu 250, đủ từ đúng dấu
        100. Cộng cả hai (350) vẫn nhỏ hơn khoảng cách phrase-vs-không-phrase
        (500) nên dấu chỉ phá hoà TRONG cùng tầng, không lật tầng. CHỈ thêm khi
        câu gõ CÓ dấu: câu không dấu mà vẫn thêm thì frame OCR không dấu (Paddle
        cũ, hay chữ Gemma đọc thiếu dấu) được thưởng hơn frame đúng dấu.
        """
        raw, text = text, _strip_diacritics(text)
        exact = [
            {"constant_score": {"filter": {"match_phrase": {"ocr_text.exact": raw}}, "boost": 250}},
            {"constant_score": {"filter": {"match": {"ocr_text.exact": {"query": raw, "operator": "and"}}},
                                "boost": 100}},
        ] if raw != text else []
        return self._ranked(
            {
                "bool": {
                    # match trên cả ocr_text (thô) lẫn ocr_api (đã phục hồi dấu) vì
                    # tuỳ video mà chỉ một trong hai có dữ liệu. Không dùng OR trần:
                    # với size=5000, OR để lọt gần như mọi doc khớp fuzzy 1 từ —
                    # xem "LẦN BA" ở trên.
                    "must": [
                        {"multi_match": {"query": text, "fields": ["ocr_text", "ocr_api"],
                                         "minimum_should_match": "2<75%", "fuzziness": "AUTO",
                                         # ES heap 512MB giới hạn số clause: câu OCR >=7 từ mở fuzzy 50 biến thể/từ
                                         # × 2 field vượt trần -> 400 "too many clauses" (38% câu đo 2026-09-25).
                                         "max_expansions": 10}}
                    ],
                    "should": [
                        # điều kiện AND cũ, dời xuống should: vẫn kéo frame khớp ĐỦ
                        # từ lên đầu, nhưng không còn LOẠI candidate chỉ khớp một
                        # phần — xem cảnh báo "must=and vẫn là rào cản cứng" ở trên.
                        # constant_score (không phải multi_match thường, 2026-08-21):
                        # cùng bug đã vá bên search_asr — multi_match BM25 thường
                        # không đòi vị trí nên ocr_text DÀI (banner/chữ chạy tích luỹ
                        # nhiều dòng) chứa rải rác đủ từ khớp fuzzy vẫn được cộng điểm
                        # theo term-frequency, ăn ngang hoặc hơn frame khớp đúng nhưng
                        # ocr_text ngắn. Xem cảnh báo "should operator=and boost=5 đổi
                        # sang constant_score" ở docstring search_asr.
                        {"constant_score": {"filter": {
                            "multi_match": {"query": text, "fields": ["ocr_text", "ocr_api"],
                                             "operator": "and", "fuzziness": "AUTO", "max_expansions": 10}}, "boost": 200}},
                        {"constant_score": {"filter": {
                            "multi_match": {"query": text, "fields": ["ocr_text", "ocr_api"],
                                             "minimum_should_match": "2<75%"}}, "boost": 50}},
                        # should KHÔNG fuzzy: tách frame khớp CHÍNH XÁC khỏi frame chỉ
                        # khớp nhờ fuzzy sửa chính tả. RRF chỉ đọc THỨ HẠNG trong
                        # nhánh này nên đây là cách duy nhất để ưu tiên đó tới được
                        # điểm cuối.
                        {"constant_score": {"filter": {
                            "multi_match": {"query": text, "fields": ["ocr_text", "ocr_api"],
                                             "operator": "and"}}, "boost": 30}},
                        # match_phrase (2026-08-27): khớp cụm LIỀN MẠCH, chặt hơn cả
                        # operator=and+fuzzy (chỉ đòi đủ từ, không đòi vị trí) nên đặt
                        # boost cao nhất trong 4 tầng. multi_match type=phrase không
                        # nhận fuzziness (giống match_phrase của search_asr).
                        # constant_score như 3 should trên — không để BM25 thô của
                        # chính clause phrase lặp lại đúng bug "văn bản dài ăn điểm".
                        {"constant_score": {"filter": {
                            "multi_match": {"query": text, "fields": ["ocr_text", "ocr_api"],
                                             "type": "phrase"}}, "boost": 500}},
                        *exact,
                    ],
                }
            },
            top_k,
            video_ids,
        )

    def _search_asr_current(
        self, text: str, top_k: int, video_ids: Optional[Sequence[str]] = None, scored: bool = False
    ) -> List[str]:
        """Xếp hạng lời thoại theo thứ bậc, KHÔNG có `must` (2026-09-20).

        Chỉ một `bool.should` nên ES tự đòi ≥1 clause khớp (= khớp ≥1 token).
        Mọi clause là `constant_score` (nhị phân) nên tần suất/độ dài transcript
        không có đường nào vào điểm. Thứ bậc, cao xuống thấp:

            10000        toàn câu liền mạch (`match_phrase`)
             8000        toàn câu, chấp nhận chen tối đa 3 từ (`slop=3`)
             1000/token  mỗi token KHÁC NHAU khớp (lặp lại không tính thêm)
             800 chia đều cho các cặp token giữ đúng thứ tự trước-sau (`span_near
                         in_order slop=20`, không cần liền kề)
             100 chia đều cho các cặp liền kề trong query
             ≤5,5        lặp lại, chỉ phá hoà khi số token và thứ tự bằng nhau: cả câu
                         lặp 2 lần (2,5) hoặc 3 lần (+0,5) › đoạn 2 token liền kề lặp
                         (1 chia đều) › một token lặp liền kề (1,5 chia đều); đoạn ≥2 token
                         lặp KHÔNG liền kề (cách tối đa 200 từ): cả câu 1, mỗi cặp liền kề
                         0,5 chia đều (`span_near` hai lần, lặp 1 token không liền kề không tính)

        Tối đa 10 token khác nhau đầu tiên; điểm thứ tự luôn ≤900 < 1000 với mọi
        độ dài, nên thứ tự không bao giờ vượt một token khớp thêm, và điểm lặp
        (≤7) luôn nhỏ hơn bước thứ tự nhỏ nhất (≥11 khi n≤10).

        Đo 39 câu cắt từ transcript thật (top_k=5000) so với bản `must
        msm "2<75%"` cũ: 3 từ liền R@20 16→24; 6 từ khuyết 1 từ giữa R@20 16→24,
        R@100 25→39; 5 từ cách quãng R@20 13→20, R@100 28→36; R@5000 giữ 39/39
        (bỏ `must` không mất recall), độ trễ trung vị +~10%. Đã đo lại với code
        thật (trọng số chuẩn hoá theo số cặp): kết quả giống hệt bản 40/20.
        ⚠️ transcript copy cho mọi keyframe cùng shot nên nhiều frame hoà điểm.

        ⚠️ **Bỏ HẲN fuzzy (2026-09-23, theo yêu cầu người dùng "xét đúng chi
        tiết tới từng dấu"), sau khi bắt được ca thật bằng `_explain` trên ES
        sống.** Query "tổng lượng khí cháy rừng": frame ĐÚNG (nói về cháy rừng
        Canada, lặp "lượng khí"/"cháy rừng" nhiều lần) chỉ được **4530,25đ**,
        thua frame SAI (nói về băng tan, không hề nhắc cháy rừng) được
        **5240đ**. Đào `_explain` lộ ra: `fuzziness=1` trên token dài >3 ký tự
        coi các từ tiếng Việt CÁCH NHAU ĐÚNG 1 DẤU là biến thể chính tả của
        nhau, dù chúng là những từ có thật, khác nghĩa hoàn toàn — "tổng"
        (tổng cộng) ≈ "từng" (đã từng), "lượng" (số lượng) ≈ "tượng" (hiện
        tượng), "cháy" (cháy rừng) ≈ "chảy" (tan chảy). Tệ hơn: chữ "từng"
        trong "chưa từng có" cách CẢ "tổng" LẪN "rừng" đúng 1 ký tự
        (`ổ`↔`ừ` và `t`↔`r`), nên một từ trùng hợp ngẫu nhiên tự thoả mãn
        LIỀN HAI clause token cùng lúc. Vì mỗi clause là `constant_score` nhị
        phân (1000đ cố định, không phân biệt khớp thật hay khớp nhờ trùng
        hợp), 4/5 token "khớp" của frame sai đều là fuzzy dương tính giả,
        nhưng vẫn đủ 5000đ để đè bẹp lợi thế 530đ mà frame đúng có được từ
        order-pair/phrase liền kề (tín hiệu chính xác hơn nhưng boost thấp
        hơn nhiều: 80/25 so với 1000). Bỏ fuzzy nghĩa là ASR giờ đòi khớp
        ĐÚNG TỪNG KÝ TỰ kể cả dấu — không còn tha được lỗi phiên âm 1 ký tự
        của Whisper (lý do `fuzziness=1` từng được giữ ở bản TRƯỚC 2026-09-20,
        xem lịch sử phía trên), đổi lấy việc không còn nhầm từ khác nghĩa.
        **Chưa benchmark lại 39 câu sau khi bỏ fuzzy** — theo văn hoá của
        file, đo trước khi tin có lợi ròng; khả năng cao R@k giảm nhẹ cho câu
        Whisper phiên âm sai chính tả, đổi lại loại được lớp lỗi "khớp nhầm
        sang từ khác nghĩa" nghiêm trọng hơn (đẩy frame sai lên TRÊN frame
        đúng, không chỉ tụt hạng).
        """
        toks = list(dict.fromkeys(re.findall(r"\w+", text.lower())))[:10]
        n = len(toks)

        def cs(f, boost):
            return {"constant_score": {"filter": f, "boost": boost}}

        def span(t):
            return {"span_term": {"transcript": t}}

        should = [
            cs({"match_phrase": {"transcript": text}}, 10000),
            cs({"match_phrase": {"transcript": {"query": text, "slop": 3}}}, 8000),
        ]
        should += [cs({"match": {"transcript": t}}, 1000) for t in toks]
        if n > 1:
            pair_w = 800 / (n * (n - 1) / 2)
            should += [
                cs({"span_near": {"clauses": [span(a), span(b)], "slop": 20, "in_order": True}}, pair_w)
                for i, a in enumerate(toks)
                for b in toks[i + 1 :]
            ]
            should += [
                cs({"match_phrase": {"transcript": "%s %s" % (a, b)}}, 100 / (n - 1))
                for a, b in zip(toks, toks[1:])
            ]
        def phrase(q, boost):
            return cs({"match_phrase": {"transcript": q}}, boost)

        should.append(phrase(text + " " + text, 2.5))
        should.append(phrase(" ".join([text] * 3), 0.5))
        should += [phrase("%s %s" % (t, t), 1.5 / n) for t in toks]
        should += [phrase("%s %s %s %s" % (a, b, a, b), 1 / (n - 1)) for a, b in zip(toks, toks[1:])]

        def run(ts):
            return {"span_near": {"clauses": [{"span_term": {"transcript": t}} for t in ts], "slop": 0, "in_order": True}}

        def twice(ts, boost):
            return cs({"span_near": {"clauses": [run(ts), run(ts)], "slop": 200, "in_order": True}}, boost)

        if n > 1:
            should.append(twice(toks, 1.0))
            should += [twice([a, b], 0.5 / (n - 1)) for a, b in zip(toks, toks[1:])]
        ranked = self._ranked_scored if scored else self._ranked
        return ranked({"bool": {"should": should}}, top_k, video_ids)

    @staticmethod
    def bm25p_config() -> BM25PConfig:
        return BM25PConfig(k1=settings.BM25P_K1, k3=settings.BM25P_K3,
                          b1=settings.BM25P_B1, b2=settings.BM25P_B2,
                          alpha1=settings.BM25P_ALPHA1, alpha2=settings.BM25P_ALPHA2,
                          window=settings.BM25P_WINDOW)

    @staticmethod
    def _bm25_query(text):
        """Basic BM25: exact analyzed terms, no fuzzy expansion."""
        return {"match": {"transcript": {
            "query": text, "operator": "or",
        }}}

    def _search_asr_coherent(self, text, top_k, video_ids=None):
        """Production Current: exact coverage, then one ordered chain (gap<=40)."""
        tokens = [t["token"] for t in self.client.indices.analyze(
            index=self.index, field="transcript", text=text)["tokens"]]
        # The previous Current considered at most ten distinct query terms.
        # Keep that cost/coverage bound while retaining repeated terms inside
        # the analyzed prefix for exact-phrase scoring.
        prefix, distinct = [], set()
        for token in tokens:
            if token not in distinct and len(distinct) >= 10:
                break
            prefix.append(token)
            distinct.add(token)
        return self._asr_corpus().search_csar(prefix, top_k, video_ids)

    def search_asr(self, text, top_k, video_ids=None, mode="current") -> List[str]:
        """ASR selector; Current uses coverage and one coherent ordered chain."""
        if mode not in ("current", "bm25", "bm25p"):
            raise ValueError("Unknown ASR mode: %s" % mode)
        if not text.strip():
            return []
        if mode == "current":
            return [key for key, _ in self._search_asr_coherent(text, top_k, video_ids)]
        if mode == "bm25":
            return self._ranked(self._bm25_query(text), top_k, video_ids)
        return [key for key, _ in self.search_asr_scored(text, top_k, video_ids, mode)]

    def search_asr_scored(self, text, top_k, video_ids=None, mode="current", config=None):
        """Raw per-mode scores for benchmarks; RRF still consumes only keys."""
        if mode not in ("current", "bm25", "bm25p"):
            raise ValueError("Unknown ASR mode: %s" % mode)
        if not text.strip():
            return []
        if mode == "current":
            return self._search_asr_coherent(text, top_k, video_ids)
        if mode == "bm25":
            return self._ranked_scored(self._bm25_query(text), top_k, video_ids)
        corpus = self._asr_corpus()
        tokens = [t["token"] for t in self.client.indices.analyze(index=self.index, field="transcript", text=text)["tokens"]]
        return corpus.search(tokens, top_k, video_ids, config or self.bm25p_config())

    def asr_index_manifest(self):
        """Fingerprint vocabulary/config plus document count, never credentials.

        Re-ingesting transcripts without changing the count is not detected:
        run prepare_asr_corpus.py by hand after that.
        """
        info = self.client.indices.get(index=self.index)
        stats = self.client.indices.stats(index=self.index, metric="docs")
        indexes = {}
        count = 0
        for name, value in info.items():
            index = value["settings"]["index"]
            primary = stats["indices"][name]["primaries"]
            indexes[name] = {
                "uuid": index["uuid"], "shards": index["number_of_shards"],
                "analysis": index.get("analysis", {}), "similarity": index.get("similarity", {}),
                "mapping": value["mappings"], "documents": primary["docs"]["count"],
            }
            count += primary["docs"]["count"]
        fingerprint = hashlib.sha256(json.dumps(indexes, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return {"index": self.index, "indexes": indexes, "document_count": count,
                "index_fingerprint": fingerprint, "model": "He2011-BM25P-unigram-unordered-bigram-NC"}

    def _asr_corpus(self):
        path = settings.ASR_CORPUS_PATH
        if not path.is_file():
            raise RetrievalUnavailable("BM25P needs a corpus: run backend/prepare_asr_corpus.py")
        fingerprint = self.asr_index_manifest()["index_fingerprint"]
        stat = path.stat()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        with self._corpus_lock:
            if self._corpus_reader is None or stamp != self._corpus_stamp:
                self._corpus_reader = AsrCorpus(path, fingerprint)
                self._corpus_stamp = stamp
            self._corpus_reader.validate(fingerprint)
            return self._corpus_reader

    def prepare_asr_corpus(self, path=None):
        """Read a PIT snapshot; analyze each distinct transcript once via termvectors.

        Reject any ingestion/config change during collection instead of mixing
        statistics from two corpus versions. No modifications to ES index.
        """
        manifest = self.asr_index_manifest()
        groups = {}
        pit = self.client.open_point_in_time(index=self.index, keep_alive="5m")["id"]
        try:
            after = None
            while True:
                kwargs = {"pit": {"id": pit, "keep_alive": "5m"}, "size": 1000,
                          "sort": ["_shard_doc"], "source": ["video_id", "frame_idx", "transcript"]}
                if after is not None:
                    kwargs["search_after"] = after
                response = self.client.search(**kwargs)
                pit = response.get("pit_id", pit)
                hits = response["hits"]["hits"]
                if not hits:
                    break
                for hit in hits:
                    source = hit["_source"]
                    text = source.get("transcript") or ""
                    hashed = hashlib.sha256(json.dumps(text, ensure_ascii=False).encode()).digest()
                    if hashed not in groups:
                        groups[hashed] = {"id": hit["_id"], "frames": []}
                    groups[hashed]["frames"].append((source["video_id"], int(source["frame_idx"])))
                after = hits[-1]["sort"]
        finally:
            self.client.close_point_in_time(id=pit)

        def records():
            values = list(groups.values())
            for start in range(0, len(values), 128):
                batch = values[start:start + 128]
                response = self.client.mtermvectors(index=self.index,
                    docs=[{"_id": group["id"]} for group in batch],
                    fields=["transcript"], positions=True, offsets=False,
                    payloads=False, term_statistics=False, field_statistics=False)
                vectors = response["docs"]
                if len(vectors) != len(batch):
                    raise RetrievalUnavailable("Incomplete ASR termvectors snapshot")
                for group, item in zip(batch, vectors):
                    if "error" in item or not item.get("found", False):
                        raise RetrievalUnavailable("ASR source changed during snapshot")
                    terms = item.get("term_vectors", {}).get("transcript", {}).get("terms", {})
                    tokens = [(term, t["position"]) for term, value in terms.items() for t in value["tokens"]]
                    for vid, idx in group["frames"]:
                        yield vid, idx, tokens
            if self.asr_index_manifest()["index_fingerprint"] != manifest["index_fingerprint"]:
                raise RetrievalUnavailable("ASR index changed during snapshot; rebuild when ingestion finishes")

        return AsrCorpus.build(path or settings.ASR_CORPUS_PATH, records(), manifest)

    def search_caption(
        self, text: str, top_k: int, video_ids: Optional[Sequence[str]] = None
    ) -> List[str]:
        """BM25 OR trên caption Gemma — đúng cách caption_eval.py đã đo (câu gõ dài, OR để từ nào khớp cũng góp điểm)."""
        return self._ranked({"match": {"caption": text}}, top_k, video_ids)


    def search_objects(
        self, labels: Sequence[str], top_k: int, video_ids: Optional[Sequence[str]] = None
    ) -> List[str]:
        """OR giữa các nhãn: frame chỉ cần mang MỘT nhãn trong danh sách.

        Tên nhãn khớp CHÍNH XÁC (`terms` không fuzzy): `Person` ra kết quả,
        `person` im lặng trả rỗng. Độ tin cậy của detector bị bỏ qua có chủ đích —
        `object_min_score` không dùng được vì ingest đã gộp bằng max().
        """
        return self._ranked({"terms": {"object_tags": list(labels)}}, top_k, video_ids)

    def filter_keys(self, filters: Filters) -> Optional[Set[str]]:
        """Trả tập khoá "video_id:frame_idx" thoả TẤT CẢ điều kiện.

        Trả None nghĩa là "không lọc gì" — khác hẳn với set() rỗng nghĩa là
        "có lọc nhưng không frame nào qua". Nhầm hai cái này sẽ khiến bộ lọc
        không khớp lại âm thầm trả về toàn bộ kết quả.

        ⚠️ Vẫn giữ OR + fuzzy, KHÁC `search_ocr`/`search_asr` ở trên (siết lại
        2026-08-11). Cố ý: đây là lọc CỨNG, siết chặt thì rủi ro là trả rỗng
        sạch chứ không phải "xếp hạng kém đi", mà phép đo hôm đó chỉ đo nhánh
        xếp hạng chứ chưa đo đường lọc cứng. Siết chỗ này thì phải đo riêng cho
        mode chain trước.
        """
        if filters.is_empty():
            return None

        must = []
        if filters.ocr:
            # match trên cả ocr_text (thô) lẫn ocr_api (đã phục hồi dấu) vì tuỳ
            # video mà chỉ một trong hai có dữ liệu.
            must.append(
                {
                    "multi_match": {
                        "query": filters.ocr,
                        "fields": ["ocr_text", "ocr_api"],
                        "fuzziness": "AUTO",
                        "max_expansions": 10,
                    }
                }
            )
        if filters.asr:
            must.append({"match": {"transcript": {"query": filters.asr, "fuzziness": "AUTO"}}})
        if filters.caption:
            must.append({"match": {"caption": {"query": filters.caption}}})
        if filters.objects:
            # OR, không phải AND. Trước đây mỗi tag là một `term` riêng trong
            # `must` nên chọn hai tag là gần như chắc chắn rỗng; giờ khớp cú pháp
            # của search_objects() để hai mode hiểu danh sách nhãn như nhau.
            must.append({"terms": {"object_tags": filters.objects}})
        if filters.video_ids:
            must.append({"terms": {"video_id": filters.video_ids}})

        res = self.client.search(
            index=self.index,
            query={"bool": {"must": must}},
            size=settings.ES_MAX_RESULT_WINDOW,
            source=["video_id", "frame_idx"],
        )
        return {
            "%s:%d" % (h["_source"]["video_id"], h["_source"]["frame_idx"])
            for h in res["hits"]["hits"]
        }

    def get_frame(self, video_id: str, frame_idx: int) -> Optional[dict]:
        res = self.client.search(
            index=self.index,
            query={
                "bool": {
                    "must": [
                        {"term": {"video_id": video_id}},
                        {"term": {"frame_idx": frame_idx}},
                    ]
                }
            },
            size=1,
        )
        hits = res["hits"]["hits"]
        return hits[0]["_source"] if hits else None

    def count(self) -> int:
        return int(self.client.count(index=self.index)["count"])

    def top_object_tags(self, limit: int = 60) -> List[str]:
        """Các tag object xuất hiện nhiều nhất, xếp giảm dần theo số frame."""
        res = self.client.search(
            index=self.index,
            size=0,
            aggs={"tags": {"terms": {"field": "object_tags", "size": limit}}},
        )
        return [b["key"] for b in res["aggregations"]["tags"]["buckets"]]
