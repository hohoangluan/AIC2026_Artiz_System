"""Truy cập Elasticsearch, hai vai trò tách bạch.

- `search_ocr` / `search_asr` / `search_objects` trả DANH SÁCH XẾP HẠNG theo
  BM25, làm nhánh cho late fusion (mode simi, xem core/fusion.py).
- `filter_keys` trả TẬP KHOÁ không thứ tự, làm bộ lọc cứng (mode chain).

Điểm BM25 không bao giờ được cộng thẳng vào điểm cosine: hai thang khác bản
chất (BM25 không chặn trên, cosine trong [-1,1]). RRF giải chuyện đó bằng cách
chỉ dùng thứ hạng, nên ES góp được vào xếp hạng mà không cần chỉnh trọng số
theo từng truy vấn.
"""
import unicodedata
from typing import List, Optional, Sequence, Set

from elasticsearch import Elasticsearch

from config import settings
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

    def _ranked(
        self, query: dict, top_k: int, video_ids: Optional[Sequence[str]] = None
    ) -> List[str]:
        """Chạy một truy vấn có chấm điểm, trả frame_key theo đúng thứ tự BM25.

        `video_ids` phải đẩy xuống ES chứ không lọc ở Python: nhánh text không đi
        qua Milvus nên không hưởng được phạm vi video đã đẩy xuống ở nhánh vector,
        bỏ qua thì chọn video rồi thêm OCR lại lòi ra frame ngoài phạm vi.
        """
        if video_ids:
            query = {"bool": {"must": [query, {"terms": {"video_id": list(video_ids)}}]}}
        res = self.client.search(
            index=self.index,
            query=query,
            size=min(top_k, settings.ES_MAX_RESULT_WINDOW),
            source=["video_id", "frame_idx"],
        )
        return [
            "%s:%d" % (h["_source"]["video_id"], h["_source"]["frame_idx"])
            for h in res["hits"]["hits"]
        ]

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
        """
        text = _strip_diacritics(text)
        return self._ranked(
            {
                "bool": {
                    # match trên cả ocr_text (thô) lẫn ocr_api (đã phục hồi dấu) vì
                    # tuỳ video mà chỉ một trong hai có dữ liệu. Không dùng OR trần:
                    # với size=5000, OR để lọt gần như mọi doc khớp fuzzy 1 từ —
                    # xem "LẦN BA" ở trên.
                    "must": [
                        {"multi_match": {"query": text, "fields": ["ocr_text", "ocr_api"],
                                         "minimum_should_match": "2<75%", "fuzziness": 1}}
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
                                             "operator": "and", "fuzziness": 1}}, "boost": 200}},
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
                    ],
                }
            },
            top_k,
            video_ids,
        )

    def search_asr(
        self, text: str, top_k: int, video_ids: Optional[Sequence[str]] = None
    ) -> List[str]:
        """BM25 trên lời thoại. `minimum_should_match=75%` + `fuzziness=AUTO`.

        ⚠️ **Field `transcript` đổi analyzer sang `vi_analyzer_strict` (bỏ
        `asciifolding`), 2026-08-26 — index lại toàn bộ `frame_text` sống
        (163.211 doc, không mất doc nào). Lý do: ASR không có vấn đề mất dấu
        ở nguồn như OCR, nên không cần fold; người dùng muốn gõ có dấu thì
        khớp có dấu.** KHÔNG cần sửa hàm này để điều đó có tác dụng — ES tự
        áp analyzer mới cho field `transcript` ở cả index-time lẫn
        search-time, hàm dưới đây không đổi một dòng nào.

        Hệ quả cần biết (đo trên ES sống ngay sau khi đổi, KHÔNG phải suy
        luận): mọi `should`/`must` ở đây vẫn dùng `fuzziness` (1 hoặc AUTO),
        và một ký tự có dấu tiếng Việt là MỘT codepoint (NFC) nên **mất đúng
        MỘT dấu trong một token là edit-distance đúng 1** — vẫn lọt fuzzy dù
        gõ không dấu. Kiểm bằng `search_asr()` thật:
        - `"việt nam"` (token gộp thành một, xem `vi_tokenizer`) so với
          `"viet nam"` (không dấu) → **kết quả giống hệt nhau** (top 20 y
          hệt) vì chỉ một ký tự đổi (`ệ`→`e`), "nam" vốn không dấu.
        - `"châu đốc"` so với `"chau doc"` → **"chau doc" ra 0 kết quả**,
          "châu đốc" ra đủ — vì token gộp `"châu đốc"` cần đổi 3 ký tự
          (`â`/`đ`/`ố`) mới về `"chau doc"`, vượt `fuzziness=1`.

        Tức là: **KHÔNG phải mọi câu gõ không dấu đều bị chặn** — chỉ câu mà
        token (sau khi `vi_tokenizer` gộp cụm từ) cần ĐỔI TỪ 2 KÝ TỰ CÓ DẤU
        trở lên mới thật sự bị lọc. Câu chỉ có 1 âm tiết mang dấu trong một
        token vẫn lọt qua fuzzy y như trước khi đổi analyzer. Đây là hệ quả
        tự nhiên của `fuzziness` vốn dựng ra để tha lỗi chính tả ASR/OCR
        (xem cảnh báo `fuzziness` ở dưới) — **chưa/không sửa**, vì siết thêm
        (vd bỏ fuzzy khỏi `must`) sẽ tái hiện đúng bug "operator=and suông 0
        hit" đã ghi ở `search_ocr`. Muốn ép NGHIÊM NGẶT tuyệt đối (không tha
        một ký tự nào) thì phải bỏ `fuzziness` ở mọi clause của hàm này —
        chưa làm vì chưa có yêu cầu đó và cái giá là mất khả năng tha lỗi
        chính tả Whisper thật.

        Đây là thay đổi ăn điểm nhất trong cả hai nhánh text. Cùng phép đo ở
        `search_ocr`: OR+fuzzy cho top5 **45%** và 17/40 ca frame đúng không lọt
        nổi top 200; đòi khớp 75% số từ cho top5 **75%** và chỉ còn **5/40** ca
        mất hút. Không dùng `operator=and` như OCR vì lời thoại dài hơn nhiều,
        ép khớp đủ 100% số từ thì gần như không câu nào qua.

        ⚠️ Thêm lại `fuzziness=AUTO` cùng lúc với `search_ocr` (2026-08-11, xem
        docstring ở đó) — Whisper/ASR cũng sai chính tả cá biệt, và
        `minimum_should_match=75%` vẫn đòi đủ tỉ lệ từ nên không tái hiện được
        kiểu vỡ trận của OR+fuzzy thuần.

        Thêm 2026-08-15: `should` không fuzzy (boost=3) như `search_ocr`. Đây là
        nhánh nó ăn tiền THẬT — đo trên ES sống, lấy 3 cụm từ chính transcript của
        `K01_V001:28` rồi tìm lại, hạng của frame mốc:

            câu 8 từ  "đài truyền hình thành phố hồ chí minh"  162 → **92**
            câu 6 từ  "chương trình sáu mươi giờ chiều"      >200 → **8**
            câu 4 từ  "kính chào quý vị"                      185 → **157**

        Cả ba đều tốt lên, ca giữa tốt lên rõ rệt. Recall không đổi một hit nào
        (5.595 / 45.339 / 9.940 trước sau như một) — đúng như kỳ vọng của một
        clause `should` thuần cộng điểm.

        ⚠️ Giới hạn của phép đo: chỉ 3 câu, cùng MỘT video, và `transcript` được
        copy cho mọi keyframe cùng shot (§3.3) nên nhiều frame có transcript y hệt
        nhau — một phần chênh lệch hạng là do phá thế hoà, không phải phân biệt
        nội dung. Coi là dấu hiệu tốt, chưa phải bằng chứng chắc.

        ⚠️ **ĐÃ THỬ VÀ BỎ 2026-08-15: chuyển `minimum_should_match` xuống `should`
        và để `must` là OR** (cùng lần thử với `search_ocr`, xem docstring ở đó).
        Trên chính 3 câu trên nó thua bản hiện tại ở cả ba: 92 → 118, 8 → 12,
        157 → 168, đổi lại recall phình từ 5.595 lên 132.308 hit.

        Thêm `match_phrase` 2026-08-15. Bộ đo 40 frame ngẫu nhiên (cắt một cụm 6
        từ LIÊN TIẾP từ chính transcript của frame đó rồi tìm lại):

            hiện tại (không phrase)   R@1=4  R@5=14  R@20=19  R@100=27
            + match_phrase boost 12   R@1=5  R@5=17  R@20=26  R@100=30

        17/40 ca tốt lên, đúng 1 ca xấu đi. R@20 là mức nhảy đáng kể nhất.

        ⚠️ **Chỉ áp cho ASR, KHÔNG áp cho `search_ocr`** — cùng bộ đo trên nhánh
        OCR cho R@1 7→6, R@5 11→13, R@20 17→17, tức nhiễu chứ không phải cải
        thiện. Lý do nằm ở bản chất dữ liệu: chữ OCR phần lớn là banner/logo và
        thứ tự từ do layout quyết định nên KHÔNG ổn định giữa các frame của cùng
        một banner, trong khi lời thoại có trật tự từ thật.

        ⚠️ **ĐÃ THỬ VÀ BỎ: `must` OR + dời `minimum_should_match` xuống `should`
        với boost lớn** (ý tưởng "mở recall mà vẫn giữ thứ tự tốt bằng cách tăng
        boost"). Tăng boost làm KÉM ĐI đơn điệu, vì mọi clause `should` đều CỘNG
        vào nhau — boost lớn ở một clause dìm chết các clause khác, mà `match_phrase`
        (boost 12) mới là thứ đang ăn điểm:

            must=msm75 + phrase (đang dùng)   R@1=5 R@5=17 R@20=26 R@100=30
            must=OR, msm boost 20  + phrase   R@1=5 R@5=15 R@20=22 R@100=27
            must=OR, msm boost 100 + phrase   R@1=3 R@5=5  R@20=10 R@100=16
            must=OR, msm boost 1000+ phrase   R@1=2 R@5=4  R@20=5  R@100=10

        `must` là RÀNG BUỘC CỨNG (loại doc bất kể điểm), `should` chỉ là tín hiệu
        MỀM cạnh tranh với các tín hiệu khác — không hoán đổi cho nhau được bằng
        cách chỉnh boost.

        ⚠️ Không mâu thuẫn với `search_ocr` đổi `must` sang OR (cùng ngày, xem
        docstring ở đó): khác bài toán. `must=msm75%` ở ĐÂY đã trả **trung vị
        5000/5000 candidate ở `size=5000`, tối thiểu 2784** — chưa bao giờ cạn.
        `must=operator=and` ở OCR trả trung vị 473, 5/40 query DƯỚI 20 — đó mới
        là vấn đề "must loại oan candidate" mà đổi sang OR giải quyết. ASR không
        có vấn đề đó nên không có lý do đánh đổi độ chính xác lấy recall.

        ⚠️ **`fuzziness` phát hiện lỗi 2026-08-21 — CÙNG BUG với `search_ocr`
        (xem docstring ở đó), ASR KHÔNG MIỄN NHIỄM** dù lúc đầu tưởng vậy. Kiểm
        bằng `_analyze` trên field `transcript`: cùng `vi_tokenizer`, cùng gộp
        `"châu đốc"` → token `"chau doc"`. Đo trên ES sống, query "lên châu đốc"
        qua đúng `must` của hàm này (`minimum_should_match=75%`, fuzziness
        AUTO lúc đó): hạng 1/15 là transcript về "gấu trúc... vườn thú béc
        lin" — **không liên quan Châu Đốc** — điểm 15.13, cao hơn mọi kết quả
        thật sự nói tới Châu Đốc trong top 15.

        ⚠️ **Quyết định cuối 2026-08-21: `must` giữ `fuzziness=1`, mọi `should`
        KHÔNG fuzzy** — đổi ý hai lần trong cùng ngày (thử bỏ hẳn fuzzy ở
        `must`, rồi nhận ra nên tách vai trò rõ hơn). `must` là RÀO CẢN CỨNG
        nên vẫn cần dung sai 1 ký tự cho lỗi chính tả Whisper (đúng lý do fuzzy
        được thêm vào từ đầu — xem đầu docstring). Các `should` chỉ CỘNG điểm
        xếp hạng chứ không loại candidate, nên để KHÔNG fuzzy — frame chỉ lọt
        qua `must` nhờ fuzzy (dung sai 1 ký tự thật) vẫn được tính, nhưng
        không ăn thêm được các `should` này trừ khi khớp CHÍNH XÁC; đây chính
        là cách `search_ocr` đã dùng cho `should boost=3` của nó, giờ áp dụng
        nhất quán cho cả 2 `should` còn lại ở ASR (`boost=5` khớp đủ 100% từ,
        `boost=3` khớp phần lớn từ). Không còn nguy cơ fuzzy nhận nhầm từ khác
        qua token đã gộp (bug 2026-08-21 ở trên) vì fuzzy chỉ còn tồn tại đúng
        một chỗ, và edit-distance-1 (không phải 2 như `AUTO`) đã đủ hẹp để
        không khớp nhầm compound token 8 ký tự sang nghĩa khác — xem bằng
        chứng ở docstring `search_ocr`.

        Cùng lúc thêm `should` mới **operator=and, KHÔNG fuzzy, boost=5**
        (2026-08-21) — khớp đủ 100% từ theo đúng thứ tự bất kỳ, đứng giữa
        `match_phrase` (boost 12, đòi liền mạch) và clause `minimum_should_
        match=75%` cũ (boost 3, chỉ đòi phần lớn từ). Tạo bậc thang 3 mức:
        liền mạch > đủ từ > phần lớn từ. **Chưa đo trên ES sống** — theo văn
        hoá của file này, nên benchmark trước khi tin nó có ích thật.

        ⚠️ **`should minimum_should_match=75%` (boost=3) đổi từ `match` thường
        sang `constant_score` (2026-08-21)** — cùng bệnh với `operator=and`
        boost=5 ở trên (xem cảnh báo ngay dưới), CHƯA đo riêng nhưng suy luận
        trực tiếp từ ca đã đo: đây cũng là một `match` BM25 thường, không đòi
        vị trí/liền mạch, nên transcript DÀI chứa đủ 75% token ở đâu đó vẫn được
        BM25 cộng điểm theo term-frequency — một frame chỉ tình cờ khớp nhờ văn
        bản dài/lặp từ có thể ăn điểm ngang hoặc hơn frame khớp đúng ngữ cảnh
        nhưng transcript ngắn. Bọc `constant_score` biến nó thành tín hiệu NHỊ
        PHÂN (`boost=3` cố định, không hơn) như đã làm với `operator=and`.
        **Chưa benchmark 40 câu cho riêng thay đổi này** — làm theo yêu cầu
        người dùng sau khi thảo luận đánh đổi (giữ `must` KHÔNG đổi vì nó vừa
        lọc vừa là tín hiệu xếp hạng dự phòng duy nhất khi không frame nào khớp
        `match_phrase`; đổi `must` sang constant_score sẽ làm mọi frame lọt lọc
        nhưng không khớp thêm gì có điểm bằng nhau, mất khả năng phân biệt).
        Đo lại R@k trước khi tin thay đổi này có lợi thật.

        ⚠️ **`must` đổi `minimum_should_match` từ `"75%"` trần sang `"2<75%"`**
        (2026-08-21, phát hiện khi kiểm lại fix `fuzziness=1` ở trên bằng
        `_explain`). `"75%"` trần bị ES làm tròn XUỐNG cho câu ngắn: query 2
        token (vd "lên châu đốc" → `len`+`chau doc`) chỉ cần **1/2 token** —
        gần như thành OR trần, y hệt lỗi đã ghi cho `services/indexing/indexdb/read.py`
        ("mọi mức dưới 100% đều rơi về chỉ cần 1/3 từ"). Bằng chứng: transcript
        "gấu trúc... vườn thú béc lin" (`L22_V022_000200_kf0001`) khớp query
        "lên châu đốc" **CHỈ nhờ 1 token** `len`→`lan`/`lin`/`nen` (fuzzy, 3 ký
        tự sai 1) — hoàn toàn không cần `chau doc` khớp gì, dù trong text đó
        chẳng có gì liên quan Châu Đốc. `"2<75%"` giữ nguyên hành vi cho câu
        DÀI (>2 từ vẫn 75% như cũ, đúng lý do ban đầu không dùng `operator=and`
        — lời thoại dài đòi đủ 100% từ thì gần như không câu nào qua), chỉ siết
        câu NGẮN (≤2 từ) về bắt buộc khớp đủ. **Chưa đo lại R@k cho câu dài**
        — theo lý thuyết không đổi gì (75% giữ nguyên khi >2 từ), nhưng chưa có
        số đo xác nhận.

        ⚠️ **`should operator=and` (boost=5) đổi từ `match` thường sang
        `constant_score` (2026-08-21) — vá một HỒI QUY đo được ngay sau khi
        thêm clause này.** Benchmark 40 câu (cắt 6 từ liên tiếp từ transcript
        rồi tìm lại), cô lập riêng từng thay đổi trong ngày: `fuzziness→1` và
        `minimum_should_match→"2<75%"` đều trung tính/tốt hơn (R@100 27→28),
        nhưng CHỈ RIÊNG clause `should operator=and boost=5` (dùng `match`
        BM25 thường) kéo R@20 xuống **16→13**, R@5 **9→8**. Nguyên nhân:
        `operator=and` trên `match` KHÔNG đòi vị trí hay liền mạch — chỉ cần
        đủ token có mặt Ở BẤT KỲ ĐÂU trong field. `transcript` có thể dài tới
        hàng nghìn từ (nguyên một bài giảng), nên với query vài từ phổ biến,
        xác suất một transcript DÀI chứa đủ token ở đâu đó là rất cao — càng
        dài càng dễ "tình cờ" khớp đủ, ĐÃ VẬY còn khớp thật (BM25 tf/idf cho
        điểm cao vì term-frequency cao trong văn bản dài). Ca đo được:
        `L25_V063_000085_kf0001` (bài giảng dài ~1.500 từ, hoàn toàn không
        liên quan) ăn **84.66** điểm so với target thật chỉ **62.5** — một
        phần do `"tương"` (từ target, "câu chuyện tương lai") và `"tưởng"`
        (từ trong bài giảng, "tôi tưởng rằng") bị bộ phân tích bỏ dấu về
        CHUNG một token `"tuong"`, cộng thêm việc `operator=and` không cần
        các token liền kề nên chỉ cần chúng RẢI RÁC đâu đó trong 1.500 từ.
        `constant_score` (bọc `match operator=and` làm `filter`, tắt tính
        điểm BM25 của nhánh này) biến clause này thành tín hiệu **NHỊ PHÂN
        đúng nghĩa** ("có khớp đủ token hay không" → cộng đúng 5 điểm, không
        hơn) — loại bỏ lợi thế tự nhiên của văn bản dài/tần suất từ cao. Đo
        lại: R@1=1 R@5=9 R@20=**16** R@100=**28** — về lại đúng baseline ở
        R@1/5/20, còn nhỉnh hơn ở R@100 (nhờ phần `fuzziness`/`msm` vẫn giữ).
        **Vẫn không giải quyết được** việc `"tương"`/`"tưởng"` bị gộp chung
        token bởi bộ phân tích — chỉ giới hạn thiệt hại xuống đúng 5 điểm cố
        định thay vì để BM25 khuếch đại theo độ dài văn bản.
        """
        return self._ranked(
            {
                "bool": {
                    "must": [
                        {
                            "match": {
                                "transcript": {
                                    "query": text,
                                    "minimum_should_match": "2<75%",
                                    "fuzziness": 1,
                                }
                            }
                        }
                    ],
                    "should": [
                        # đúng thứ tự từ, liền mạch. Lời thoại là ngôn ngữ tự nhiên
                        # nên trật tự từ có thật và ổn định — đây là tín hiệu mạnh
                        # nhất trong ba clause (đo bên dưới). KHÔNG có bản fuzzy của
                        # clause này: `match_phrase` không nhận `fuzziness` (ES trả
                        # 400), dựng bằng span_near+span_multi thì đo được KHÔNG hơn
                        # gì mà tốn thêm một round-trip `_analyze` mỗi câu.
                        {"match_phrase": {"transcript": {"query": text, "boost": 12}}},
                        # xem search_ocr: should không fuzzy để câu khớp chính xác nổi
                        # lên trên câu chỉ khớp nhờ fuzzy. constant_score (không phải
                        # match thường) — xem cảnh báo bên dưới, đây KHÔNG phải tối ưu
                        # sớm mà là vá một hồi quy đo được thật.
                        {
                            "constant_score": {
                                "filter": {
                                    "match": {
                                        "transcript": {"query": text, "operator": "and"}
                                    }
                                },
                                "boost": 5,
                            }
                        },
                        {
                            "constant_score": {
                                "filter": {
                                    "match": {
                                        "transcript": {"query": text, "minimum_should_match": "75%"}
                                    }
                                },
                                "boost": 3,
                            }
                        }
                    ],
                }
            },
            top_k,
            video_ids,
        )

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
