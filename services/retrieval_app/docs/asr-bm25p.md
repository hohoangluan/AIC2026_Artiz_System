# ASR Current / BM25 không fuzzy / BM25P

Nguồn chính: He, Huang & Zhou (2011),
*Modeling term proximity for probabilistic information retrieval models*,
Information Sciences 181, 3017–3031, DOI 10.1016/j.ins.2011.03.007.

## Biến thể được tái hiện

Mode `bm25p` là **unigram + unordered bigram, N-gram Counting (NC)**.
Paper có cả NC/SurvHPP/SurvExp/SurvEmp và ordered/unordered; phiên bản này
tái hiện một biến thể được đánh giá trong paper. Không thêm phrase bonus,
không rerank top-N BM25, không fuzzy trong scorer paper.

| Thành phần | Nguồn paper | Triển khai |
|---|---|---|
| BM25 unigram | Eq.1–3, trang in 3019 | RSJ IDF, TF saturation, qtf saturation, length normalization |
| Kết hợp tuyến tính | Eq.7, trang 3020 | `alpha1 * score_unigram + alpha2 * score_bigram` |
| BM25 n-gram | Eq.8, trang 3020 | df của bigram toàn corpus, trọng số query trung bình hai term |
| Unordered | §3, trang 3020 | Mọi cặp **term khác nhau** của query; đảo thứ tự không tạo cặp mới |
| NC frequency | §4.1, trang 3021 | Số cửa sổ đầy đủ chứa cả hai term, đếm một lần/cửa sổ |
| Tham số | §3/§5, trang 3020/3023 | k1=1.2, k3=1000; b, window, alpha cần tuning |

Với `N` frame-document, `df` số frame có term/gram và `qtf` số lần term có
trong query đã analyze:

```text
idf = ln((N - df + 0.5) / (df + 0.5))
qtw = (k3 + 1) * qtf / (k3 + qtf)
K_n = k1 * (1 - b_n + b_n * l_n / avg_l_n)
score_n = sum(idf_n * (k1 + 1) * tf_n / (K_n + tf_n) * qtw_n)
BM25P = alpha1 * score_1 + alpha2 * score_2
```

IDF âm được giữ nguyên, không đổi thành `log(1+...)` hoặc cắt về 0. Query
có từ lặp vẫn có qtf; mỗi cặp distinct term chỉ được tạo một lần, bigram qtw
là trung bình qtw của hai term. Không có cặp tự thân `(t,t)`.

NC đếm tất cả `max(L-W+1,0)` cửa sổ chồng lấp. Hai term xuất hiện nhiều lần
trong một cửa sổ vẫn chỉ cho **một** occurrence. Ví dụ `A B C D`, W=3 có hai
cửa sổ `A B C` và `B C D`. Transcript ngắn hơn W không có cửa sổ đầy đủ;
vẫn có điểm unigram. Đây là quy tắc biên được công bố, không dùng cửa sổ
ngắn tự tạo. Unordered không đòi term đứng cạnh nhau.

## Hai lỗi in và ranh giới tái hiện

Paper §4.1 viết `l-wSize` cửa sổ nhưng ví dụ bốn token/W=3 cho **hai** cửa
sổ; scorer dùng `l-wSize+1` theo ví dụ. Trang 3020 gọi `avg_l_n` là trung
bình nhưng biểu thức in `sum(l_d)-N*n-1` thiếu phép chia và sai hằng số so
với `l_n=l-n+1`. Scorer dùng **trung bình cộng của `max(l-n+1,0)`**, giữ
`n` là bậc n-gram; không thay normalization này bằng `l-W+1`. Hai lựa chọn
này được ghi rõ vì công thức in nguyên văn không nhất quán.

Đây là tái hiện **mô hình scoring** trên ASR tiếng Việt, không phải tái chạy
thí nghiệm TREC tiếng Anh của paper. Không áp Porter stemmer/English
stopwords. Chưa có ground truth/tuning AIC nên không tuyên bố đạt mức cải
thiện trong paper. Paper tuning b, W, alpha bằng Simulated Annealing trên
training topics và đánh giá held-out; các giá trị khởi tạo dưới đây chưa
thay thế bước đó.

## Cấu hình

Nguồn duy nhất: `backend/config/settings.py`, có thể override qua `.env`:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `ASR_CORPUS_PATH` | `backend/data/asr_corpus.sqlite` | Snapshot toàn corpus |
| `BM25P_K1` / `BM25P_K3` | 1.2 / 1000 | Defaults nêu trong paper |
| `BM25P_B1` / `BM25P_B2` | 0.75 / 0.75 | Khởi tạo AIC, **chưa tuning** |
| `BM25P_ALPHA1` / `BM25P_ALPHA2` | 1 / 1 | Khởi tạo AIC, **chưa tuning** |
| `BM25P_WINDOW` | 8 | Khởi tạo AIC, **chưa tuning** |

Mode `current` giữ nguyên constant_score hierarchy hiện có, mặc định cho
request cũ. Mode `bm25` dùng ES `match(transcript)` OR, **không fuzzy** và
không phrase boost (đổi theo yêu cầu người dùng, 2026-10-03). Query chỉ có
`query` và `operator=or`: khớp đúng token sau analyzer, không mở rộng biến thể
sai ký tự/dấu. UI ghi `BM25 (no fuzzy)` ở selector và cột so sánh.
Index đang kiểm tra có một primary shard, analyzer transcript
`vi_analyzer_strict = standard + lowercase`, giữ dấu; không custom similarity.
Defaults BM25 của ES là k1=1.2, b=0.75 theo
[tài liệu similarity](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/index-modules-similarity.html).
Manifest ghi mapping/settings thật của từng lần chạy; scorer paper dùng
RSJ IDF nên không đồng nhất với BM25/Lucene của mode2.

## Snapshot và chạy

```bash
cd backend
PYTHONPATH=.pydeps:. python3 prepare_asr_corpus.py
```

Script chỉ đọc ES: quét PIT toàn bộ frame documents, lấy positions bằng
termvectors cho mỗi transcript khác nhau, rồi ghi SQLite bằng transaction
và thay file atomically khi hoàn tất. Tất cả frame documents, kể cả transcript
trống, thuộc N và length averages. Transcript giống nhau chia sẻ postings
để giảm lưu trữ; df/averages giữ **multiplicity frame**, không đổi sang shot.

Vị trí dùng đúng analyzer ES; corpus hiện tại không có stopword/synonym filter.
Nếu analyzer có position holes, L là position span (`last_position+1`) để
không xoá khoảng cách khi đếm proximity; đây là adaptation công bố. Stacked
synonyms bị từ chối để tránh gọi graph-token semantics là mô hình paper.

Runtime đọc union postings đầy đủ của query, tính df/NC trên toàn corpus,
chấm điểm rồi mới áp phạm vi video và cắt top_k. Tie-break: score giảm dần,
video_id, frame_idx tăng dần (numeric). Không có candidate preselection.

Manifest chứa index UUID, shard count, mapping/analyzer/similarity,
document count, corpus hash, schema/model và build time.
Index đổi/ingest tiếp -> snapshot stale -> 503 kèm lệnh rebuild; không fallback.
Ingest lại transcript mà số document không đổi thì không tự phát hiện: phải tự rebuild. Chỉ đổi b/alpha/W không
cần rebuild; thay tokenizer/corpus phải rebuild. SQLite artifact được gitignore.

## API và giao diện

`POST /search` thêm `asr_mode: current | bm25 | bm25p`, mặc định `current`;
giữ nguyên response chains/total/translations/exclusions. Selector độc lập
với task nộp bài và số giai đoạn.

`POST /search/compare` nhận cùng điều kiện tìm, yêu cầu ít nhất một ASR có chữ,
luôn trả `results.current/bm25/bm25p`, mỗi phần có chains/total/timings;
translations/exclusions/shared_ms/comparison_elapsed_ms nằm ngoài và dùng chung.
Visual/OCR/object/translation/exclusion chạy một lần mỗi lượt/giai đoạn;
ba ASR rankings RRF/alignment độc lập theo weights cũ. Lỗi nhánh bắt buộc
trả 503 cho cả lượt; ảnh mẫu/payload sai trả 400.

UI chọn **Compare all**, bấm Search để có ba hàng mode, tên mode cố định ở
cột trái và các frame nhỏ gọn xếp ngang theo rank. Cả ba hàng cuộn ngang cùng
nhau, cùng hạng thẳng cột; không hiện số lượng hoặc thời gian trong giao diện.
Giữ thao tác soi/Zoom/sửa chuỗi/giỏ/nộp và load more; Zoom chỉ di chuyển trong
mode gốc. API vẫn trả timings: đây là số đo khi chạy đồng thời, không phải
latency standalone; shared_ms là phần dùng chung, không cộng ba lần cho mỗi mode.

## Benchmark độc lập

Input JSONL tối thiểu (không giả ground truth):

```json
{"qid":"q1","asr":"cháy rừng","video_ids":[]}
```

Có nhãn thật thì thêm `relevant_frames: ["video_id:frame_idx"]` hoặc
`relevant_intervals: [{"video_id":"V","start_frame":100,"end_frame":200}]`.
Frame intervals inclusive, nhiều target thì một hit đúng là thành công.
Không có cả hai trường nhãn -> quality=null. Danh sách nhãn rỗng là ca đã
biết không có target, không bị coi là thiếu nhãn.

```bash
PYTHONPATH=.pydeps:. python3 benchmark_asr.py queries.jsonl \
  --output benchmark.json --seed 42 --warmups 1 --repeats 3 --top-k 5000
```

Chạy từng ASR riêng, xáo thứ tự bằng seed, ghi cả warmups/measured runs,
rank/score thô, latency/errors và manifests. Báo p50/p95, R@1/5/20/50/100,
mean_recall, MRR; có thêm `paper_unigram` (alpha2=0) để tách hiệu ứng proximity
khỏi khác biệt IDF/trọng số của ES. Không dùng score thô ba phương pháp như cùng thang.
MRR chỉ quan sát đến top_k. Failed runs được đếm riêng và loại khỏi quality
summary, phải đọc error_count trước khi kết luận. Không tự flush cache DB/OS;
warmup đầu không bảo đảm cold cache.

Chọn bộ query có câu đúng, câu gõ vội/sai dấu, đảo từ, từ cách xa và transcript
lặp. Khi tuning, chia theo video/transcript group, dùng held-out labels;
chưa cung cấp labels thì chỉ kết luận về khả năng chạy và latency.
