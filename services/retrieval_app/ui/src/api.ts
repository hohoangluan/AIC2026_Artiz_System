// Tầng gọi backend. Mọi fetch đều đi qua đây — component không tự gọi API.

const USER_KEY = 'aic_user'

/** Danh tính người dùng, nhớ trong localStorage.
 *
 *  Nằm ở đây chứ không ở App.tsx vì nó là một THAM SỐ REQUEST: nó CHÍNH LÀ khoá
 *  giỏ, và tham số `client` của `/frame/neighbors` cũng dựng từ nó, mà
 *  `usePrewarmHover` không nhìn thấy state của App.
 *
 *  Lần đầu vào máy sinh sẵn một tên NGẪU NHIÊN thay vì để trống: để trống thì
 *  mọi người đều thành cùng một khoá, dùng chung một giỏ và ghi đè nhau — mà
 *  không ai nhận ra cho tới lúc mất đáp án. */
export function loadUser(): string {
  const saved = localStorage.getItem(USER_KEY)
  if (saved) return saved
  const fresh = `user-${Math.floor(Math.random() * 9000 + 1000)}`
  localStorage.setItem(USER_KEY, fresh)
  return fresh
}

export const saveUser = (u: string) => localStorage.setItem(USER_KEY, u)

/** 5 tài khoản cố định của đội — panel giỏ DRES hiện đúng 5 cột này, không
 *  dropdown. Panel sơ tuyển KHÔNG dùng (chỉ hiện giỏ của chính mình). */
export const KNOWN_USERS = ['luanhh', 'longhd', 'locvt', 'nguyenna', 'luanlk', 'quynhtnb']

/** Đổi hậu tố loại truy vấn của tên file CSV sơ tuyển, GIỮ nguyên phần đầu:
 *  `query-p1-7-kis` + qa -> `query-p1-7-qa`. Hậu tố là thứ BTC đọc để biết
 *  loại truy vấn (§1 FORMAT_NOP_BAI_SO_TUYEN.md) nên không được để lệch task,
 *  nhưng số thứ tự query người dùng tự đặt thì phải giữ. */
// Hai chế độ chạy:
//  - Bản build do chính backend phục vụ (cùng origin) -> gọi đường dẫn tương đối.
//    Nhờ vậy chỉ cần MỘT cổng, không CORS, và forward cổng qua SSH/VPN chỉ phải
//    mở một chỗ. Đây là cách dùng khi thi.
//  - Vite dev server (cổng khác) -> phải trỏ tuyệt đối sang backend. Không dùng
//    proxy của Vite vì dev server chạy trong container rootless Docker và không
//    route được ra host; backend đã bật CORS "*".
// Ghi đè bằng VITE_API_BASE khi backend nằm chỗ khác.
export const API_BASE =
  (import.meta.env.VITE_API_BASE as string | undefined) ??
  (import.meta.env.DEV ? `${window.location.protocol}//${window.location.hostname}:8445` : '')

// Ảnh KEYFRAME (grid, zoom, poster, image chip) có thể tách sang media server
// local riêng — ghi đè bằng VITE_MEDIA_BASE. Mặc định cùng API_BASE nên hành
// vi không đổi. Frame không phải keyframe (neighbors) luôn đi API_BASE qua
// frameUrl vì local không có chúng. Dùng `||` (không phải `??`) để chuỗi rỗng
// từ docker-compose fallback sang API_BASE.
export const MEDIA_BASE =
  (import.meta.env.VITE_MEDIA_BASE as string | undefined) || API_BASE

// Bài toán chỉ quyết định ĐỊNH DẠNG NỘP (giỏ đáp án + CSV + DRES).
export type TaskKind = 'kis' | 'qa' | 'trake'
export type FrameRef = {
  video_id: string
  frame_idx: number
  keyframe_id: string
  shot_id: string
  timestamp_ms: number
}

export type AsrMode = 'current' | 'bm25' | 'bm25p'
export type SearchBody = {
  stages: { queries: string[]; filters?: Filters; image_refs?: { video_id: string; frame_idx: number }[] }[]
  top_k?: number
  limit?: number
  min_gap?: number
  max_gap?: number
  auto_translate?: boolean
  exclude_refs?: { video_id: string; frame_idx: number }[]
  asr_mode?: AsrMode
}
export type CompareResponse = {
  results: Record<AsrMode, { chains: Chain[]; total: number; timings: { asr_ms: number; postprocess_ms: number } }>
  translations: Record<string, string>
  exclusions: Exclusion[]
  shared_ms: number
  comparison_elapsed_ms: number
}

export type Chain = {
  video_id: string
  frames: FrameRef[]
  score: number
  image_urls: string[]
}

/** Một model đang thường trú trên GPU — /health khai ra để người dùng chung máy tra được. */
// Một frame trong ô loại trừ: tổng số frame toàn kho bị ẩn, và vài frame bị
// ẩn có điểm thấp nhất (chỗ dễ ẩn nhầm nhất).
export type Exclusion = { ref: FrameRef; hidden: number; edge: { frame: FrameRef; score: number }[] }

export type ResidentModel = {
  role: 'search' | 'translate'
  model: string
  device: string
  vram_held_mb: number | null
  resident_since: number
  calls: number
  last_used_at: number | null
}

export type Filters = {
  ocr?: string | null
  asr?: string | null
  caption?: string | null
  objects?: string[]
  video_ids?: string[]
}

export type QaAnswer = {
  frame: FrameRef
  answer: string
  confidence: number
  evidence_frames: number[]
}

export type FrameInfo = {
  frame: FrameRef
  image_url: string
  ocr_text: string
  ocr_api: string
  caption: string
  transcript: string
  objects: Record<string, number>
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return res.json()
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`)
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return res.json()
}

async function put<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return res.json()
}

export const api = {
  health: () =>
    get<{
      status: string
      stores: Record<string, { count?: number }>
      gpu: { resident_models: ResidentModel[]; free_mb: Record<string, number> }
    }>('/health'),

  // Một giai đoạn = một cảnh, tả bằng NHIỀU câu bình đẳng (câu chính + gợi ý):
  // mỗi câu retrieve độc lập rồi giao mềm lại. Không gửi min_match — mặc định
  // ceil(M/2) của backend là nguồn sự thật duy nhất, y như top_k/limit.
  // 1 giai đoạn cho ra chuỗi 1 frame, đúng thứ tự của mode simi cũ.
  search: (body: SearchBody) =>
    post<{ chains: Chain[]; total: number; translations: Record<string, string>; exclusions: Exclusion[] }>(
      '/search',
      body,
    ),

  compareSearch: (body: SearchBody) => post<CompareResponse>('/search/compare', body),

  // Bản viết lại của MỘT dòng, không tìm kiếm. n=1: đo được là nhiều biến thể
  // không cải thiện gì, kể cả khi chọn tốt nhất bằng đáp án.
  rewrite: (text: string, n = 1) => post<{ queries: string[] }>('/rewrite', { text, n }),

  // Toàn bộ video_id có trong DB, để UI cho chọn giới hạn tìm trong vài video.
  videoIds: () => get<{ video_ids: string[] }>('/videos'),

  // Phán quyết DRES (CORRECT/WRONG/...) của TASK ĐANG ACTIVE — poll để tô
  // frame đã nộp trên team-strip/lưới kết quả. `task=null` = DRES không đọc
  // được task hiện tại (chưa cấu hình, mạng lỗi) — verdicts luôn rỗng khi đó.
  // `task_kind` = định dạng nộp SUY RA từ taskGroup DRES ('kis'/'qa'/'trake'
  // /null) — chỉ để UI GỢI Ý "Nộp theo" đúng khớp, không tự đổi.
  // Tham số cố định từ .env backend — UI chỉ đọc.
  note: () => get<{ text: string }>('/note'),
  setNote: (text: string) => put<{ text: string }>('/note', { text }),
  dresEvaluation: () => get<{ evaluation_id: string }>('/dres/evaluation'),
  setDresEvaluation: (evaluation_id: string) =>
    put<{ evaluation_id: string }>('/dres/evaluation', { evaluation_id }),

  config: () => get<{ trake_slots: number }>('/config'),

  verdicts: () =>
    get<{ task: string | null; task_kind: TaskKind | null; verdicts: Verdict[] }>('/verdicts'),

  frameInfo: (videoId: string, frameIdx: number) =>
    get<FrameInfo>(`/frame/info?video_id=${encodeURIComponent(videoId)}&frame_idx=${frameIdx}`),

  neighbors: (videoId: string, frameIdx: number, before = 120, after = 1000, step = 10) =>
    get<{
      video_id: string
      center: number
      total_frames: number | null
      fps: number
      frames: { frame_idx: number; time_s: number }[]
    }>(
      `/frame/neighbors?video_id=${encodeURIComponent(videoId)}&frame_idx=${frameIdx}` +
        `&before=${before}&after=${after}&step=${step}&client=${encodeURIComponent(loadUser())}`,
    ),

  // Toàn bộ keyframe đã index của video — mức soi tổng quan TRƯỚC khi nhích
  // xuống mức frame gốc bằng neighbors(). Cùng hình dạng response với neighbors.
  keyframes: (videoId: string) =>
    get<{
      video_id: string
      fps: number
      frames: { frame_idx: number; time_s: number }[]
    }>(`/frame/keyframes?video_id=${encodeURIComponent(videoId)}`),

  // Ảnh trả về là binary nên dùng thẳng làm src, không fetch qua JSON.
  // Không cần tham số nạp trước: gọi neighbors() đã kích hoạt backend nạp nền.
  // `w`: bỏ trống lấy ảnh gốc (ZoomView); truyền vào cho lưới ô nhỏ để backend
  // resize trước khi gửi — ảnh gốc 1280x720 nặng hơn nhiều so với ô hiển thị.
  // imageUrl = KEYFRAME → MEDIA_BASE (có thể local); frameUrl = frame không
  // phải keyframe (neighbors) → API_BASE luôn (local không có).
  imageUrl: (videoId: string, frameIdx: number, w?: number) =>
    `${MEDIA_BASE}/frame/image?video_id=${encodeURIComponent(videoId)}&frame_idx=${frameIdx}${w ? `&w=${w}` : ''}`,

  frameUrl: (videoId: string, frameIdx: number, w?: number) =>
    `${API_BASE}/frame/image?video_id=${encodeURIComponent(videoId)}&frame_idx=${frameIdx}${w ? `&w=${w}` : ''}`,

  // mp4 gốc, chỉ để lấy TIẾNG cho FramePlayer (Range 206 nên tua không tải hết).
  videoUrl: (videoId: string) => `${API_BASE}/frame/video?video_id=${encodeURIComponent(videoId)}`,

  // Đẩy tin ngay khi bất kỳ ai sửa giỏ hàng (backend `core/ws_hub.py`) — chỉ
  // báo "có thay đổi", không mang nội dung, App tự reloadAllBaskets() khi
  // nhận. API_BASE rỗng ở bản build (cùng origin) nên phải tự suy ws(s)://
  // từ window.location; API_BASE tuyệt đối (dev server) thì đổi mỗi tiền tố
  // http(s) sang ws(s).
  basketWsUrl: () =>
    API_BASE
      ? `${API_BASE.replace(/^http/, 'ws')}/ws/baskets`
      : `${window.location.protocol === 'https:' ? 'wss' : 'ws'}://${window.location.host}/ws/baskets`,

  basket: {
    // `task_type` là TaskKind chứ không phải string trơn: backend chỉ nhận
    // `validate.TASK_TYPES` nên giá trị khác không tồn tại, mà UI ĐỌC trường này
    // để dựng lại lựa chọn "Nộp theo" lúc mở trang (không còn ghi đè bằng 'kis').
    get: (key: string) =>
      get<{ query_id: string; task_type: TaskKind; chains: BasketChain[]; items: BasketCandidate[] }>(
        `/basket/${key}`,
      ),
    setType: (key: string, taskType: TaskKind) =>
      fetch(`${API_BASE}/basket/${key}/task_type?task_type=${taskType}`, {
        method: 'PUT',
      }).then((r) => r.json()),
    // Xoá sạch đáp án hiện tại — cả `item` (trake) lẫn `items` (kis/qa).
    clear: (key: string) => fetch(`${API_BASE}/basket/${key}`, { method: 'DELETE' }).then((r) => r.json()),
    // KIS/Q&A: thêm một ứng viên vào giỏ (bỏ qua nếu đã có sẵn đúng frame đó).
    addItem: (key: string, item: { video_id: string; frame_idx: number }) =>
      post<{ items: BasketCandidate[] }>(`/basket/${key}/items`, item),
    removeItem: (key: string, item: { video_id: string; frame_idx: number }) =>
      fetch(
        `${API_BASE}/basket/${key}/items?video_id=${encodeURIComponent(item.video_id)}&frame_idx=${item.frame_idx}`,
        { method: 'DELETE' },
      ).then((r) => r.json()),
    // KIS/Q&A: nộp thẳng MỘT frame lên DRES, không qua giỏ. Nếu frame đó đang
    // ở trong giỏ (nộp từ nút trong panel) thì backend ĐÁNH DẤU `submitted`,
    // KHÔNG xoá (2026-09-03). `video_id`/`frame_idx` luôn bắt buộc — Q&A nộp
    // answer trơn không kèm frame đã bỏ cùng ngày.
    submitItem: (key: string, item: { video_id: string; frame_idx: number; answer?: string }) =>
      post<DresSubmitReport>(`/basket/${key}/submit-item`, item),
    // TRAKE: thêm MỘT chuỗi mới vào danh sách (2026-09-15, đảo "giỏ chỉ giữ 1
    // chuỗi" — người dùng chỉ ra "nhiều người mỗi người giữ 1 trake khác video
    // được thì sao 1 người lại không"). KHÔNG thay hẳn đáp án cũ — cho phép
    // giữ song song vài chuỗi đang nghi ngờ để so sánh trước khi nộp.
    addChain: (key: string, chain: { video_id: string; frame_ids: (number | null)[] }) =>
      post<{ chains: BasketChain[] }>(`/basket/${key}/chains`, chain),
    removeChain: (key: string, chainIdx: number) =>
      fetch(`${API_BASE}/basket/${key}/chains/${chainIdx}`, { method: 'DELETE' }).then((r) => r.json()),
    // TRAKE: gán frame cho đúng một giai đoạn (0-based) của chuỗi `chainIdx`.
    setChainStage: (
      key: string,
      chainIdx: number,
      stage: number,
      item: { video_id: string; frame_idx: number },
    ) => post<{ chains: BasketChain[] }>(`/basket/${key}/chains/${chainIdx}/stage/${stage}`, item),
    removeChainStage: (key: string, chainIdx: number, stage: number) =>
      fetch(`${API_BASE}/basket/${key}/chains/${chainIdx}/stage/${stage}`, { method: 'DELETE' }).then((r) =>
        r.json(),
      ),
    // TRAKE: mở thêm MỘT ô trống ở cuối chuỗi `chainIdx` (chưa chọn frame) —
    // lưu lại ở backend nên ai mở team-strip cũng thấy ô đang mở, không chỉ
    // riêng người bấm. No-op nếu đã chạm trần TRAKE_SLOTS.
    revealChainStage: (key: string, chainIdx: number) =>
      post<{ chains: BasketChain[] }>(`/basket/${key}/chains/${chainIdx}/stage/reveal`, {}),
    validate: (key: string, nStages?: number) =>
      get<{ ok: boolean; errors: string[]; warnings: string[] }>(
        `/basket/${key}/validate${nStages ? `?n_stages=${nStages}` : ''}`,
      ),
    // TRAKE nộp thẳng chuỗi (có thể 1 frame) theo N của riêng lần nộp — không đụng giỏ.
    submitTrake: (key: string, item: { video_id: string; frame_ids: number[] }, nStages: number) =>
      post<DresSubmitReport>(`/basket/${key}/submit-trake?n_stages=${nStages}`, item),
    // TRAKE-only: nộp MỘT chuỗi `chainIdx` trong danh sách. KIS/Q&A dùng submitItem.
    submitDres: (key: string, chainIdx: number, nStages?: number) =>
      post<DresSubmitReport>(
        `/basket/${key}/chains/${chainIdx}/submit-dres${nStages ? `?n_stages=${nStages}` : ''}`,
        {},
      ),
  },


}

/** TRAKE only — MỘT chuỗi trong danh sách `chains` (2026-09-15, đảo "giỏ chỉ
 *  giữ 1 chuỗi": một user giữ được nhiều chuỗi song song để so sánh trước khi
 *  nộp). `frame_ids[i]` là frame của giai đoạn i, null nghĩa là chưa chọn. */
export type BasketChain = {
  video_id: string
  frame_ids: (number | null)[]
  /** Đã nộp lên DRES. Chuỗi KHÔNG bị xoá sau khi nộp (2026-09-03); mọi thao tác
   *  sửa chuỗi ở backend làm rụng cờ này. */
  submitted?: boolean
  /** epoch giây lúc chuỗi được thêm vào (2026-09-15) — team-strip sắp theo
   *  cái này, không theo thứ tự user. Thiếu (chuỗi cũ trước tính năng này,
   *  hoặc nâng cấp từ `item` đơn) coi như 0. */
  added_at?: number
}

/** KIS/Q&A — một ứng viên trong danh sách nhiều ứng viên của `items`. Answer
 *  không lưu ở đây: gõ tại thời điểm nộp (xem `api.basket.submitItem`). */
export type BasketCandidate = {
  video_id: string
  frame_idx: number
  /** Đã nộp lên DRES. Ứng viên KHÔNG bị xoá khỏi giỏ sau khi nộp (2026-09-03) —
   *  cờ này chỉ để MẮT phân biệt, nộp lại vẫn được. */
  submitted?: boolean
  /** epoch giây lúc thêm vào giỏ (2026-09-15) — team-strip sắp theo cái này,
   *  không theo thứ tự user. Thiếu (dữ liệu cũ trước tính năng này) coi như 0. */
  added_at?: number
}

/** Phán quyết DRES cho một frame đã nộp, khoá theo TASK ĐANG ACTIVE (xem
 *  AGENTS.md §3.5) — poll qua `api.verdicts()`. */
export type Verdict = {
  video_id: string
  frame_idx: number
  verdict: 'CORRECT' | 'WRONG' | 'INDETERMINATE' | 'UNDECIDABLE' | 'PARTIALLY_CORRECT'
  user: string
}

export type DresSubmitReport = {
  ok: boolean
  submitted: number
  errors: string[]
  /** Phán quyết của CHÍNH lần nộp này, thẳng từ response DRES — null khi
   *  DRES không trả về được (không chặn `ok`, tính năng phụ). */
  verdict: Verdict['verdict'] | null
  description: string | null
}

/** Đổi giây sang mm:ss.s để hiển thị. */
export function secToTime(sec: number): string {
  const m = Math.floor(sec / 60)
  return `${String(m).padStart(2, '0')}:${(sec % 60).toFixed(1).padStart(4, '0')}`
}

/** Đổi frame sang mm:ss.s. fps mặc định 25 — chỉ đúng cho video CFR; video VFR
 *  (N001–N100) phải dùng `time_s` thật mà backend trả kèm frame, không hàm này. */
export function frameToTime(frameIdx: number, fps = 25): string {
  return secToTime(frameIdx / (fps || 25))
}
