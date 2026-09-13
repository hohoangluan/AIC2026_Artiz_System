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
export const KNOWN_USERS = ['luanhh', 'longhd', 'locvt', 'nguyenna', 'luanlk']

/** Đổi hậu tố loại truy vấn của tên file CSV sơ tuyển, GIỮ nguyên phần đầu:
 *  `query-p1-7-kis` + qa -> `query-p1-7-qa`. Hậu tố là thứ BTC đọc để biết
 *  loại truy vấn (§1 FORMAT_NOP_BAI_SO_TUYEN.md) nên không được để lệch task,
 *  nhưng số thứ tự query người dùng tự đặt thì phải giữ. */
export const withTaskSuffix = (name: string, task: TaskKind) =>
  `${(name || 'query-p1-1').replace(/-(kis|qa|trake)$/, '')}-${task}`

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

// Bài toán chỉ quyết định ĐỊNH DẠNG NỘP (giỏ đáp án + CSV + DRES).
export type TaskKind = 'kis' | 'qa' | 'trake'
export type FrameRef = {
  video_id: string
  frame_idx: number
  keyframe_id: string
  shot_id: string
  timestamp_ms: number
}

export type Chain = {
  video_id: string
  frames: FrameRef[]
  score: number
  image_urls: string[]
}

/** Một model đang thường trú trên GPU — /health khai ra để người dùng chung máy tra được. */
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

async function put<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return res.json()
}

async function patch<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'PATCH',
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
  search: (body: {
    stages: { queries: string[]; filters?: Filters }[]
    top_k?: number
    limit?: number
    min_gap?: number
    max_gap?: number
  }) => post<{ chains: Chain[]; total: number }>('/search', body),

  // Bản viết lại của MỘT dòng, không tìm kiếm. n=1: đo được là nhiều biến thể
  // không cải thiện gì, kể cả khi chọn tốt nhất bằng đáp án (xem AGENTS.md §5).
  rewrite: (text: string, n = 1) => post<{ queries: string[] }>('/rewrite', { text, n }),

  // Toàn bộ video_id có trong DB, để UI cho chọn giới hạn tìm trong vài video.
  videoIds: () => get<{ video_ids: string[] }>('/videos'),

  // Phán quyết DRES (CORRECT/WRONG/...) của TASK ĐANG ACTIVE — poll để tô
  // frame đã nộp trên team-strip/lưới kết quả. `task=null` = DRES không đọc
  // được task hiện tại (chưa cấu hình, mạng lỗi) — verdicts luôn rỗng khi đó.
  // `task_kind` = định dạng nộp SUY RA từ taskGroup DRES ('kis'/'qa'/'trake'
  // /null) — chỉ để UI GỢI Ý "Nộp theo" đúng khớp, không tự đổi.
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
  imageUrl: (videoId: string, frameIdx: number, w?: number) =>
    `${API_BASE}/frame/image?video_id=${encodeURIComponent(videoId)}&frame_idx=${frameIdx}${w ? `&w=${w}` : ''}`,

  // #t=<giây> để trình duyệt tua thẳng tới khoảnh khắc. Backend trả nguyên file
  // mp4 và Starlette xử lý header Range, nên tua không phải tải hết video.
  videoUrl: (videoId: string, timeSec: number) =>
    `${API_BASE}/frame/video?video_id=${encodeURIComponent(videoId)}#t=${Math.max(0, timeSec).toFixed(2)}`,

  // Bộ HLS build sẵn (nếu video có) — trình duyệt chỉ tải segment quanh vị trí
  // đang xem thay vì nguyên file mp4. Fallback về videoUrl() khi không có.
  hlsUrl: (videoId: string) => `${API_BASE}/frame/hls/${encodeURIComponent(videoId)}/playlist.m3u8`,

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
      get<{ query_id: string; task_type: TaskKind; item: BasketItem | null; items: BasketCandidate[] }>(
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
    // TRAKE: gán frame cho đúng một giai đoạn (0-based), không đụng giai đoạn khác.
    setStage: (key: string, stage: number, item: { video_id: string; frame_idx: number }) =>
      post<{ item: BasketItem | null }>(`/basket/${key}/stage/${stage}`, item),
    // TRAKE: đặt CẢ chuỗi trong một request, thay hẳn đáp án cũ. Dùng cho nút nộp
    // thẳng một chuỗi ở kết quả chain-search — không phải bỏ từng frame vào giỏ.
    setStages: (key: string, item: { video_id: string; frame_ids: number[] }) =>
      post<{ item: BasketItem | null }>(`/basket/${key}/stages`, item),
    removeStage: (key: string, stage: number) =>
      fetch(`${API_BASE}/basket/${key}/stage/${stage}`, { method: 'DELETE' }).then((r) => r.json()),
    validate: (key: string, nStages?: number) =>
      get<{ ok: boolean; errors: string[]; warnings: string[] }>(
        `/basket/${key}/validate${nStages ? `?n_stages=${nStages}` : ''}`,
      ),
    // TRAKE-only: nộp cả chuỗi trong `item.frame_ids`. KIS/Q&A dùng submitItem.
    submitDres: (key: string, nStages?: number) =>
      post<DresSubmitReport>(
        `/basket/${key}/submit-dres${nStages ? `?n_stages=${nStages}` : ''}`,
        {},
      ),
  },

  /** Nộp bài vòng sơ tuyển (CSV) — đường HOÀN TOÀN tách khỏi `basket` ở trên
   *  (nộp DRES trực tiếp). MỘT danh sách mỗi người tại một thời điểm: xong một
   *  query thì xuất CSV rồi `clear()`. Gỡ tính năng: xoá khối này +
   *  Round1Panel.tsx. */
  round1: {
    get: (user: string) => get<Round1List>(`/round1/list?user=${encodeURIComponent(user)}`),
    setMeta: (user: string, name: string, task: TaskKind) =>
      put<Round1List>(`/round1/list?user=${encodeURIComponent(user)}`, { name, task }),
    clear: (user: string) =>
      fetch(`${API_BASE}/round1/list?user=${encodeURIComponent(user)}`, { method: 'DELETE' }).then(
        (r) => r.json() as Promise<Round1List>,
      ),
    addRow: (user: string, row: Round1RowIn) =>
      post<{ list: Round1List; duplicate: boolean }>(
        `/round1/list/rows?user=${encodeURIComponent(user)}`,
        row,
      ),
    // Đổ nguyên danh sách kết quả vào các chỗ còn trống — backend tự bỏ dòng
    // trùng và tự dừng ở 100, UI không phải tính còn bao nhiêu chỗ.
    addRows: (user: string, rows: Round1RowIn[]) =>
      post<{ list: Round1List; added: number }>(
        `/round1/list/rows/bulk?user=${encodeURIComponent(user)}`,
        { rows },
      ),
    setAnswer: (user: string, rank: number, answer: string) =>
      patch<Round1List>(`/round1/list/rows/${rank}/answer?user=${encodeURIComponent(user)}`, {
        answer,
      }),
    // Q&A: gõ answer MỘT lần rồi lan ra — 100 dòng trải trên 27-73 video khác
    // nhau (đo trên kho thật) nên không ai gõ nổi từng dòng.
    spreadAnswer: (user: string, rank: number) =>
      patch<{ list: Round1List; touched: number }>(
        `/round1/list/rows/${rank}/answer/spread?user=${encodeURIComponent(user)}`,
        {},
      ),
    fillEmptyAnswers: (user: string) =>
      patch<{ list: Round1List; filled: number }>(
        `/round1/list/answers/fill-empty?user=${encodeURIComponent(user)}`,
        {},
      ),
    reorder: (user: string, rank: number, newRank: number) =>
      patch<Round1List>(`/round1/list/rows/${rank}/reorder?user=${encodeURIComponent(user)}`, {
        new_rank: newRank,
      }),
    removeRow: (user: string, rank: number) =>
      fetch(`${API_BASE}/round1/list/rows/${rank}?user=${encodeURIComponent(user)}`, {
        method: 'DELETE',
      }).then((r) => r.json() as Promise<Round1List>),
    csvUrl: (user: string) => `${API_BASE}/round1/list/csv?user=${encodeURIComponent(user)}`,
  },
}

/** Một dòng trong file CSV nộp sơ tuyển. `rank` = thứ tự dòng, backend tự gán
 *  khi thêm và tự dồn lại khi xoá — UI không bao giờ tự tính `rank`. */
export type Round1Row = {
  rank: number
  video_id: string
  frame_idx?: number
  answer?: string
  frame_ids?: number[]
}

/** `name` = tên file CSV sẽ tải về, `task` quyết định hình dạng mỗi dòng. */
export type Round1List = { name: string; task: TaskKind; rows: Round1Row[] }

/** Payload thêm dòng — router lọc field theo `task` của danh sách. */
export type Round1RowIn = {
  video_id: string
  frame_idx?: number
  answer?: string
  frame_ids?: number[]
}

/** TRAKE only — một phần tử mỗi giai đoạn, null nghĩa là giai đoạn đó chưa chọn frame. */
export type BasketItem = {
  video_id: string
  frame_ids: (number | null)[]
  /** Đã nộp lên DRES. Chuỗi KHÔNG bị xoá sau khi nộp (2026-09-03); mọi thao tác
   *  sửa chuỗi ở backend làm rụng cờ này. */
  submitted?: boolean
}

/** KIS/Q&A — một ứng viên trong danh sách nhiều ứng viên của `items`. Answer
 *  không lưu ở đây: gõ tại thời điểm nộp (xem `api.basket.submitItem`). */
export type BasketCandidate = {
  video_id: string
  frame_idx: number
  /** Đã nộp lên DRES. Ứng viên KHÔNG bị xoá khỏi giỏ sau khi nộp (2026-09-03) —
   *  cờ này chỉ để MẮT phân biệt, nộp lại vẫn được. */
  submitted?: boolean
}

/** Phán quyết DRES cho một frame đã nộp, khoá theo TASK ĐANG ACTIVE (xem
 *  AGENTS.md §3.5) — poll qua `api.verdicts()`. */
export type Verdict = {
  video_id: string
  frame_idx: number
  verdict: 'CORRECT' | 'WRONG' | 'INDETERMINATE' | 'UNDECIDABLE' | 'PARTIALLY_CORRECT'
  user: string
}

type DresSubmitReport = {
  ok: boolean
  submitted: number
  errors: string[]
  /** Phán quyết của CHÍNH lần nộp này, thẳng từ response DRES — null khi
   *  DRES không trả về được (không chặn `ok`, tính năng phụ). */
  verdict: Verdict['verdict'] | null
}

/** Đổi frame sang mm:ss.s để hiển thị. fps mặc định 25 chỉ dùng khi thiếu dữ liệu. */
export function frameToTime(frameIdx: number, fps = 25): string {
  const total = frameIdx / (fps || 25)
  const m = Math.floor(total / 60)
  return `${String(m).padStart(2, '0')}:${(total % 60).toFixed(1).padStart(4, '0')}`
}
