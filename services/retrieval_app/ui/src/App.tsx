import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import {
  api,
  frameToTime,
  secToTime,
  KNOWN_USERS,
  loadUser,
  saveUser,
  type BasketCandidate,
  type BasketChain,
  type Chain,
  type DresSubmitReport,
  type Exclusion,
  type Filters,
  type FrameRef,
  type TaskKind,
  type Verdict,
} from './api'
import { ASR_MODES, ASR_LABELS, comparisonRanges, columnForIndex, neighboringFrame, PendingSubmissions, type AsrMode } from './asrComparison'
import type { CompareResponse } from './api'
import { BoltIcon, CheckIcon, FilmIcon, ImageIcon, MicIcon, PencilIcon, RocketIcon, SearchIcon, SparkleIcon, StopIcon, TrashIcon, XIcon } from './icons'

/** Bấm ⚡ hai lần lên cùng frame không thêm hai dòng — cùng khoá dùng cho
 *  `.selected` (kis/qa) và Set/Map. */
const candidateKey = (video_id: string, frame_idx: number) => `${video_id}:${frame_idx}`

const TASKS: { key: TaskKind; label: string }[] = [
  { key: 'kis', label: 'KIS' },
  { key: 'qa', label: 'Q&A' },
  { key: 'trake', label: 'TRAKE' },
]

/** Nhận giọng nói chạy TRONG trình duyệt, không gửi audio đi đâu cả.
 *
 *  Chọn Web Speech thay vì gửi audio cho Gemini vì `interimResults` cho chữ chạy
 *  vào ô NGAY trong lúc đang nói — ngừng nói là đã có chữ, không còn lượt chờ nào
 *  để tối ưu. Gửi audio thì phải nói xong mới bắt đầu xử lý (1–3s), lại tốn quota
 *  bằng token audio. Việc dịch Việt→Anh không cần làm ở đây: nút ✨ đã ép sang
 *  tiếng Anh VÀ ép về ngôn ngữ thị giác SigLIP hiểu, tốt hơn một bản dịch trơ.
 *
 *  ⚠️ Chỉ chạy trong secure context (https hoặc localhost). UI đang dùng qua SSH
 *  forward tới localhost:8445 nên hợp lệ; mở bằng http://<ip> sẽ bị chặn.
 */
const SR: any =
  (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
const VOICE_OK = Boolean(SR)

/** Im lặng bao lâu thì tự chốt. Đây là lý do phải dùng `continuous = true` kèm
 *  đồng hồ riêng: `continuous = false` dừng ngay sau CỤM NÓI ĐẦU TIÊN, nên ngập
 *  ngừng nửa giây giữa câu là mất phần sau. */
const VOICE_SILENCE_MS = 2500
// Mức 'neighbors' của ShotViewer giữ ít frame TRƯỚC center để không mất ngữ
// cảnh, nhưng tải chủ yếu VỀ SAU — người dùng nhích tới thường đang tìm khoảnh
// khắc còn ở phía trước trong video.
const NEIGHBORS_BEFORE_COUNT = 12
const NEIGHBORS_AFTER_STEP = 100


/** Ô nào đang được micro ghi vào.
 *
 *  Không dùng chung một hình dạng `{row, line}` cho tất cả được: OCR/ASR thuộc
 *  về một GIAI ĐOẠN nhưng không phải một "line", còn ô Câu hỏi của Q&A không
 *  thuộc giai đoạn nào. `'row' in t` là cách hỏi "đích này có thuộc giai đoạn
 *  nào không" — dùng khi xoá giai đoạn phải dừng micro của chính nó. */
type VoiceTarget =
  | { kind: 'line'; row: number; line: number }
  | { kind: 'ocr' | 'asr'; row: number }

const sameTarget = (a: VoiceTarget, b: VoiceTarget) =>
  a.kind === b.kind &&
  ('row' in a && 'row' in b ? a.row === b.row : true) &&
  (a.kind === 'line' && b.kind === 'line' ? a.line === b.line : true)


/** Một ô nhập câu mô tả: dòng Query chính hay một gợi ý đều dùng kiểu này —
 *  backend chấm điểm chúng BÌNH ĐẲNG nên UI cũng không nên tách hai kiểu. */
type QueryLine = {
  text: string
  variants: string[]    // bản rewrite từ Gemini (n=1), bấm là ĐIỀN vào `text`
  loading: boolean
}

// Một dòng = một GIAI ĐOẠN = một cảnh, tả bằng nhiều câu bình đẳng
// (`lines[0]` là ô Query, phần sau là gợi ý). Mỗi câu retrieve độc lập rồi giao
// mềm lại — xem core/retrieval.py::soft_intersect. Filter thuộc về cả giai
// đoạn: trong một cảnh, lọc OCR/object khác nhau cho từng vế mô tả là vô nghĩa.
type Row = {
  lines: QueryLine[]
  ocr: string
  asr: string
  // Giới hạn tìm trong vài video, không gõ tay. Phần tử là video_id
  // (`L26_V001`) HOẶC nhãn của một TẬP (`VIDEO_SETS[i].label`) — tập chỉ được
  // trải ra thành video_id ở `expandVideoIds()` lúc dựng payload.
  videoIds: string[]
  // Ảnh mẫu (kéo-thả một frame vào giai đoạn) — vế thêm cho nhánh milvus,
  // bình đẳng với các câu chữ (xem core/retrieval.py::search). Kéo tiếp một
  // ảnh khác vào cùng giai đoạn thì NỐI ĐUÔI (nhiều ảnh mẫu cùng lúc), không
  // thay thế — giống cách "+ " thêm câu gợi ý chứ không xoá câu cũ.
  imageRefs: ImageQueryRef[]
}

/** Chỉ 2 trường backend thật sự cần cho ảnh mẫu (`video.get_jpeg`) — không
 *  dùng `FrameRef` đầy đủ vì nguồn kéo có thể là `BasketCandidate` (giỏ)
 *  vốn không có `keyframe_id`/`shot_id`/`timestamp_ms`. */
type ImageQueryRef = { video_id: string; frame_idx: number }

const emptyLine = (): QueryLine => ({ text: '', variants: [], loading: false })

const emptyRow = (): Row => ({
  lines: [emptyLine()],
  ocr: '',
  asr: '',
  videoIds: [],
  imageRefs: [],
})

/** Các câu đem đi tìm của một giai đoạn, luôn là thứ đang hiện trong các ô.
 *
 *  Trước đây có thêm state `chosen` trỏ vào một biến thể rewrite, nên câu thật
 *  sự gửi đi có thể KHÁC câu người dùng đang nhìn. Giờ bấm một biến thể là điền
 *  thẳng nó vào ô nhập (sửa tiếp được, không tự tìm) — ô nhập là nguồn sự thật
 *  duy nhất và không còn hai đường phải đồng bộ.
 *
 *  Ô trống bị loại tại đây: gửi lên thì backend đếm nó vào min_match và nhánh
 *  vector siết chặt hơn người dùng tưởng.
 */
const rowQueries = (r: Row) => r.lines.map((l) => l.text.trim()).filter(Boolean)

/** Dòng có gì để tìm: chữ để encode, hoặc ít nhất một bộ lọc — chỉ lọc không
 *  chữ vẫn hợp lệ (backend lấy thẳng từ tập khoá ES, xem core/retrieval.py). */
const rowHasContent = (r: Row) =>
  rowQueries(r).length > 0 ||
  !!r.ocr.trim() ||
  !!r.asr.trim() ||
  r.videoIds.length > 0 ||
  r.imageRefs.length > 0

/** Các TẬP video (HCMAI24: L01–L12 batch1, L13–L24 batch2), gộp theo chủ đề.
 *  Tên chủ đề KHÔNG có trong DB (`GET /videos` chỉ trả `L21_V001`…) nên phải
 *  chép cứng ở đây — nhưng SỰ TỒN TẠI của một tập vẫn do dữ liệu quyết định, xem
 *  `videoOptions`: tập nào chưa ingest video nào thì không hiện trong ô chọn.
 *
 *  `label` chính là giá trị lưu trong `Row.videoIds` (ObjectPicker lưu đúng
 *  chuỗi nó hiển thị) — nên nó vừa là nhãn vừa là khoá tra ngược ở
 *  `expandVideoIds`. Không cần parse gì từ chuỗi hiển thị. */
// L01–L22 là cùng chương trình "60 giây" HTV, mỗi tháng hai tập từ 10/2023 (theo
// ngày tháng đọc trong ASR). Nhãn theo khuôn `mã · tên · nội dung`: mã đứng đầu
// để quét danh sách, tháng/năm là chỗ khác nhau giữa các tập. Thứ tự: nhóm lớn,
// các cụm tháng (▣), rồi từng tập.
const L = (n: number) => `L${String(n).padStart(2, '0')}`
const monthPairs = Array.from({ length: 11 }, (_, k) => {
  const m = 9 + k
  return { a: L(2 * k + 1), b: L(2 * k + 2), when: `tháng ${(m % 12) + 1}/${2023 + Math.floor(m / 12)}` }
})
const VIDEO_SETS: { label: string; re: RegExp }[] = [
  { label: '▣ L01–L22 · 60 Giây HTV · tất cả', re: /^L(0\d|1\d|2[0-2])_/ },
  ...monthPairs.map(({ a, b, when }) => ({ label: `▣ ${a}–${b} · 60 Giây HTV · ${when}`, re: new RegExp(`^(${a}|${b})_`) })),
  ...monthPairs.flatMap(({ a, b, when }) =>
    [a, b].map((c) => ({ label: `${c} · 60 Giây HTV · ${when}`, re: new RegExp(`^${c}_`) })),
  ),
  { label: 'L23 · Đua xe đạp', re: /^L23_/ },
  { label: 'L24 · Múa lân múa rồng', re: /^L24_/ },
]

/** Đổi lựa chọn của ô Video thành danh sách video_id phẳng mà backend hiểu.
 *
 *  Chọn một TẬP giữ nguyên MỘT chip trên giao diện (chọn "nấu ăn" rồi thấy 50
 *  chip L26_V0xx đổ ra thì ô filter ngập, mà bỏ tập lại phải xoá từng cái) —
 *  chỗ trải là ĐÂY, lúc dựng payload. Backend không biết khái niệm "tập":
 *  `Filters.video_ids` vẫn là danh sách video_id như trước, không đổi contract. */
function expandVideoIds(selected: string[], all: string[]): string[] {
  const out = selected.flatMap((s) => {
    const set = VIDEO_SETS.find((v) => v.label === s)
    return set ? all.filter((v) => set.re.test(v)) : [s]
  })
  return Array.from(new Set(out))
}

function toFilters(r: Row, allVideoIds: string[]): Filters {
  return {
    ocr: r.ocr.trim() || null,
    asr: r.asr.trim() || null,
    // Object đã bỏ khỏi UI (2026-08-20) — luôn gửi rỗng, backend vẫn nhận
    // trường này nên không cần đổi contract.
    objects: [],
    video_ids: expandVideoIds(r.videoIds, allVideoIds),
  }
}

function frameKey(f: { video_id: string; frame_idx: number }) {
  return `${f.video_id}:${f.frame_idx}`
}

/** Nối các chuỗi khác rỗng, bỏ trùng, cách nhau bằng dấu cách — cùng cách gộp
 *  `core/retrieval.py::_merge_text` dùng ở backend cho ocr/asr của nhiều dòng. */
function mergeText(vals: string[]): string {
  const seen = new Set<string>()
  const out: string[] = []
  for (const v of vals) {
    const t = v.trim()
    if (t && !seen.has(t)) {
      seen.add(t)
      out.push(t)
    }
  }
  return out.join(' ')
}

/** Mọi câu mô tả (câu chính + gợi ý) của các giai đoạn — chữ để tô trong caption. */
const rowsQueryText = (rs: Row[]) => mergeText(rs.flatMap((r) => r.lines.map((l) => l.text)))

// Từ nối quá phổ biến: tô hết trong caption dài thì loãng, không chỉ ra được chỗ khớp thật.
const CAPTION_STOP = new Set(['có', 'và', 'của', 'là', 'ở', 'trong', 'một', 'những', 'các', 'với', 'cho', 'được', 'đang'])

/** Bỏ dấu tiếng Việt, giữ nguyên độ dài chuỗi (mỗi ký tự gốc luôn decompose
 *  qua NFD thành đúng một base char + N dấu phụ, nên strip dấu phụ không đổi
 *  số ký tự) — nhờ vậy vị trí match trên bản bỏ dấu áp thẳng lại được lên
 *  chuỗi gốc có dấu. "đ"/"Đ" không decompose qua NFD (là chữ cái riêng, không
 *  phải chữ có dấu phụ) nên phải thay tay trước. */
function stripDiacritics(s: string): string {
  return s
    .replace(/đ/g, 'd')
    .replace(/Đ/g, 'D')
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
}

/** Tô đậm từng TỪ của `query` xuất hiện HOÀN CHỈNH trong `text` — bám theo
 *  cách backend khớp (Elasticsearch tách token rồi so từng token, không so
 *  substring), nên `asr="hai"` KHÔNG tô chữ "hai" nằm trong "thai"; phải là
 *  đúng một từ đứng riêng. Case-insensitive và không phân biệt dấu tiếng Việt
 *  (so khớp trên bản đã bỏ dấu của cả hai vế, rồi ánh xạ vị trí ngược lại text
 *  GỐC có dấu để tô đúng chỗ).
 *
 *  Vẫn không phải BM25/fuzzy thật: backend còn `fuzziness=AUTO` sửa được chính
 *  tả lệch một ký tự, còn ở đây thì không — OCR vỡ chữ thì không tô được gì,
 *  đó không phải lỗi hiển thị. Dùng chung cho cả panel OCR và ASR trong
 *  `ZoomView`. */
function highlightMatch(text: string, query: string): React.ReactNode {
  // Bỏ dấu câu bám hai đầu mỗi từ, cho giống bước tokenize của ES: gõ "hai,"
  // vẫn phải tô được chữ "hai".
  const words = query
    .trim()
    .split(/\s+/)
    .map((w) => stripDiacritics(w.toLowerCase()).replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, ''))
    .filter(Boolean)
  if (!words.length || !text) return text
  const normalizedText = stripDiacritics(text.toLowerCase())
  const pattern = words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')
  // Lookaround thay vì \b: \b là ranh giới theo bảng chữ ASCII, còn đây so
  // trên chuỗi đã bỏ dấu nhưng vẫn có thể lẫn ký tự ngoài ASCII (OCR rác).
  const re = new RegExp(`(?<![\\p{L}\\p{N}])(?:${pattern})(?![\\p{L}\\p{N}])`, 'gu')
  const merged: [number, number][] = []
  let m: RegExpExecArray | null
  while ((m = re.exec(normalizedText))) {
    const [start, end] = [m.index, m.index + m[0].length]
    const last = merged[merged.length - 1]
    if (last && start <= last[1]) last[1] = Math.max(last[1], end)
    else merged.push([start, end])
  }
  if (!merged.length) return text
  const out: React.ReactNode[] = []
  let cursor = 0
  merged.forEach(([start, end], i) => {
    if (start > cursor) out.push(text.slice(cursor, start))
    out.push(<mark key={i}>{text.slice(start, end)}</mark>)
    cursor = end
  })
  if (cursor < text.length) out.push(text.slice(cursor))
  return out
}

/** Bỏ dấu + thường hoá để so khớp gợi ý. Ô Video giờ có cả tên tập tiếng Việt
 *  ("nấu ăn", "đôi mắt Mekong") — bắt gõ đúng dấu là bắt bật bộ gõ giữa lúc
 *  đang chạy đua, mà tên tập vốn chỉ là nhãn để tìm chứ không phải dữ liệu. */
const noAccent = (s: string) =>
  s
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .replace(/Đ/g, 'D')
    .toLowerCase()

const spaced = (s: string) => s.replace(/[^\p{L}\p{N}]+/gu, ' ').trim()

// ── Ô chọn Object kiểu autocomplete ──────────────────────────────────────
// Hơn 60 tag nên bày hết ra chip là ngập màn hình; ở đây chỉ xổ danh sách khi
// focus và lọc dần theo chữ gõ vào.
function ObjectPicker({
  selected,
  classes,
  onChange,
  placeholder = 'Object',
  onEnter,
  onFocusField,
  id,
}: {
  selected: string[]
  classes: string[]
  onChange: (next: string[]) => void
  placeholder?: string
  onEnter?: () => void
  // Cùng cơ chế với AutoGrowTextarea/FilterLine: `id` để Alt+4 focus thẳng
  // bằng getElementById, `onFocusField` để App biết giai đoạn nào đang active.
  onFocusField?: () => void
  id?: string
}) {
  const [text, setText] = useState('')
  const [open, setOpen] = useState(false)
  const [cursor, setCursor] = useState(0)
  const boxRef = useRef<HTMLDivElement>(null)

  const matches = useMemo(() => {
    const q = noAccent(text.trim())
    return classes
      .filter((c) => !selected.includes(c) && (!q || noAccent(spaced(c)).includes(noAccent(spaced(q)))))
      .slice(0, 50)
  }, [text, classes, selected])

  useEffect(() => setCursor(0), [text])

  // Bấm ra ngoài thì đóng — dropdown nổi nên không tự mất focus.
  useEffect(() => {
    if (!open) return
    const away = (e: MouseEvent) => {
      if (!boxRef.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', away)
    return () => document.removeEventListener('mousedown', away)
  }, [open])

  const pick = (c: string) => {
    onChange([...selected, c])
    setText('')
    setCursor(0)
    setOpen(false)
  }

  return (
    <div className="object-field" ref={boxRef}>
      {selected.length > 0 && (
        <div className="object-chips">
          {selected.map((c) => (
            <span key={c}>
              {c}
              <button type="button" onClick={() => onChange(selected.filter((x) => x !== c))}>
                ×
              </button>
            </span>
          ))}
        </div>
      )}
      <input
        id={id}
        value={text}
        placeholder={placeholder}
        onChange={(e) => {
          setText(e.target.value)
          setOpen(true)
        }}
        onFocus={() => {
          setOpen(true)
          onFocusField?.()
        }}
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            setOpen(false)
            return
          }
          // Không có gợi ý để chọn (dropdown đóng hoặc rỗng) thì Enter tìm
          // kiếm luôn, giống ô Query — chỉ khi ĐANG chọn trong dropdown mới
          // chặn lại (nhánh Enter bên dưới).
          if (e.key === 'Enter' && (!open || !matches.length)) {
            e.preventDefault()
            onEnter?.()
            return
          }
          if (!open || !matches.length) return
          if (e.key === 'ArrowDown') {
            e.preventDefault()
            setCursor((c) => Math.min(matches.length - 1, c + 1))
          } else if (e.key === 'ArrowUp') {
            e.preventDefault()
            setCursor((c) => Math.max(0, c - 1))
          } else if (e.key === 'Enter') {
            // Chặn Enter chạy tìm kiếm khi đang chọn trong dropdown.
            e.preventDefault()
            e.stopPropagation()
            pick(matches[cursor])
          }
        }}
      />
      {open && matches.length > 0 && (
        <ul className="object-dropdown">
          {matches.map((c, i) => (
            <li key={c}>
              <button
                type="button"
                className={i === cursor ? 'on' : ''}
                onMouseEnter={() => setCursor(i)}
                onClick={() => pick(c)}
              >
                {c}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

// ── Ô nhập tự giãn chiều cao ─────────────────────────────────────────────
// <input> một dòng cắt mất chữ khi câu dài — <textarea> tự xuống dòng theo
// chiều rộng, còn chiều cao phải tự chỉnh bằng tay vì CSS không co giãn
// textarea theo nội dung. Giới hạn 160px rồi cuộn để câu quá dài (paste cả
// đoạn) không đẩy vỡ layout phía dưới.
function AutoGrowTextarea({
  value,
  onChange,
  onKeyDown,
  onFocus,
  placeholder,
  className,
  id,
}: {
  value: string
  onChange: (v: string) => void
  onKeyDown?: (e: React.KeyboardEvent<HTMLTextAreaElement>) => void
  // Phím tắt Alt+2/3 focus thẳng ô OCR/ASR của giai đoạn đang active bằng
  // `getElementById` — đơn giản hơn hẳn xâu chuỗi ref qua nhiều tầng component
  // (Row -> QueryLine/FilterLine) chỉ để phục vụ một tính năng phím tắt.
  onFocus?: () => void
  placeholder?: string
  className?: string
  id?: string
}) {
  const ref = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    // scrollHeight đo phần content+padding, KHÔNG tính border. box-sizing:
    // border-box thì set height=scrollHeight sẽ hụt mất đúng bề dày border —
    // ô có border (.filter-textarea, 1px) lúc nào cũng thừa ra vài phần trăm
    // pixel nội dung, overflow-y:auto hiện thanh cuộn dù chỉ có 1 dòng trống.
    // Cộng lại border trước khi so sánh với max-height 160.
    const { borderTopWidth, borderBottomWidth } = getComputedStyle(el)
    const border = parseFloat(borderTopWidth) + parseFloat(borderBottomWidth)
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight + border, 160)}px`
  }, [value])

  return (
    <textarea
      ref={ref}
      id={id}
      rows={1}
      value={value}
      placeholder={placeholder}
      className={className}
      onChange={(e) => onChange(e.target.value)}
      onKeyDown={onKeyDown}
      onFocus={onFocus}
    />
  )
}

/** Ô lọc OCR/ASR: textarea + nút 🎤, không có ✨.
 *
 *  Không có nút rewrite vì OCR/ASR khớp với chữ và lời TIẾNG VIỆT trong chính
 *  video (`search_ocr`/`search_asr` trên index `frame_text`) — dịch sang tiếng
 *  Anh là phá đúng thứ chúng cần khớp.
 *
 *  Không tái dùng `.field-input-shell` như ô Query: shell đó min-height 42px còn
 *  ô lọc là 28px, bọc vào thì mỗi giai đoạn cao thêm ~28px. */
function FilterLine({
  value,
  onChange,
  onEnter,
  onFocus,
  placeholder,
  recording,
  id,
}: {
  value: string
  onChange: (v: string) => void
  onEnter: () => void
  onFocus?: () => void
  placeholder: string
  // Chỉ còn dùng để TÔ SÁNG ô này khi mic chung (dải trên đầu sidebar) đang
  // thu vào đây — không còn nút mic riêng trong từng ô, xem toggleFocusedMic.
  recording: boolean
  id?: string
}) {
  return (
    <div className={`filter-line ${recording ? 'mic-active' : ''}`}>
      <AutoGrowTextarea
        id={id}
        value={value}
        onChange={onChange}
        onKeyDown={(e) => {
          if (e.key !== 'Enter' || e.shiftKey) return
          e.preventDefault()
          onEnter()
        }}
        onFocus={onFocus}
        placeholder={placeholder}
        className="filter-textarea"
      />
    </div>
  )
}

// ── Ảnh một frame ────────────────────────────────────────────────────────
// loading="lazy" là bắt buộc: lưới có thể tới 100 ảnh, tải hết cùng lúc sẽ
// nghẽn cả backend lẫn trình duyệt. `priority` cho NHỮNG Ô ĐẦU (thấy ngay
// không cần cuộn) — bỏ lazy + fetchPriority="high" để trình duyệt xin ảnh đó
// TRƯỚC hàng chục ảnh phía dưới còn đang lazy, nên phần người dùng nhìn thấy
// ngay có ảnh sớm, còn phần cuộn tới sau vẫn tải nền không chặn gì.
//
// GRID_THUMB_WIDTH (2026-08-21): mọi nơi dùng FrameImage đều là Ô LƯỚI nhỏ
// (kết quả tìm kiếm, ALL KEYFRAMES, chain stage) — ảnh gốc keyframe 1280x720
// nặng gấp nhiều lần ô hiển thị thực tế (~300px), đo thật trên video 388
// keyframe thấy rõ khi tải qua SSH forward băng thông thấp. ZoomView (ảnh
// phóng to) gọi `api.imageUrl` KHÔNG kèm `w` nên vẫn lấy ảnh gốc.
const GRID_THUMB_WIDTH = 480

function FrameImage({
  frame,
  alt,
  priority = false,
  remote = false,
}: {
  frame: FrameRef
  alt: string
  priority?: boolean
  // Frame gốc không phải keyframe (neighbors) đi API_BASE, keyframe đi MEDIA_BASE.
  remote?: boolean
}) {
  const url = remote ? api.frameUrl : api.imageUrl
  return (
    <img
      className="result-image"
      loading={priority ? 'eager' : 'lazy'}
      fetchPriority={priority ? 'high' : 'auto'}
      src={url(frame.video_id, frame.frame_idx, GRID_THUMB_WIDTH)}
      alt={alt}
    />
  )
}

/** Nhãn "đã nộp" trên một pick trong team-strip.
 *
 *  Giỏ KHÔNG còn tự dọn sau khi nộp (2026-09-03) nên pick đã nộp và pick chưa
 *  nộp nằm cạnh nhau, nhìn y hệt — không có nhãn này là nộp trùng. Chỉ là nhãn:
 *  nút 🚀 vẫn bấm được vì DRES nhận nộp lại, và sửa answer rồi nộp lại là ca
 *  thật. */
function SubmittedTag() {
  return (
    <span className="submitted-tag" title="Submitted to DRES">
      <CheckIcon /> sent
    </span>
  )
}

/** Icon + class CSS cho một phán quyết DRES — dùng chung ở mọi nơi tô frame
 *  (lưới kết quả + team-strip). INDETERMINATE/UNDECIDABLE gộp chung "đang chờ"
 *  (giám khảo chưa chấm tay) vì cả hai đều KHÔNG phải đúng/sai cuối cùng. */
const VERDICT_BADGE: Record<Verdict['verdict'], { icon: string; cls: string; label: string }> = {
  CORRECT: { icon: '✅', cls: 'verdict-correct', label: 'CORRECT' },
  WRONG: { icon: '❌', cls: 'verdict-wrong', label: 'WRONG' },
  PARTIALLY_CORRECT: { icon: '◐', cls: 'verdict-partial', label: 'PARTIALLY_CORRECT' },
  INDETERMINATE: { icon: '⏳', cls: 'verdict-pending', label: 'INDETERMINATE' },
  UNDECIDABLE: { icon: '⏳', cls: 'verdict-pending', label: 'UNDECIDABLE' },
}

/** Nút 🔍 phóng to một ảnh — góc TRÁI trên, bên phải dành cho nút chọn. */
function ZoomButton({ onZoom }: { onZoom: () => void }) {
  return (
    <button
      className="zoom-btn"
      onClick={(e) => {
        e.stopPropagation()
        onZoom()
      }}
      aria-label="Zoom in"
      title="View this image full size"
    >
      <SearchIcon />
    </button>
  )
}

/** Nút ⚡ chọn frame này làm đáp án — góc PHẢI trên, nhãn hiện khi hover.
 *  `done` là phản hồi 1,5s sau khi bấm, để biết cú bấm đã ăn. */
function SelectButton({
  onSelect,
  done,
  title,
}: {
  onSelect: () => void
  done?: boolean
  title?: string
}) {
  return (
    <button
      className="select-button quick-submit"
      title={title || 'Select this frame as the answer'}
      onClick={(e) => {
        e.stopPropagation()
        onSelect()
      }}
    >
      {done ? <CheckIcon /> : <BoltIcon />}
    </button>
  )
}

/** Nút 🚀 nộp nhanh — nộp thẳng frame này lên DRES, KHÔNG qua giỏ (đường tắt
 *  cạnh ⚡ Chọn). Q&A cần answer nên bấm chỉ MỞ ô nhập tại chỗ; Enter mới thật
 *  sự gửi. TRAKE nộp thẳng frame lẻ thành `TR-<video>-<frame>` (các giai đoạn
 *  sau để trống, xem `directSubmit`). */
function QuickSubmitButton({
  task,
  onSubmit,
}: {
  task: TaskKind
  onSubmit: (answer?: string) => void
}) {
  const [answering, setAnswering] = useState(false)
  const [answer, setAnswer] = useState('')
  const [done, setDone] = useState(false)

  if (answering) {
    return (
      <input
        autoFocus
        className="quick-submit-answer"
        placeholder="Answer"
        value={answer}
        onClick={(e) => e.stopPropagation()}
        onChange={(e) => setAnswer(e.target.value)}
        onBlur={() => setAnswering(false)}
        onKeyDown={(e) => {
          e.stopPropagation()
          if (e.key === 'Escape') setAnswering(false)
          if (e.key !== 'Enter' || !answer.trim()) return
          onSubmit(answer.trim())
          setAnswering(false)
          setAnswer('')
          setDone(true)
          window.setTimeout(() => setDone(false), 1500)
        }}
      />
    )
  }

  return (
    <button
      type="button"
      className="select-button direct-submit"
      title="Submit this frame to DRES directly, skip the basket"
      onClick={(e) => {
        e.stopPropagation()
        if (task === 'qa') {
          setAnswering(true)
          return
        }
        onSubmit()
        setDone(true)
        window.setTimeout(() => setDone(false), 1500)
      }}
    >
      {done ? <CheckIcon /> : <RocketIcon />}
    </button>
  )
}

/** Ảnh phóng to toàn màn hình. Dùng chung cho lưới kết quả và trang soi frame —
 *  cùng một cách thoát (bấm nền / Esc) ở mọi chỗ. Tự fetch `/frame/info` để
 *  hiện ASR bên cạnh ảnh — nơi hiển thị thì tự lấy dữ liệu, không cần tầng cha
 *  chuyền xuống (ShotViewer từng fetch info hộ mà không dùng tới, xem §8). */
function ZoomView({
  videoId,
  frameIdx,
  remote = false,
  onClose,
  onSelect,
  task,
  onDirectSubmit,
  ocrQuery,
  asrQuery,
  captionQuery,
  onUseAsImageQuery,
}: {
  videoId: string
  frameIdx: number
  remote?: boolean
  onClose: () => void
  onSelect?: () => void
  // task/onDirectSubmit cùng có mặt thì mới hiện nút 🚀 nộp nhanh — ShotViewer
  // mở ZoomView không truyền hai prop này (soi ảnh thuần, không có sẵn ngữ
  // cảnh task để biết Q&A có cần hỏi answer hay không).
  task?: TaskKind
  onDirectSubmit?: (answer?: string) => void
  // Chữ để tô đậm trong OCR/transcript — theo dòng/giai đoạn cụ thể khi mở từ
  // chainCard, hoặc gộp mọi dòng đang nhập khi mở từ ShotViewer (spec §8.1).
  ocrQuery?: string
  asrQuery?: string
  captionQuery?: string
  // Dùng đúng frame đang soi làm ảnh mẫu tìm-bằng-ảnh, ghi vào giai đoạn đang
  // active — mở đường dùng keyframe đang xem trong ShotViewer/team-strip mà
  // không cần kéo-thả tay. Không truyền = không hiện nút (ShotViewer thuần
  // soi ảnh, xem lý do ở task/onDirectSubmit ngay trên).
  onUseAsImageQuery?: () => void
}) {
  // null = đang tải, 'error' = fetch lỗi (thường là 404 — frame không phải
  // keyframe nên không có trong Mongo `frames`), object =
  // đã tải xong. 'error' và transcript rỗng đi chung một nhánh hiển thị.
  const [info, setInfo] = useState<Awaited<ReturnType<typeof api.frameInfo>> | null | 'error'>(null)

  useEffect(() => {
    let alive = true
    setInfo(null)
    api.frameInfo(videoId, frameIdx)
      .then((d) => alive && setInfo(d))
      .catch(() => alive && setInfo('error'))
    return () => {
      alive = false
    }
  }, [videoId, frameIdx])

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [onClose])

  return (
    <div className="zoom-backdrop" onClick={onClose}>
      <figure className="zoom-sheet" onClick={(e) => e.stopPropagation()}>
        <div className="zoom-main">
          <img src={(remote ? api.frameUrl : api.imageUrl)(videoId, frameIdx)} alt={`frame ${frameIdx}`} />
          <div className="zoom-actions">
            {onSelect && (
              <button className="select-button quick-submit" onClick={onSelect}>
                <BoltIcon />
                <b>Select this frame</b>
              </button>
            )}
            {task && onDirectSubmit && <QuickSubmitButton task={task} onSubmit={onDirectSubmit} />}
            {onUseAsImageQuery && (
              <button className="select-button quick-submit" onClick={onUseAsImageQuery}>
                <ImageIcon />
                <b>Use as image query</b>
              </button>
            )}
            <button className="zoom-close" onClick={onClose}>
              Close <kbd>Esc</kbd>
            </button>
          </div>
        </div>
        <aside className="zoom-asr">
          <section className="zoom-text-block">
            <h4>Caption</h4>
            {info === 'error' || (info && !info.caption) ? (
              <em>No caption for this frame</em>
            ) : (
              <p>
                {info
                  ? highlightMatch(
                      info.caption.split(/\n+Từ khóa:/)[0],
                      (captionQuery || '').split(/\s+/).filter((w) => !CAPTION_STOP.has(w.toLowerCase())).join(' '),
                    )
                  : ''}
              </p>
            )}
          </section>
          <section className="zoom-text-block">
            <h4>OCR</h4>
            {info === 'error' || (info && !info.ocr_api && !info.ocr_text) ? (
              <em>No OCR for this moment</em>
            ) : (
              <p>{info ? highlightMatch(info.ocr_text || info.ocr_api, ocrQuery || '') : ''}</p>
            )}
          </section>
          <section className="zoom-text-block">
            <h4>ASR</h4>
            {info === 'error' || (info && !info.transcript) ? (
              <em>No ASR for this moment</em>
            ) : (
              <p>{info ? highlightMatch(info.transcript, asrQuery || '') : ''}</p>
            )}
          </section>
        </aside>
      </figure>
    </div>
  )
}

/** Giữ nguyên vị trí cuộn qua một thay đổi bố cục (bật/tắt video, gom theo
 *  video…).
 *
 *  Đổi bố cục làm trang ngắn lại thì trình duyệt tự kẹp `scrollY` xuống — và
 *  nếu trang ngắn hẳn, kẹp về 0, tức "tự về đầu trang". Ở đây ghi lại vị trí
 *  cuộn liên tục rồi trả lại ngay sau khi DOM đổi, TRƯỚC khi trình duyệt vẽ
 *  (`useLayoutEffect`) nên không thấy nhịp giật nào.
 *
 *  Khác `resultScroll`/`kfScroll`: hai chỗ đó nhớ vị trí của một danh sách để
 *  quay lại SAU KHI đi sang màn khác; hook này giữ chỗ đang đứng trong CÙNG
 *  một danh sách. */
function useKeepScroll(deps: unknown[]) {
  const y = useRef(0)

  useEffect(() => {
    const track = () => {
      y.current = window.scrollY
    }
    window.addEventListener('scroll', track, { passive: true })
    return () => window.removeEventListener('scroll', track)
  }, [])

  useLayoutEffect(() => {
    if (window.scrollY !== y.current) window.scrollTo(0, y.current)
    // Bố cục đổi là do chính deps đổi — không có dep nào khác cần theo dõi.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
}

// ── Trình phát video ─────────────────────────────────────────────────────

const SCREEN_SKIP = 5

/** "Show video": mp4 gốc phát mượt, có tiếng, chiếm trọn vùng soi. Điều khiển
 *  kiểu YouTube trên khung hình: giữa = phát/dừng, 1/3 trái/phải = lùi/tiến
 *  `SCREEN_SKIP` frame, giữ chuột thì lướt liên tục. Mọi lần tua đặt
 *  currentTime vào GIỮA frame (+0,5/fps) để `floor` không rơi sang frame kề —
 *  frame chốt luôn là `floor(currentTime·fps)`. */
function VideoPlayer({
  frame,
  startIdx,
  fps,
  onPick,
  task,
  onQuickSubmit,
}: {
  frame: FrameRef
  startIdx: number
  fps: number
  onPick: (frameIdx: number) => void
  task?: TaskKind
  onQuickSubmit?: (f: FrameRef, answer?: string) => void
}) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const rate = fps || 25
  const [cur, setCur] = useState(startIdx)
  const [duration, setDuration] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [picked, setPicked] = useState(false)
  const [skipDir, setSkipDir] = useState(0)

  const currentFrame = () => Math.floor((videoRef.current?.currentTime ?? 0) * rate + 1e-6)

  const seekTo = (idx: number) => {
    const v = videoRef.current
    if (!v) return
    const last = duration ? Math.floor(duration * rate) - 1 : idx
    const f = Math.max(0, Math.min(last, idx))
    v.currentTime = (f + 0.5) / rate
    setCur(f)
  }

  useEffect(() => seekTo(startIdx), [startIdx])
  useEffect(() => {
    const v = videoRef.current
    if (!v) return
    v.src = api.videoUrl(frame.video_id)
    v.addEventListener('loadedmetadata', () => (v.currentTime = (startIdx + 0.5) / rate), { once: true })
    v.play().catch(() => {})
  }, [frame.video_id])
  useEffect(() => {
    if (videoRef.current) videoRef.current.playbackRate = speed
  }, [speed])
  useEffect(() => {
    if (!playing) return
    let raf = 0
    const tick = () => {
      setCur(currentFrame())
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing])

  const toggle = () => {
    const v = videoRef.current
    if (v) v.paused ? v.play().catch(() => {}) : v.pause()
  }
  const skip = (dir: number) => {
    videoRef.current?.pause()
    seekTo(currentFrame() + dir * SCREEN_SKIP)
  }
  const freeze = () => {
    videoRef.current?.pause()
    const f = currentFrame()
    setCur(f)
    return f
  }

  const holdTimers = useRef<number[]>([])
  const stopHold = () => {
    setSkipDir(0)
    holdTimers.current.forEach((t) => window.clearTimeout(t))
    holdTimers.current = []
  }
  useEffect(() => stopHold, [])

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === 'INPUT') return
      if (e.key === 'ArrowLeft') skip(-1)
      else if (e.key === 'ArrowRight') skip(1)
      else if (e.key === ' ') toggle()
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })

  return (
    <div className="video-player">
      <div
        className="video-player-screen"
        onPointerDown={(e) => {
          const box = e.currentTarget.getBoundingClientRect()
          const x = (e.clientX - box.left) / box.width
          if (x > 1 / 3 && x < 2 / 3) return toggle()
          const dir = x <= 1 / 3 ? -1 : 1
          stopHold()
          skip(dir)
          setSkipDir(dir)
          holdTimers.current.push(
            window.setTimeout(() => {
              const step = () => {
                skip(dir)
                holdTimers.current.push(window.setTimeout(step, 120))
              }
              step()
            }, 400),
          )
        }}
        onPointerUp={stopHold}
        onPointerLeave={stopHold}
        title={`Click: play/pause · left/right third: back/forward ${SCREEN_SKIP} frames · hold to scrub`}
      >
        <video
          ref={videoRef}
          poster={api.frameUrl(frame.video_id, startIdx, GRID_THUMB_WIDTH)}
          preload="auto"
          onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
          onPlay={() => setPlaying(true)}
          onPause={() => {
            setPlaying(false)
            setCur(currentFrame())
          }}
          onSeeked={() => setCur(currentFrame())}
          onEnded={() => setPlaying(false)}
        />
        <span className={`frame-player-zone left ${skipDir < 0 ? 'on' : ''}`}>⏪ {SCREEN_SKIP}</span>
        <span className={`frame-player-zone right ${skipDir > 0 ? 'on' : ''}`}>{SCREEN_SKIP} ⏩</span>
      </div>
      <input
        type="range"
        min={0}
        max={Math.max(0, Math.floor(duration * rate) - 1)}
        value={cur}
        onChange={(e) => seekTo(+e.target.value)}
        aria-label="Seek"
      />
      <div className="frame-player-controls">
        <button className="view-shot" onClick={toggle} title="Play/pause (Space)">
          {playing ? '⏸' : '▶'}
        </button>
        <select value={speed} onChange={(e) => setSpeed(+e.target.value)} title="Playback speed">
          {[0.25, 0.5, 1, 1.5, 2].map((s) => (
            <option key={s} value={s}>
              {s}×
            </option>
          ))}
        </select>
        <small>
          {frame.video_id} · {frameToTime(Math.floor(duration * rate), rate)}
        </small>
        <span className="frame-player-actions">
          <span className="frame-player-hud">
            {frameToTime(cur, rate)} · frame {cur}
          </span>
          <SelectButton
            done={picked}
            title="Add the frame currently shown to the basket"
            onSelect={() => {
              onPick(freeze())
              setPicked(true)
              window.setTimeout(() => setPicked(false), 1500)
            }}
          />
          {task && onQuickSubmit && (
            <QuickSubmitButton task={task} onSubmit={(answer) => onQuickSubmit({ ...frame, frame_idx: freeze() }, answer)} />
          )}
        </span>
      </div>
    </div>
  )
}

// ── Trang soi frame ──────────────────────────────────────────────────────

function ShotViewer({
  frame,
  onClose,
  onSubmitFrame,
  task,
  onQuickSubmit,
  ocrQuery,
  asrQuery,
  captionQuery,
  dragProps,
}: {
  frame: FrameRef
  onClose: () => void
  onSubmitFrame: (f: FrameRef) => void
  // Nộp nhanh áp dụng cho MỌI bước có hiện ảnh (2026-08-20, theo yêu cầu người
  // dùng), kể cả hai mức soi ở đây — độc lập với `onSubmitFrame` (bước đó có
  // thể đang sửa một mắt xích/giai đoạn trong giỏ, ⚡ vẫn phải giữ đúng nghĩa
  // đó; 🚀 luôn nộp thẳng DRES bất kể `editing` đang trỏ vào đâu).
  task?: TaskKind
  onQuickSubmit?: (f: FrameRef, answer?: string) => void
  // OCR/ASR gộp của mọi dòng đang có trong ô nhập — ShotViewer là nơi duyệt tự
  // do quanh video, đã rời khỏi ngữ cảnh một giai đoạn cụ thể (spec §8.1).
  ocrQuery?: string
  asrQuery?: string
  captionQuery?: string
  // Kéo-thả tìm bằng ảnh: `App` giữ state `draggingFrame` (để bật ô thả nổi ở
  // trang này, xem `.image-drop-fallback`) nên hàm dựng props kéo phải đến từ
  // NGOÀI — ShotViewer là component riêng, không có closure của App.
  dragProps?: (f: FrameRef) => React.HTMLAttributes<HTMLElement>
}) {
  // Hai mức soi: 'keyframes' là tổng quan MỌI keyframe của cả video — LUÔN mở
  // ở mức này trước, dù bấm từ kết quả tìm kiếm, từ một mắt xích trong chain
  // hay từ "sửa giai đoạn" trong giỏ (2026-08-12, theo yêu cầu người dùng —
  // trước đó hai trường hợp sau nhảy thẳng "neighbors", gây khó định vị vì
  // mất mốc tổng quan). Bấm vào một keyframe mới chuyển sang 'neighbors' —
  // nhích từng frame gốc quanh ĐÚNG keyframe đó để chốt chính xác frame_idx.
  const [view, setView] = useState<'keyframes' | 'neighbors'>('keyframes')
  const [keyframes, setKeyframes] = useState<{ frame_idx: number; time_s: number }[]>([])
  const [kfFocused, setKfFocused] = useState(0)
  // Tâm của mức 'neighbors' — đổi mỗi lần bấm sang keyframe khác, không cố
  // định theo frame lúc mở ShotViewer như trước.
  const [center, setCenter] = useState(frame.frame_idx)

  const [neighbors, setNeighbors] = useState<{ frame_idx: number; time_s: number }[]>([])
  const [totalFrames, setTotalFrames] = useState<number | null>(null)
  const [fps, setFps] = useState(25)
  const [focused, setFocused] = useState(0)
  const [step, setStep] = useState(5)
  // Số frame tải VỀ SAU/TRƯỚC center, tính bằng "số ảnh" chứ không phải đơn vị
  // frame_idx — hai nút "Tải thêm 100" (trước/sau) chỉ nới đúng một trong hai.
  const [afterCount, setAfterCount] = useState(100)
  const [beforeCount, setBeforeCount] = useState(NEIGHBORS_BEFORE_COUNT)
  const [sent, setSent] = useState<number[]>([])
  // frame_idx đang phóng to, null = không phóng.
  const [zoomed, setZoomed] = useState<number | null>(null)
  // Video KHÔNG tự hiện cùng keyframe nữa (2026-08-11): mở một keyframe là để
  // nhìn ảnh, còn tải/giải mã mp4 là việc nặng chỉ nên trả giá khi thật sự cần.
  // Bấm "🎬 Xem video" mới gắn thẻ <video> vào cây DOM.
  const [showVideo, setShowVideo] = useState(false)
  // Vị trí cuộn của lưới keyframe, giữ qua lượt đi xuống mức 'neighbors' rồi
  // quay lại — đổi `view` là unmount cả lưới, trình duyệt tự đưa về đầu trang.
  const kfScroll = useRef(0)
  // Tổng quan keyframe cả video — tải một lần, KHÔNG phụ thuộc center/step.
  // Ảnh keyframe đọc thẳng từ đĩa (xem routers/inspect.py::keyframes) nên nhẹ
  // hơn nhiều so với /neighbors (có thể phải decode mp4).
  useEffect(() => {
    let alive = true
    api.keyframes(frame.video_id).then((d) => {
      if (!alive) return
      setKeyframes(d.frames)
      setFps(d.fps)
      if (!d.frames.length) return
      // Neo vào keyframe gần frame ban đầu nhất để biết mình đang ở đâu.
      let nearest = 0
      for (let i = 1; i < d.frames.length; i++) {
        if (Math.abs(d.frames[i].frame_idx - frame.frame_idx) < Math.abs(d.frames[nearest].frame_idx - frame.frame_idx))
          nearest = i
      }
      setKfFocused(nearest)
    })
    return () => {
      alive = false
    }
  }, [frame.video_id, frame.frame_idx])

  const enterNeighbors = useCallback((centerIdx: number) => {
    kfScroll.current = window.scrollY
    // Dọn lưới cũ trước khi đổi mức: giữ lại thì mức 'neighbors' hiện frame của
    // keyframe TRƯỚC trong lúc chờ fetch, rồi tráo nội dung dưới chân người dùng.
    setNeighbors([])
    setAfterCount(100)
    setBeforeCount(NEIGHBORS_BEFORE_COUNT)
    setCenter(centerIdx)
    setView('neighbors')
  }, [])

  // Về lại mức keyframe thì trả đúng chỗ đang đứng, không nhảy lên đầu danh sách.
  useLayoutEffect(() => {
    if (view === 'keyframes') window.scrollTo(0, kfScroll.current)
  }, [view])

  // Bật video ẩn lưới (`.video-only`) nên trang ngắn lại và trình duyệt kẹp
  // scrollY về 0. Chụp vị trí ĐỒNG BỘ lúc bấm Show video rồi trả lại khi Hide.
  // Không dùng useKeepScroll: lúc lưới bị ẩn, listener của nó sẽ ghi chính số 0
  // đó đè lên vị trí cần giữ.
  const gridScrollBeforeVideoRef = useRef<number | null>(null)
  useLayoutEffect(() => {
    if (!showVideo && gridScrollBeforeVideoRef.current != null) {
      window.scrollTo(0, gridScrollBeforeVideoRef.current)
      gridScrollBeforeVideoRef.current = null
    }
  }, [showVideo])

  // "Tải thêm" chỉ nới `afterCount`/`beforeCount`, không đổi center/step —
  // giữ đúng frame đang focus thay vì giật ngược về giữa lưới mỗi lần bấm.
  const preserveFocusRef = useRef<number | null>(null)
  // true khi lượt đổi `neighbors` sắp tới là do "Load more" chứ không phải
  // đổi center/step — effect [neighbors] bên dưới đọc cờ này để KHÔNG ép
  // scrollIntoView('center'): người dùng có thể đang cuộn tay xuống cuối lưới
  // để bấm nút mà chưa click chọn frame nào ở đó, `focused` lúc này vẫn là
  // frame gốc lúc mở ShotViewer — recenter mạnh sẽ kéo màn hình giật ngược về
  // đúng frame đó, đọc nhầm thành "bấm Load lại quay về frame gốc".
  const skipRecenterRef = useRef(false)
  // "Load more" PHÍA TRƯỚC chèn ảnh vào ĐẦU mảng — mọi thứ đang hiện trên màn
  // hình bị đẩy xuống đúng bằng chiều cao phần mới chèn, dù `scrollIntoView`
  // vẫn tìm đúng DOM (React reconcile theo key=frame_idx nên node không mất
  // danh tính). Bù trực tiếp bằng độ chênh scrollHeight trước/sau — không phụ
  // thuộc DOM id/index nào cả nên chắc chắn giữ nguyên pixel người dùng đang
  // nhìn, không như `scrollIntoView` vốn chỉ đưa MỘT phần tử vào tầm nhìn chứ
  // không cam kết giữ nguyên vị trí tương đối của cả trang.
  const prependHeightRef = useRef<number | null>(null)
  // "Load more" (cả hai chiều) cũng đổi `focused` (giữ đúng frame đang xem) —
  // effect [focused] ngay dưới đây tồn tại RIÊNG cho điều hướng bàn phím
  // (mũi tên đổi focus thì cuộn frame đó vào tầm nhìn), nhưng nó không phân
  // biệt được nguồn gốc của việc đổi `focused` nên vẫn chạy cho cả "Load
  // more" — chạy SAU effect [neighbors] ở trên (cùng commit, nhưng effect
  // thường luôn chạy sau layout effect) nên nó ĐÈ MẤT phần bù cuộn vừa tính
  // đúng ở đó. Cờ riêng, KHÔNG dùng chung skipRecenterRef (cờ đó đã bị effect
  // [neighbors] tự reset trong CÙNG commit, tới lượt effect này thì luôn đọc
  // thấy false).
  const suppressFocusScrollRef = useRef(false)

  useEffect(() => {
    if (view !== 'neighbors') return
    let alive = true
    // before mặc định 12 frame quanh tâm để giữ ngữ cảnh "trước đó", nới thêm
    // được qua nút "Tải thêm 100 frame trước"; after tăng dần theo afterCount
    // (nút "Tải thêm 100") — khoảng đúng của đề thường ở PHÍA SAU candidate
    // nên mặc định vẫn lệch hẳn về hướng đó, before chỉ nới khi cần tra ngược.
    api
      .neighbors(frame.video_id, center, beforeCount * step, afterCount * step, step)
      .then((d) => {
        if (!alive) return
        setNeighbors(d.frames)
        setTotalFrames(d.total_frames)
        setFps(d.fps)
        const keepIdx = preserveFocusRef.current
        preserveFocusRef.current = null
        const found = keepIdx != null ? d.frames.findIndex((x) => x.frame_idx === keepIdx) : -1
        setFocused(found >= 0 ? found : Math.max(0, d.frames.findIndex((x) => x.frame_idx >= center)))
      })
    return () => {
      alive = false
    }
  }, [frame.video_id, center, step, beforeCount, afterCount, view])

  const reachedVideoEnd =
    totalFrames != null && neighbors.length > 0 && neighbors[neighbors.length - 1].frame_idx >= totalFrames - 1
  const reachedVideoStart = neighbors.length > 0 && neighbors[0].frame_idx <= 0

  const loadMore = useCallback(() => {
    preserveFocusRef.current = neighbors[focused]?.frame_idx ?? null
    skipRecenterRef.current = true
    suppressFocusScrollRef.current = true
    setAfterCount((c) => c + NEIGHBORS_AFTER_STEP)
  }, [neighbors, focused])

  const loadMoreBefore = useCallback(() => {
    preserveFocusRef.current = neighbors[focused]?.frame_idx ?? null
    skipRecenterRef.current = true
    suppressFocusScrollRef.current = true
    prependHeightRef.current = document.documentElement.scrollHeight
    setBeforeCount((c) => c + NEIGHBORS_AFTER_STEP)
  }, [neighbors, focused])

  /** Chốt một frame bất kỳ (không cần nó nằm trong lưới `neighbors`) — dùng cho
   *  nút Chọn ở cả hai mức soi và trong ảnh phóng to. */
  const pick = useCallback(
    (frameIdx: number) => {
      onSubmitFrame({ ...frame, frame_idx: frameIdx })
      setSent((s) => [...s, frameIdx])
      window.setTimeout(() => setSent((s) => s.filter((x) => x !== frameIdx)), 1500)
    },
    [frame, onSubmitFrame],
  )

  const submit = useCallback(
    (idx: number) => {
      const n = neighbors[idx]
      if (n) pick(n.frame_idx)
    },
    [neighbors, pick],
  )

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const cols = window.innerWidth >= 1800 ? 6 : window.innerWidth >= 1180 ? 5 : 4
      // Đang phóng to thì Esc chỉ đóng ảnh phóng, rồi tới đóng video. Ở mức 'neighbors' thì Esc lùi
      // về mức 'keyframes' trước, bấm Esc lần nữa (hoặc Quay lại) mới thoát hẳn.
      if (e.key === 'Escape') {
        if (zoomed !== null) setZoomed(null)
        else if (showVideo) setShowVideo(false)
        else if (view === 'neighbors') setView('keyframes')
        else onClose()
        e.preventDefault()
        return
      }
      // Video đang mở thì phím mũi tên/Space/Enter thuộc về trình phát.
      if (showVideo) return
      if (zoomed !== null && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
        const list = view === 'keyframes' ? keyframes : neighbors
        const j = list.findIndex((f) => f.frame_idx === zoomed) + (e.key === 'ArrowLeft' ? -1 : 1)
        if (list[j]) {
          setZoomed(list[j].frame_idx)
          ;(view === 'keyframes' ? setKfFocused : setFocused)(j)
        }
        e.preventDefault()
        return
      }
      if (view === 'keyframes') {
        if (e.key === 'ArrowLeft') setKfFocused((x) => Math.max(0, x - 1))
        else if (e.key === 'ArrowRight') setKfFocused((x) => Math.min(keyframes.length - 1, x + 1))
        else if (e.key === 'ArrowUp') setKfFocused((x) => Math.max(0, x - cols))
        else if (e.key === 'ArrowDown') setKfFocused((x) => Math.min(keyframes.length - 1, x + cols))
        else if (e.key === 'Enter') {
          const k = keyframes[kfFocused]
          if (k) enterNeighbors(k.frame_idx)
        } else return
      } else {
        if (e.key === 'ArrowLeft') setFocused((x) => Math.max(0, x - 1))
        else if (e.key === 'ArrowRight') setFocused((x) => Math.min(neighbors.length - 1, x + 1))
        else if (e.key === 'ArrowUp') setFocused((x) => Math.max(0, x - cols))
        else if (e.key === 'ArrowDown') setFocused((x) => Math.min(neighbors.length - 1, x + cols))
        else if (e.key === 'Enter') submit(focused)
        else return
      }
      e.preventDefault()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [view, focused, neighbors.length, kfFocused, keyframes, enterNeighbors, onClose, submit, zoomed, showVideo])

  // Lưới neighbors vừa nạp xong -> đưa frame tâm ra GIỮA màn hình.
  //
  // Phải là một effect riêng theo `neighbors`, KHÔNG gộp vào effect [focused]
  // bên dưới: window/step cố định nên tâm gần như luôn rơi đúng index 12
  // (neighbor_indices neo bước nhảy vào chính center), tức từ lần vào thứ hai
  // trở đi `setFocused` nhận đúng giá trị cũ, React bail-out và effect [focused]
  // không chạy lại. Người dùng bị bỏ lại ở vị trí cuộn thừa hưởng từ lưới
  // keyframe — lúc trên lúc dưới tuỳ lúc đó đang cuộn tới đâu.
  useLayoutEffect(() => {
    if (!neighbors.length) return
    if (prependHeightRef.current != null) {
      // "Load more" PHÍA TRƯỚC: bù đúng độ chênh chiều cao trang do phần mới
      // chèn vào đầu gây ra, giữ nguyên pixel người dùng đang nhìn — xem lý do
      // ở khai báo `prependHeightRef`.
      const delta = document.documentElement.scrollHeight - prependHeightRef.current
      prependHeightRef.current = null
      skipRecenterRef.current = false
      window.scrollBy(0, delta)
      return
    }
    if (skipRecenterRef.current) {
      // "Load more" PHÍA SAU: KHÔNG cuộn gì cả — nội dung phía trên vị trí
      // đang xem không đổi nên trang tự đứng yên. `scrollIntoView` (kể cả
      // 'nearest') vẫn SAI ở đây: nếu frame đang chọn (viền xanh) nằm ngoài
      // tầm nhìn hiện tại (rất thường gặp — người dùng cuộn xa xuống nút mà
      // chưa đổi frame chọn), nó vẫn kéo màn hình về phía frame đó, đúng bug
      // đã bị bắt ("thanh cuộn tụt lại chỗ frame viền xanh mỗi lần Load
      // more"). Không gọi gì hết mới là "giữ nguyên chỗ đang xem" thật sự.
      skipRecenterRef.current = false
      return
    }
    document.getElementById(`shot-frame-${focused}`)?.scrollIntoView({ block: 'center' })
    // Chỉ chạy khi lưới đổi; `focused` đổi do bàn phím thì effect dưới lo.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [neighbors])

  useEffect(() => {
    if (suppressFocusScrollRef.current) {
      // `focused` vừa đổi do "Load more", không phải bàn phím — effect
      // [neighbors] ở trên đã xử lý cuộn (hoặc cố ý không cuộn) cho trường
      // hợp này rồi, đừng cuộn thêm lần nữa ở đây.
      suppressFocusScrollRef.current = false
      return
    }
    document.getElementById(`shot-frame-${focused}`)?.scrollIntoView({ block: 'nearest' })
  }, [focused])

  useEffect(() => {
    document.getElementById(`kf-frame-${kfFocused}`)?.scrollIntoView({ block: 'nearest' })
  }, [kfFocused])

  // Nút 🎬: video là thứ phải tự bấm mới hiện, ở CẢ hai mức soi. Nó phát tiếp
  // từ frame đang xem nên bấm xong là đúng khoảnh khắc, không phải tự dò.
  const videoToggle = (
    <button
      className={`video-toggle-btn ${showVideo ? 'view-shot' : ''}`}
      onClick={() => {
        if (!showVideo) gridScrollBeforeVideoRef.current = window.scrollY
        setShowVideo((v) => !v)
      }}
      title="Play through the frames in this grid"
    >
      <FilmIcon /> {showVideo ? 'Hide video' : 'Show video'}
    </button>
  )

  const currentIdx = (view === 'neighbors' ? neighbors[focused]?.frame_idx : keyframes[kfFocused]?.frame_idx) ?? center
  const videoPlayer = showVideo && (
    <VideoPlayer
      frame={frame}
      startIdx={currentIdx}
      fps={fps}
      onPick={pick}
      task={task}
      onQuickSubmit={onQuickSubmit}
    />
  )

  return (
    <>
      {view === 'keyframes' ? (
        <section className="shot-page">
          <header className="shot-page-head">
            <button className="back-results" onClick={onClose}>
              Back
            </button>
            <div className="shot-heading">
              <small>ALL KEYFRAMES</small>
              <div>
                <h2>{frame.video_id}</h2>
                <p>{keyframes.length} keyframe</p>
              </div>
            </div>
            <div className="shot-head-actions">{videoToggle}</div>
          </header>

          <div className={`shot-body no-video ${showVideo ? 'video-only' : ''}`}>
            {videoPlayer}
            <div className="result-grid shot-result-grid">
              {keyframes.map((k, index) => {
                const picked = sent.includes(k.frame_idx)
                return (
                  <article
                    id={`kf-frame-${index}`}
                    key={k.frame_idx}
                    className={`result-card shot-frame ${kfFocused === index ? 'focused' : ''} ${
                      picked ? 'submitted' : ''
                    }`}
                    tabIndex={0}
                    onClick={() => {
                      setKfFocused(index)
                      enterNeighbors(k.frame_idx)
                    }}
                    title="Click to browse source frames around this keyframe"
                    {...(dragProps ? dragProps({ ...frame, frame_idx: k.frame_idx }) : {})}
                  >
                    <ZoomButton onZoom={() => setZoomed(k.frame_idx)} />
                    <FrameImage frame={{ ...frame, frame_idx: k.frame_idx }} alt={`keyframe ${k.frame_idx}`} />
                    <div className="card-meta">
                      <b>{k.frame_idx}</b>
                      <span>{secToTime(k.time_s)}</span>
                    </div>
                    {/* Chốt thẳng keyframe này, khỏi phải xuống mức neighbors —
                        đúng keyframe đã là đáp án thì không cần nhích thêm. */}
                    <div className="card-actions">
                      <SelectButton onSelect={() => pick(k.frame_idx)} done={picked} />
                      {task && onQuickSubmit && (
                        <QuickSubmitButton
                          task={task}
                          onSubmit={(answer) => onQuickSubmit({ ...frame, frame_idx: k.frame_idx }, answer)}
                        />
                      )}
                    </div>
                  </article>
                )
              })}
            </div>
          </div>
        </section>
      ) : (
        <section className="shot-page">
          <header className="shot-page-head">
            <button className="back-results" onClick={() => setView('keyframes')}>
              Back
            </button>
            <div className="shot-heading">
              <small>SOURCE FRAMES AROUND KEYFRAME</small>
              <div>
                <h2>
                  {frame.video_id} · frame {center}
                </h2>
              </div>
            </div>
            <div className="shot-head-actions">
              {[1, 5, 10, 30].map((s) => (
                <button key={s} className={step === s ? 'view-shot' : ''} onClick={() => setStep(s)}>
                  step {s}
                </button>
              ))}
              {videoToggle}
            </div>
          </header>

          <div className={`shot-body no-video ${showVideo ? 'video-only' : ''}`}>
            {videoPlayer}

            <div className="shot-result-col">
            {!reachedVideoStart && (
              <button className="load-more-frames" onClick={loadMoreBefore}>
                Load {NEIGHBORS_AFTER_STEP} more frames before
              </button>
            )}
            <div className="result-grid shot-result-grid">
              {neighbors.map((n, index) => {
                const submitted = sent.includes(n.frame_idx)
                return (
                  <article
                    id={`shot-frame-${index}`}
                    key={n.frame_idx}
                    className={`result-card shot-frame ${focused === index ? 'focused' : ''} ${
                      submitted ? 'submitted' : ''
                    }`}
                    tabIndex={0}
                    onClick={() => setFocused(index)}
                    title="Click to select this frame"
                    {...(dragProps ? dragProps({ ...frame, frame_idx: n.frame_idx }) : {})}
                  >
                    <ZoomButton onZoom={() => setZoomed(n.frame_idx)} />
                    <FrameImage
                      frame={{ ...frame, frame_idx: n.frame_idx }}
                      alt={`frame ${n.frame_idx}`}
                      remote
                    />
                    <div className="card-meta">
                      <b>{n.frame_idx}</b>
                      <span>{secToTime(n.time_s)}</span>
                    </div>
                    <div className="card-actions">
                      <SelectButton onSelect={() => submit(index)} done={submitted} />
                      {task && onQuickSubmit && (
                        <QuickSubmitButton
                          task={task}
                          onSubmit={(answer) => onQuickSubmit({ ...frame, frame_idx: n.frame_idx }, answer)}
                        />
                      )}
                    </div>
                  </article>
                )
              })}
            </div>
            {!reachedVideoEnd && (
              <button className="load-more-frames" onClick={loadMore}>
                Load {NEIGHBORS_AFTER_STEP} more frames
              </button>
            )}
            </div>
          </div>
        </section>
      )}

      {zoomed !== null && (
        <ZoomView
          videoId={frame.video_id}
          frameIdx={zoomed}
          remote={view === 'neighbors'}
          onClose={() => setZoomed(null)}
          onSelect={() => pick(zoomed)}
          ocrQuery={ocrQuery}
          asrQuery={asrQuery}
          captionQuery={captionQuery}
        />
      )}
    </>
  )
}

function usePrewarmHover() {
  const timerRef = useRef<number | null>(null)

  const handleMouseEnter = useCallback((frame: FrameRef) => {
    if (timerRef.current) clearTimeout(timerRef.current)
    timerRef.current = window.setTimeout(() => {
      // Mặc định của api.neighbors() khớp đúng lượt tải đầu tiên khi mở
      // ShotViewer (before=12 frame, after=100 frame, step=10) — pre-warm y hệt
      // cái sắp được xin thật.
      api.neighbors(frame.video_id, frame.frame_idx).catch(() => {})
    }, 150)
  }, [])

  const handleMouseLeave = useCallback(() => {
    if (timerRef.current) {
      clearTimeout(timerRef.current)
      timerRef.current = null
    }
  }, [])

  return { handleMouseEnter, handleMouseLeave }
}

// ── App ──────────────────────────────────────────────────────────────────

export default function App() {
  const { handleMouseEnter, handleMouseLeave } = usePrewarmHover()
  const [task, setTask] = useState<TaskKind>('kis')
  const [user, setUser] = useState(loadUser)
  useEffect(() => saveUser(user), [user])
  // Khoá giỏ = tên người dùng, không hơn. Trước 2026-08-13 còn ghép thêm một ô
  // "Query ID" gõ tay, bỏ vì DRES không nhận id câu hỏi nào cả (xem
  // submission/dres.py) — nó tự biết task nào đang mở, nên ô đó chỉ tách giỏ
  // chứ không ảnh hưởng gì tới việc nộp.
  const basketKey = user

  // Một dòng là tìm thường (không nhãn); nhiều dòng là chuỗi theo thứ tự
  // (mỗi dòng một "Giai đoạn").
  const [rows, setRows] = useState<Row[]>([emptyRow()])
  const patchRow = (i: number, p: Partial<Row>) =>
    setRows((cur) => cur.map((r, j) => (j === i ? { ...r, ...p } : r)))
  /** Sửa MỘT ô câu (Query hoặc gợi ý) của một giai đoạn. */
  const patchLine = (i: number, j: number, p: Partial<QueryLine>) =>
    setRows((cur) =>
      cur.map((r, ri) =>
        ri === i ? { ...r, lines: r.lines.map((l, li) => (li === j ? { ...l, ...p } : l)) } : r,
      ),
    )

  /** Thêm một ảnh mẫu vào giai đoạn `i` — dedupe theo video_id:frame_idx
   *  (thả cùng một frame hai lần không nhân đôi vế, giống `add_chain`/
   *  `add_item` ở backend). Nối đuôi chứ không thay: kéo tiếp ảnh khác vào
   *  cùng giai đoạn là thêm một vế nữa, không mất ảnh cũ. */
  const addImageRefToRow = (i: number, f: ImageQueryRef) =>
    setRows((cur) =>
      cur.map((r, ri) => {
        if (ri !== i) return r
        if (r.imageRefs.some((x) => x.video_id === f.video_id && x.frame_idx === f.frame_idx)) {
          return r
        }
        return { ...r, imageRefs: [...r.imageRefs, f] }
      }),
    )

  const removeImageRefFromRow = (i: number, fi: number) =>
    setRows((cur) =>
      cur.map((r, ri) => (ri === i ? { ...r, imageRefs: r.imageRefs.filter((_, j) => j !== fi) } : r)),
    )

  /** Kéo-thả ảnh mẫu vào một giai đoạn: nguồn kéo là bất kỳ thumbnail nào
   *  (lưới kết quả, team-strip) — gắn `application/x-frame` (JSON của
   *  FrameRef) lên `dataTransfer`, đích thả đọc lại ở `.query-row`.
   *  `draggingFrame` chỉ dùng để BẬT viền gợi ý trên các giai đoạn TRONG LÚC
   *  đang kéo — không có khung "kéo vào đây" tĩnh nào cả (theo yêu cầu người
   *  dùng), viền chỉ nổi lên khi có thao tác kéo thật đang diễn ra. */
  const [draggingFrame, setDraggingFrame] = useState(false)
  const [dragOverRow, setDragOverRow] = useState<number | null>(null)
  const frameDragProps = (f: ImageQueryRef) => ({
    draggable: true,
    onDragStart: (e: React.DragEvent) => {
      e.dataTransfer.setData('application/x-frame', JSON.stringify(f))
      e.dataTransfer.effectAllowed = 'copy'
      setDraggingFrame(true)
    },
    onDragEnd: () => {
      setDraggingFrame(false)
      setDragOverRow(null)
    },
  })

  /** Ô loại trừ (intro/logo lặp giữa nhiều video) áp cho MỌI lượt tìm và mọi
   *  giai đoạn, không thuộc về giai đoạn nào — nên giữ qua F5. */
  const [excludeRefs, setExcludeRefs] = useState<ImageQueryRef[]>(() => {
    try {
      return JSON.parse(localStorage.getItem('excludeRefs') || '[]')
    } catch {
      return []
    }
  })
  const [exclusions, setExclusions] = useState<Record<string, Exclusion>>({})
  const [excludePreview, setExcludePreview] = useState<string | null>(null)
  const [dragOverExclude, setDragOverExclude] = useState(false)

  const [chains, setChains] = useState<Chain[]>([])
  const [asrSelection, setAsrSelection] = useState<AsrMode | 'all'>('current')
  const [responseMode, setResponseMode] = useState<AsrMode | 'all'>('current')
  const [comparison, setComparison] = useState<CompareResponse | null>(null)
  const [comparisonTranscripts, setComparisonTranscripts] = useState<Record<string, string>>({})
  const requestGeneration = useRef(0)
  const pendingMode = useRef<AsrMode | 'all'>('current')
  const columnRanges = comparison ? comparisonRanges(Object.fromEntries(ASR_MODES.map(mode => [mode, comparison.results[mode].chains.length])) as Record<AsrMode, number>) : []
  const comparisonRankCount = Math.max(1, ...columnRanges.map(range => range.end - range.start))
  // {câu đã gửi: bản dịch backend đã trộn vào} của lượt tìm gần nhất — hiện
  // dưới đúng ô đó để người dùng biết SigLIP đang thấy gì.
  const [translations, setTranslations] = useState<Record<string, string>>({})
  const [noteOpen, setNoteOpen] = useState(false)
  const [note, setNote] = useState('')
  const noteSave = useRef<number | undefined>(undefined)
  useEffect(() => {
    if (!noteOpen) return
    const pull = () => {
      if (document.activeElement?.id !== 'team-note') api.note().then((d) => setNote(d.text)).catch(() => {})
    }
    pull()
    const t = window.setInterval(pull, 2000)
    return () => window.clearInterval(t)
  }, [noteOpen])
  const [autoTranslate, setAutoTranslate] = useState(() => {
    try {
      return localStorage.getItem('autoTranslate') !== '0'
    } catch {
      return true
    }
  })
  useEffect(() => {
    try {
      localStorage.setItem('autoTranslate', autoTranslate ? '1' : '0')
    } catch {
      /* private mode: chỉ mất phần nhớ lựa chọn */
    }
  }, [autoTranslate])
  // 1 giai đoạn: nhóm các chain 1-frame theo video, mỗi video một dòng cuộn
  // ngang. >=2 giai đoạn: ma trận, hàng = giai đoạn, cột = một chuỗi ứng viên
  // của video đó.
  const [groupByVideo, setGroupByVideo] = useState(false)
  // Bước 1 của xoá-giỏ-cả-team: true = đang chờ bấm lần 2 để xác nhận.
  const [confirmClearTeam, setConfirmClearTeam] = useState(false)
  // "Gom theo video" đổi hẳn cách bày kết quả (lưới ô vuông <-> các dòng cuộn
  // ngang) nên chiều cao trang đổi theo. Giữ nguyên chỗ đang xem.
  useKeepScroll([groupByVideo])
  // Giai đoạn đang sửa tay khi ShotViewer đang mở: 'chain' sửa một mắt xích
  // trong bản xem trước (chưa vào giỏ), 'basket-stage' sửa trực tiếp giai đoạn
  // đã có trong giỏ của `owner` (có thể là đồng đội, không chỉ chính mình).
  const [editing, setEditing] = useState<
    | { kind: 'chain'; chain: number; stage: number }
    | { kind: 'basket-stage'; owner: string; chainIdx: number; stage: number }
    | null
  >(null)
  const [total, setTotal] = useState(0)
  // "Load 100 more" (2026-09-15) — chỉ để DUYỆT tìm ảnh đúng khi nó rớt ngoài
  // top 100, không liên quan điểm số (điểm chỉ tính R@1..R@100, xem
  // backend `MAX_ANSWERS`). Backend đã xếp hạng sẵn tới `top_k`, xin thêm
  // không tốn thêm tính toán — chỉ trả nhiều hơn (`MAX_ANSWERS_BROWSE`).
  const [resultLimit, setResultLimit] = useState(100)
  // Submission identity follows the payload, independent of result requests/ranks.
  const pendingSubmissions = useRef(new PendingSubmissions())
  const [chainSubmitting, setChainSubmitting] = useState<Set<string>>(new Set())
  const submissionKey = (chain: Chain) => JSON.stringify([basketKey, trakeMaxSlots, chain.video_id, chain.frames.map(f => f.frame_idx)])

  // Ô đang thu giọng nói (chỉ MỘT ô tại một thời điểm trên cả trang — một micro
  // vật lý), instance đang chạy, và chữ đã có trong ô TRƯỚC khi bấm micro.
  const [recording, setRecording] = useState<VoiceTarget | null>(null)
  const recRef = useRef<any>(null)
  const baseRef = useRef('')
  const silenceRef = useRef<number | undefined>(undefined)

  // Phím tắt Alt+1/2/3/M: giai đoạn ĐANG "active" là giai đoạn có ô vừa được
  // focus gần nhất (bấm chuột hoặc Alt+1/2/3) — nhiều giai đoạn thì phải biết
  // Alt+2/3 focus OCR/ASR của GIAI ĐOẠN NÀO. `focusedTarget` rộng hơn
  // `activeRow`: nó còn nhớ ĐÚNG Ô nào (line/ocr/asr) để Alt+M biết bật mic ở
  // đâu — không suy được từ activeRow vì một giai đoạn có nhiều ô.
  const [activeRow, setActiveRow] = useState(0)
  const focusedTargetRef = useRef<VoiceTarget | null>(null)
  const onFieldFocus = (target: VoiceTarget) => {
    focusedTargetRef.current = target
    if ('row' in target) setActiveRow(target.row)
  }
  /** Ô Video (Alt+4) không có mic nên KHÔNG phải một `VoiceTarget` — dọn
   *  `focusedTargetRef` để Alt+M ở đó không bật mic nhầm vào ô vừa rời. */
  const onVideoFieldFocus = (row: number) => {
    focusedTargetRef.current = null
    setActiveRow(row)
  }

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [inspecting, setInspecting] = useState<FrameRef | null>(null)
  // Frame đang phóng to ngay tại lưới kết quả (không mở trang soi). `stage` là
  // chỉ số dòng/giai đoạn nó thuộc về — Task 5 dùng để biết lấy ASR filter của
  // đúng dòng nào cho việc tô đậm trong ZoomView.
  const [zoomed, setZoomed] = useState<{ frame: FrameRef; stage: number; chain: number } | null>(null)
  // Vị trí cuộn của danh sách kết quả trước khi mở trang soi. Trang soi thay
  // HẲN nội dung trang (không phải overlay) nên danh sách bị unmount và trình
  // duyệt đưa scroll về 0; không tự nhớ thì thoát ra là mất chỗ đang xem.
  const resultScroll = useRef(0)
  // Không còn giỏ riêng của "chính mình" — `allBaskets[user]` (tải cùng lúc
  // với giỏ 4 người còn lại, xem `reloadAllBaskets` dưới đây) là nguồn sự
  // thật DUY NHẤT, kể cả cho đáp án của chính người đang xem. Bỏ giỏ hàng
  // popover (2026-08-21, theo yêu cầu người dùng "dồn hết vào team-strip cho
  // mọi người dễ giao tiếp") nên state riêng theo dõi CHỈ đáp án của mình là
  // dư thừa.
  // Frame đang phóng to TỪ TRONG team-strip (🔍) — state riêng chứ không dùng
  // chung `zoomed` của lưới kết quả: team-strip nổi trên MỌI màn (kể cả trang
  // soi frame), mà `zoomed` chỉ được render ở nhánh danh sách kết quả.
  const [basketZoom, setBasketZoom] = useState<BasketCandidate | null>(null)
  // Giỏ của TẤT CẢ KNOWN_USERS — dùng chung cho team picks (global shared state).
  // Mọi người đều thấy giống nhau và đều có thể thao tác (xóa, submit).
  // Trần số giai đoạn TRAKE — đọc từ .env TRAKE_SLOTS, KHÔNG cho chỉnh tay ở
  // UI nữa (2026-09-15, theo yêu cầu người dùng "bỏ cái nút chọn mấy cái nữa
  // mà chuyển qua trake mặc định là 7"): team-strip chỉ hiện đúng số giai
  // đoạn đã điền/đang mở (`item.frame_ids.length`, xem `teamPicks` và nút +
  // `revealTrakeStage`), số này chỉ là TRẦN để biết khi nào ẩn nút +.
  const [trakeMaxSlots, setTrakeMaxSlots] = useState(7)
  useEffect(() => {
    api
      .config()
      .then((d) => setTrakeMaxSlots(d.trake_slots))
      .catch(() => {})
  }, [])
  const [allBaskets, setAllBaskets] = useState<
    Record<string, { task_type: TaskKind; chains: BasketChain[]; items: BasketCandidate[] }>
  >({})
  const [videoIds, setVideoIds] = useState<string[]>([])
  /** Lựa chọn của ô Video: các TẬP trước (gõ "nấu ăn" là ra ngay), rồi tới
   *  từng video một. Chỉ hiện tập nào thực sự có video trong DB — tên tập chép
   *  cứng nhưng sự tồn tại thì do `GET /videos` quyết định, nên kho ingest tới
   *  đâu ô chọn đúng tới đó. */
  const videoOptions = useMemo(
    () => [
      ...VIDEO_SETS.filter((v) => videoIds.some((id) => v.re.test(id))).map((v) => v.label),
      ...videoIds,
    ],
    [videoIds],
  )
  const noticeTimer = useRef<number | undefined>(undefined)

  const reloadAllBaskets = useCallback(() => {
    KNOWN_USERS.forEach((u) => {
      api.basket
        .get(u)
        .then((d) => setAllBaskets((cur) => ({ ...cur, [u]: d })))
        .catch(() => {})
    })
  }, [])

  // Tải giỏ TẤT CẢ users ngay mount + mỗi 7s (lưới dự phòng) + ngay khi
  // WebSocket báo có ai vừa sửa (độ trễ gần 0, xem `api.basketWsUrl` +
  // backend `core/ws_hub.py`). Giữ cả hai: WS có thể rớt (mạng, tab ngủ,
  // SSH forward) mà không polling thì giỏ đứng im không báo gì.
  useEffect(() => {
    reloadAllBaskets()
    const t = window.setInterval(reloadAllBaskets, 7000)

    let ws: WebSocket | null = null
    let reconnectTimer: number | undefined
    let stopped = false
    const connect = () => {
      if (stopped) return
      ws = new WebSocket(api.basketWsUrl())
      ws.onmessage = () => reloadAllBaskets()
      ws.onclose = () => {
        if (!stopped) reconnectTimer = window.setTimeout(connect, 3000)
      }
    }
    connect()

    return () => {
      stopped = true
      window.clearInterval(t)
      window.clearTimeout(reconnectTimer)
      ws?.close()
    }
  }, [reloadAllBaskets])

  /** Phán quyết DRES của TASK ĐANG ACTIVE — `Map<"video:frame", Verdict>` để
   *  tô đỏ/xanh frame đã nộp trên team-strip + lưới kết quả (xem AGENTS.md
   *  §3.5, "sau khi nộp DRES xem được frame đó đúng hay sai"). Khoá theo task
   *  nên tự "hết hạn" khi BTC chuyển sang câu khác — không cần dọn tay ở UI. */
  const [verdicts, setVerdicts] = useState<Map<string, Verdict>>(new Map())
  /** Task DRES đang chạy + định dạng nộp SUY RA từ nó (`task_kind`) — dùng để
   *  TỰ ĐỘNG chuyển "Nộp theo" khớp task đang chạy (2026-09-03, theo yêu cầu
   *  người dùng "cứ đổi task tự động luôn"). `null` = chưa nhận ra định dạng
   *  (taskGroup lạ) — không đoán bừa, chỉ hiện gợi ý (`.dres-task-hint`),
   *  không tự bấm. */
  const [dresTask, setDresTask] = useState<{ name: string; kind: TaskKind | null } | null>(null)
  const reloadVerdicts = useCallback(() => {
    api.verdicts()
      .then((d) => {
        setVerdicts(new Map(d.verdicts.map((v) => [frameKey(v), v])))
        setDresTask(d.task ? { name: d.task, kind: d.task_kind } : null)
      })
      .catch(() => {})
  }, [])
  useEffect(() => {
    reloadVerdicts()
    const t = window.setInterval(reloadVerdicts, 15000)
    return () => window.clearInterval(t)
  }, [reloadVerdicts])

  /** ⚠️ Auto-sync "Nộp theo" theo task DRES đã BỎ (2026-09-04) — nó tự phản
   *  ứng lại chính `task` mà nó ghi, nên MỌI lần người dùng bấm tay đổi sang
   *  một định dạng khác định dạng DRES đang active đều bị ép lùi lại gần như
   *  ngay lập tức (xác nhận bằng Playwright: bấm Q&A trong lúc DRES đang mở
   *  task KIS thì UI vẫn hiện "KIS" đúng lượt render kế tiếp) — tức không ai
   *  chuyển sang Q&A/TRAKE bằng tay được nữa khi có một task KIS đang chạy.
   *  Chỉ còn hint đọc (`.dres-task-hint` dưới `stage-tabs`), người dùng tự
   *  bấm `changeTask()` nếu muốn khớp DRES. */

  /** video_id -> tên NHỮNG NGƯỜI KHÁC đang có nó trong giỏ — dùng để
   *  đánh dấu "trùng đồng đội" trên card kết quả. Không tính chính mình.
   *  TRAKE: quét MỌI chuỗi trong `chains` (2026-09-15, không chỉ 1 chuỗi
   *  duy nhất nữa) — chỉ tính chuỗi có frame thật (frame_ids != all None). */
  const teamTaken = useMemo(() => {
    const m: Record<string, string[]> = {}
    for (const [u, d] of Object.entries(allBaskets)) {
      if (u === user) continue
      const vids = new Set<string>()
      for (const c of d.chains) {
        if (c.frame_ids.some((f) => f != null)) vids.add(c.video_id)
      }
      d.items.forEach((c) => vids.add(c.video_id))
      for (const v of vids) (m[v] ??= []).push(u)
    }
    return m
  }, [allBaskets, user])

  /** `${video_id}#${frame_idx}` -> tên NHỮNG NGƯỜI KHÁC đang có ĐÚNG frame đó
   *  trong giỏ. Không tính chính mình. */
  const teamTakenFrame = useMemo(() => {
    const m: Record<string, string[]> = {}
    for (const [u, d] of Object.entries(allBaskets)) {
      if (u === user) continue
      const keys = new Set<string>()
      for (const c of d.chains) {
        c.frame_ids.forEach((fi) => fi != null && keys.add(`${c.video_id}#${fi}`))
      }
      d.items.forEach((c) => keys.add(`${c.video_id}#${c.frame_idx}`))
      for (const k of keys) (m[k] ??= []).push(u)
    }
    return m
  }, [allBaskets, user])

  /** Card một frame: đỏ nhạt nếu trùng ĐÚNG frame với đồng đội, vàng nhạt nếu
   *  chỉ trùng video (frame khác). */
  const teamDupInfo = (video_id: string, frame_idx: number) => {
    const exact = teamTakenFrame[`${video_id}#${frame_idx}`]
    if (exact) return { cls: 'team-dup-frame', title: `Same frame already in ${exact.join(', ')}'s basket` }
    const vid = teamTaken[video_id]
    if (vid) return { cls: 'team-dup-video', title: `Also in ${vid.join(', ')}'s basket` }
    return { cls: '', title: undefined as string | undefined }
  }

  /** Phán quyết DRES của ĐÚNG frame này (không lan video/frame khác) — tra từ
   *  Map đã dựng ở `reloadVerdicts`. Dùng ở cả lưới kết quả (cảnh báo trước
   *  khi chọn lại đúng frame đã biết sai) lẫn team-strip (đã nộp, kết quả
   *  ra sao). */
  const verdictOf = (video_id: string, frame_idx: number) => verdicts.get(frameKey({ video_id, frame_idx }))
  const chainVerdict = (stages: (FrameRef | null)[]) => {
    const vs = stages.map((f) => (f ? verdictOf(f.video_id, f.frame_idx) : undefined))
    const v = vs[0]
    return v && vs.every((x) => x?.verdict === v.verdict) ? v : undefined
  }
  /** Dải "Team picks" — global shared state: mọi người thấy giống nhau, ai
   *  cũng có thể thao tác (xóa, nộp). Đọc từ allBaskets (tất cả users), là
   *  nơi DUY NHẤT nộp DRES từ 2026-08-21 (thay hẳn giỏ hàng popover cũ).
   *
   *  KIS/Q&A: mỗi ứng viên là một card rời (`kisQa`), y hệt trước đây.
   *  TRAKE (2026-09-15, đảo "giỏ chỉ giữ 1 chuỗi"): mỗi CHUỖI trong
   *  `chains` là một khối riêng (`trakeGroups`) — một user có thể có NHIỀU
   *  khối cạnh nhau (`chainIdx` phân biệt), để giữ song song vài chuỗi đang
   *  nghi ngờ và so sánh trước khi nộp. Giữ nguyên `null` cho giai đoạn
   *  chưa chọn (không lọc bỏ) để còn hiện được ô trống "chưa chọn".
   *
   *  `entries` (2026-09-15, theo yêu cầu người dùng "muốn nó hiện theo thời
   *  gian", đảo lại 2026-09-16 vì "nộp mới nhất phải xuất hiện đầu") — TRỘN
   *  cả kisQa lẫn trakeGroups thành MỘT danh sách, sắp theo `added_at` GIẢM
   *  DẦN (mới nhất trước) thay vì theo thứ tự `KNOWN_USERS`. Thiếu
   *  `added_at` (dữ liệu từ trước tính năng này) coi như 0 — xếp xuống cuối,
   *  hợp lý vì chúng chắc chắn có TRƯỚC mọi pick mới. */
  type Dup = 'frame' | 'video' | null
  const teamPicks = useMemo(() => {
    const toFrame = (video_id: string, frame_idx: number): FrameRef => ({
      video_id,
      frame_idx,
      keyframe_id: '',
      shot_id: '',
      timestamp_ms: 0,
    })
    const kisQaRaw: { frame: FrameRef; user: string; submitted: boolean; addedAt: number }[] = []
    const trakeRaw: {
      user: string
      chainIdx: number
      video_id: string
      stages: (FrameRef | null)[]
      submitted: boolean
      addedAt: number
    }[] = []
    for (const u of KNOWN_USERS) {
      const d = allBaskets[u]
      // Chưa chọn frame nào thì KHÔNG hiện gì cho chuỗi đó — card rỗng
      // "select a result" đã thử rồi bỏ (2026-09-15, theo yêu cầu người dùng
      // "nếu k chọn thì k hiện gì sẽ tốt hơn"): chọn frame đầu tiên vẫn đi qua
      // kết quả tìm kiếm (⚡ GĐ 1), không cần placeholder ở team-strip.
      ;(d?.chains ?? []).forEach((chain, chainIdx) => {
        if (!chain.frame_ids.some((fi) => fi != null)) return
        trakeRaw.push({
          user: u,
          chainIdx,
          video_id: chain.video_id,
          // Không tự thêm slot trống nào ngoài những gì Mongo đã lưu — đuôi
          // NULL chỉ xuất hiện khi chính người dùng bấm nút + (`revealChainStage`,
          // xem AGENTS.md §3.5/§5), lưu lại ở backend nên mọi người đều thấy
          // giống nhau, không phải hiện đủ một trần cố định như trước.
          stages: chain.frame_ids.map((fi) => (fi != null ? toFrame(chain.video_id, fi) : null)),
          submitted: Boolean(chain.submitted),
          addedAt: chain.added_at ?? 0,
        })
      })
      for (const c of d?.items ?? []) {
        kisQaRaw.push({
          frame: toFrame(c.video_id, c.frame_idx),
          user: u,
          submitted: Boolean(c.submitted),
          addedAt: c.added_at ?? 0,
        })
      }
    }
    // Đếm trùng frame/video trên TOÀN BỘ pick đã chọn — cả kisQa lẫn mọi
    // giai đoạn TRAKE không-null — để tô đúng viền cam/đỏ dù pick nằm ở đâu.
    const videoCount: Record<string, number> = {}
    const frameCount: Record<string, number> = {}
    const bump = (video_id: string, frame_idx: number) => {
      videoCount[video_id] = (videoCount[video_id] ?? 0) + 1
      frameCount[`${video_id}#${frame_idx}`] = (frameCount[`${video_id}#${frame_idx}`] ?? 0) + 1
    }
    kisQaRaw.forEach((p) => bump(p.frame.video_id, p.frame.frame_idx))
    trakeRaw.forEach((g) => g.stages.forEach((f) => f && bump(f.video_id, f.frame_idx)))
    const dupOf = (video_id: string, frame_idx: number): Dup =>
      frameCount[`${video_id}#${frame_idx}`] > 1 ? 'frame' : videoCount[video_id] > 1 ? 'video' : null
    const kisQa = kisQaRaw.map((p) => ({ ...p, dup: dupOf(p.frame.video_id, p.frame.frame_idx) }))
    const trakeGroups = trakeRaw.map((g) => ({
      ...g,
      dup: g.stages.map((f): Dup => (f ? dupOf(f.video_id, f.frame_idx) : null)),
    }))
    const entries = [
      ...kisQa.map((p) => ({ kind: 'kisqa' as const, addedAt: p.addedAt, p })),
      ...trakeGroups.map((g) => ({ kind: 'trake' as const, addedAt: g.addedAt, g })),
    ].sort((a, b) => b.addedAt - a.addedAt)
    return { kisQa, trakeGroups, entries }
  }, [allBaskets])

  // ĐỌC task_type từ server, không ghi đè nó lúc mount.
  //
  // Trước đây chỗ này gọi `setType(qid, task)` với `task` khởi tạo cứng là
  // 'kis'. Mà `set_task_type` xoá đáp án khi task khác đi — nên F5 lúc giỏ
  // đang TRAKE là mất trắng đáp án, và với giỏ dùng chung thì chỉ cần người
  // khác mở tab là giỏ mình bốc hơi. Giờ chỉ ghi khi người dùng thật sự bấm nút
  // "Nộp theo" (xem `changeTask`).
  useEffect(() => {
    let huy = false
    api.basket
      .get(basketKey)
      .then((d) => {
        if (huy) return
        setTask(d.task_type)
      })
      .catch(() => {})
    return () => {
      huy = true
    }
  }, [basketKey])

  /** Đổi định dạng nộp — lời ghi task_type DUY NHẤT. */
  const changeTask = (t: TaskKind) => {
    if (t === task) return
    setTask(t)
    api.basket.setType(basketKey, t).then(reloadAllBaskets).catch(() => {})
  }

  useEffect(() => {
    api.videoIds().then((d) => setVideoIds(d.video_ids)).catch(() => {})
  }, [])

  // Không hiện trạng thái khi mọi thứ bình thường, nhưng vẫn phải kiểm: một
  // store chết (đã xảy ra với Mongo) làm mọi ảnh treo 30s rồi lỗi 500, mà nhìn
  // giao diện thì chỉ thấy "chậm".
  useEffect(() => {
    api
      .health()
      .then((h) => {
        if (h.status !== 'ok') {
          const bad = Object.entries(h.stores)
            .filter(([, v]) => !v.count)
            .map(([k]) => k)
            .join(', ')
          setError(`Backend degraded — store down: ${bad || 'unknown'}`)
        }
      })
      .catch((e) => setError(`Can't connect to backend: ${e.message}`))
  }, [])

  const flash = (msg: string) => {
    window.clearTimeout(noticeTimer.current)
    setNotice(msg)
    noticeTimer.current = window.setTimeout(() => setNotice(''), 1800)
  }

  /** Bật/tắt thu giọng nói cho MỘT dòng. Chỉ điền chữ vào ô, không làm gì thêm.
   *
   *  Không tự gọi /rewrite và không tự tìm kiếm: nói nhầm một chữ mà hệ tự chạy
   *  tiếp thì vừa tốn một lượt encode vừa mất kết quả đang xem. Bấm ✨ là việc
   *  của người dùng, y như khi gõ tay.
   *
   *  Dừng đúng HAI đường: im lặng `VOICE_SILENCE_MS` thì tự chốt, hoặc bấm nút.
   */
  const toggleVoice = (
    target: VoiceTarget,
    cur: string,
    write: (text: string) => void,
  ) => {
    // Bấm lại chính ô đang thu = chốt sớm (stop giữ kết quả); chuyển sang ô
    // khác = bỏ hẳn (abort), không để chữ rơi nhầm ô.
    if (recording && sameTarget(recording, target)) return recRef.current?.stop()
    window.clearTimeout(silenceRef.current)
    recRef.current?.abort()

    const rec = new SR()
    rec.lang = 'vi-VN'
    rec.interimResults = true
    // true + đồng hồ im lặng riêng: cho phép ngập ngừng giữa câu mà không bị cắt.
    rec.continuous = true

    // Mọi handler phải tự hỏi "tôi còn là instance hiện tại không". `abort()` ở
    // trên bắn onend KHÔNG ĐỒNG BỘ — nó nổ sau khi instance mới đã được gán, nên
    // không có chốt này thì chuyển micro sang dòng khác sẽ bị dòng cũ tắt hộ.
    const stale = () => recRef.current !== rec

    // Đồng hồ chỉ lên dây lại mỗi khi CÓ tiếng. Không lên dây lúc start: chưa nói
    // câu nào thì để Chrome tự bắn `no-speech` (~5s) lo, chứ đặt 2,5s ở đây là
    // cắt mất người nghĩ lâu trước khi mở miệng.
    const armSilence = () => {
      window.clearTimeout(silenceRef.current)
      silenceRef.current = window.setTimeout(() => {
        if (!stale()) rec.stop()
      }, VOICE_SILENCE_MS)
    }

    // `continuous = true` nên các mảnh đã final KHÔNG được gửi lại ở lần onresult
    // sau (e.resultIndex nhảy lên). Không tự cộng dồn thì mỗi lần ngập ngừng là
    // mất sạch phần đã nói trước đó.
    let settled = ''

    rec.onresult = (e: any) => {
      if (stale()) return
      let interim = ''
      for (let k = e.resultIndex; k < e.results.length; k++) {
        const t = e.results[k][0].transcript
        if (e.results[k].isFinal) settled += t
        else interim += t
      }
      // Ghép SAU chữ đã gõ tay thay vì đè. Phần gốc phải đọc từ ref cố định —
      // interim bắn liên tục, đọc lại giá trị ô mỗi lần sẽ nhân bản chữ.
      write(baseRef.current + settled + interim)
      armSilence()
    }
    rec.onerror = (e: any) => {
      if (stale()) return
      window.clearTimeout(silenceRef.current)
      setRecording(null)
      if (e.error === 'not-allowed')
        flash('Browser is blocking the mic — allow access and try again')
      else if (e.error === 'network') flash("Couldn't hear you — check your connection")
      // 'no-speech'/'aborted' là chuyện thường, không phải lỗi để báo.
    }
    rec.onend = () => {
      if (stale()) return
      window.clearTimeout(silenceRef.current)
      setRecording(null)
      recRef.current = null
    }

    recRef.current = rec
    baseRef.current = cur.trim() ? `${cur.trimEnd()} ` : ''
    setRecording(target)
    rec.start()
  }

  /** Dừng micro nếu nó đang thu ở một ô sắp biến mất.
   *
   *  Xoá ô (hoặc cả giai đoạn) trong lúc đang thu mà không gọi cái này thì
   *  `onresult` tiếp theo ghi vào một chỉ số đã lệch — chữ rơi sang ô khác. */
  const stopVoiceIfRecording = (pred: (r: VoiceTarget) => boolean) => {
    if (recording && pred(recording)) {
      window.clearTimeout(silenceRef.current)
      recRef.current?.abort()
      recRef.current = null
      setRecording(null)
    }
  }

  /** Bật/tắt mic cho đúng Ô ĐANG FOCUS — dùng chung bởi phím tắt Alt+M VÀ nút
   *  mic chung duy nhất ở đầu sidebar (2026, theo yêu cầu người dùng: một
   *  icon mic cho cả app thay vì mỗi ô một icon riêng). Chưa ô nào từng được
   *  focus (`focusedTargetRef.current` null, ví dụ vừa mở trang) thì mặc định
   *  nhắm vào ô Query của giai đoạn đang active — hành động phổ biến nhất,
   *  còn hơn im lặng không làm gì khi bấm nút. */
  const toggleFocusedMic = () => {
    const target = focusedTargetRef.current ?? {
      kind: 'line' as const,
      row: Math.min(activeRow, rows.length - 1),
      line: 0,
    }
    if (target.kind === 'line') {
      const l = rows[target.row]?.lines[target.line]
      if (l) toggleVoice(target, l.text, (text) => patchLine(target.row, target.line, { text }))
    } else if (target.kind === 'ocr') {
      const r = rows[target.row]
      if (r) toggleVoice(target, r.ocr, (ocr) => patchRow(target.row, { ocr }))
    } else if (target.kind === 'asr') {
      const r = rows[target.row]
      if (r) toggleVoice(target, r.asr, (asr) => patchRow(target.row, { asr }))
    }
  }

  // ←/→ trong kính lúp: đi hết các frame của một chuỗi (temporal) rồi sang
  // chuỗi kế; chuỗi 1 giai đoạn thì mỗi chuỗi chỉ có 1 frame nên là candidate kế.
  useEffect(() => {
    if (!zoomed) return
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
      const range = columnForIndex(columnRanges, zoomed.chain) ?? { start: 0, end: chains.length }
      const next = neighboringFrame(chains, zoomed, e.key === 'ArrowLeft' ? -1 : 1, range)
      if (next) setZoomed({ ...next, frame: chains[next.chain].frames[next.stage] })
      e.preventDefault()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [zoomed, chains, comparison])

  // Phím tắt Alt+1/2/3/M — KHÔNG dùng Ctrl+1/2/3: đó là phím chuyển tab có sẵn
  // của Chrome/Edge/Firefox, trang không chặn lại được (OS/browser nuốt trước
  // khi tới JS). Tác động lên giai đoạn `activeRow` (Alt+1/2/3) hoặc đúng ô
  // đang focus (Alt+M, đọc `focusedTargetRef` — rộng hơn activeRow vì một giai
  // đoạn có nhiều ô để bật mic).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!e.altKey || e.ctrlKey || e.metaKey) return
      const ar = Math.min(activeRow, rows.length - 1)
      if (e.key === '1') {
        e.preventDefault()
        document.getElementById(`query-row-${ar}-main`)?.focus()
      } else if (e.key === '2') {
        e.preventDefault()
        document.getElementById(`ocr-row-${ar}`)?.focus()
      } else if (e.key === '3') {
        e.preventDefault()
        document.getElementById(`asr-row-${ar}`)?.focus()
      } else if (e.key === '4') {
        e.preventDefault()
        document.getElementById(`video-row-${ar}`)?.focus()
      } else if (e.key.toLowerCase() === 'm') {
        e.preventDefault()
        toggleFocusedMic()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [activeRow, rows, toggleFocusedMic])

  /** Mở trang soi, nhớ chỗ đang đứng trong danh sách kết quả. */
  const openInspect = (f: FrameRef) => {
    if (!inspecting) resultScroll.current = window.scrollY
    setInspecting(f)
  }

  const closeInspect = () => {
    setInspecting(null)
    setEditing(null)
  }

  // Trả đúng vị trí cũ NGAY trong lần vẽ đầu tiên của danh sách (useLayoutEffect
  // chạy trước khi trình duyệt vẽ) — dùng useEffect thì thấy rõ một nhịp giật
  // từ đầu trang xuống. Lượt chạy đầu lúc mount khôi phục 0, đúng chỗ cần.
  useLayoutEffect(() => {
    if (!inspecting) window.scrollTo(0, resultScroll.current)
  }, [inspecting])

  /** Các giai đoạn thật sự đem đi tìm, theo đúng thứ tự — có chữ hoặc có ít
   *  nhất một bộ lọc đều tính, giai đoạn chỉ lọc thì bỏ qua bước encode/Milvus
   *  của nó (xem core/retrieval.py::search). */
  const usedRows = () => rows.filter(rowHasContent)

  /** `limit` mặc định KHÔNG gửi (bỏ trống = 100, trần điểm số của đề — xem
   *  backend `MAX_ANSWERS`). Chỉ "Load 100 more" (`loadMore`) mới tự nâng nó
   *  lên, cho mục đích DUYỆT tìm ảnh đúng khi nó rớt ngoài top 100 — hạng đó
   *  không bao giờ tính điểm, nhưng vẫn hữu ích để biết ảnh đúng nằm đâu mà
   *  sửa lại câu query. */
  const runSearch = async (limit?: number, mode: AsrMode | 'all' = asrSelection) => {
    const generation = ++requestGeneration.current
    pendingMode.current = mode
    setLoading(true)
    setError('')
    try {
      const used = usedRows()
      if (!used.length) throw new Error('Enter a description or pick at least one filter (OCR/ASR/Video/Image)')

      // MỘT request mang cả danh sách giai đoạn, mỗi giai đoạn mang các câu tả
      // cùng cảnh + filter của nó — backend giao mềm trong từng giai đoạn rồi
      // căn thời gian giữa các giai đoạn, nên luật xếp hạng chỉ tồn tại ở
      // `core/`, không bị chép lại ở đây. 1 giai đoạn cũng hợp lệ: nó rút gọn
      // đúng bằng thứ tự simi cũ.
      //
      // KHÔNG gửi `min_match`: mặc định ceil(M/2) của backend là nguồn sự thật.
      //
      // KHÔNG gửi `top_k` (độ sâu retrieval): tham số hệ thống, nguồn sự thật
      // DUY NHẤT là `backend/config/settings.py::TOP_K`.
      if (mode === 'all' && !used.some(r => r.asr.trim())) throw new Error('Enter an ASR filter to compare rankings')
      const body = {
        stages: used.map((r) => ({
          queries: rowQueries(r),
          filters: toFilters(r, videoIds),
          image_refs: r.imageRefs,
        })),
        ...(limit ? { limit } : {}),
        auto_translate: autoTranslate,
        exclude_refs: excludeRefs,
        asr_mode: mode === 'all' ? 'current' as const : mode,
      }
      const d = mode === 'all' ? await api.compareSearch(body) : await api.search(body)
      if (generation !== requestGeneration.current) return
      if ('results' in d) {
        setComparison(d)
        setChains(ASR_MODES.flatMap(m => d.results[m].chains))
        setTotal(ASR_MODES.reduce((n, m) => n + d.results[m].total, 0))
      } else {
        setComparison(null)
        setChains(d.chains)
        setTotal(d.total)
      }
      setResponseMode(mode)
      setZoomed(null)
      setExclusions(Object.fromEntries(d.exclusions.map((x) => [frameKey(x.ref), x])))
      setTranslations(d.translations)
      setEditing(null)
      setResultLimit(limit ?? 100)
    } catch (e) {
      if (generation === requestGeneration.current) setError(String(e instanceof Error ? e.message : e))
    } finally {
      if (generation === requestGeneration.current) setLoading(false)
    }
  }

  const search = () => runSearch()

  // Thêm/bỏ một frame loại trừ thì kết quả đang hiện đã sai ngay — tìm lại luôn.
  useEffect(() => {
    try {
      localStorage.setItem('excludeRefs', JSON.stringify(excludeRefs))
    } catch {}
    if (loading || chains.length || comparison) runSearch(resultLimit, loading ? pendingMode.current : responseMode)
  }, [excludeRefs])

  /** Chạy lại ĐÚNG truy vấn hiện tại với `limit` cao hơn 100 — backend đã
   *  xếp hạng sẵn tới `top_k` (5000) nên đây không phải tìm lại từ đầu, chỉ
   *  trả về nhiều hơn trong những gì đã có. Thay hẳn `chains` (không phải
   *  ghép nối): thứ tự xếp hạng ổn định nên 100 đầu vẫn y hệt, chỉ thêm phần
   *  đuôi. */
  const loadMore = () => runSearch(resultLimit + 100, responseMode)

  /** Xoá SẠCH mọi điều kiện tìm kiếm, đưa giao diện về như chưa nhập gì.
   *
   *  Phải dọn cả state không hiện trên màn hình (editing) chứ không chỉ text
   *  trong các ô: sót lại thì lượt tìm sau vẫn mang theo điều kiện cũ mà
   *  không nhìn ra được ở đâu.
   *  Giữ nguyên task / Query ID — đó là "đang làm câu nào", không phải
   *  điều kiện tìm kiếm.
   */
  const clearAll = () => {
    ++requestGeneration.current
    setLoading(false)
    setComparison(null)
    setComparisonTranscripts({})
    setZoomed(null)
    // Micro đang thu mà xoá sạch thì chữ tiếp theo rơi vào một dòng vừa bị dựng lại.
    stopVoiceIfRecording(() => true)
    setRows([emptyRow()])
    setChains([])
    setTranslations({})
    setTotal(0)
    setResultLimit(100)
    setEditing(null)
    setError('')
    setGroupByVideo(false)
    flash('Cleared all search conditions')
  }

  /** Xoá SẠCH giỏ của CẢ 5 người (không phải chỉ user hiện tại) — nút khẩn
   *  cấp đặt cạnh khung KIS/Q&A/TRAKE, theo yêu cầu người dùng (2026-09-15).
   *  Xác nhận 2 bước bằng state `confirmClearTeam` thay vì `window.confirm()`:
   *  hành động không thể hoàn tác và ảnh hưởng dữ liệu thật của 4 người khác,
   *  nên cần một cú bấm rõ ràng ngay trên UI (không phải hộp thoại trình
   *  duyệt dễ bấm nhầm Enter) trước khi xoá thật. */
  const clearAllTeamBaskets = async () => {
    if (!confirmClearTeam) {
      setConfirmClearTeam(true)
      // Tự huỷ xác nhận sau 4s — tránh bấm lại lần 2 "hụt" lâu sau đó, khi
      // người dùng đã quên là mình vừa bấm lần 1.
      setTimeout(() => setConfirmClearTeam(false), 4000)
      return
    }
    setConfirmClearTeam(false)
    await Promise.all(KNOWN_USERS.map((u) => api.basket.clear(u)))
    reloadAllBaskets()
    flash('Cleared basket for all users')
  }

  /** Các frame đang trong đáp án/giỏ của qid này — để tô trạng thái "đang
   *  chọn" lên đúng ô trong lưới kết quả, khỏi phải mở giỏ ra đối chiếu bằng
   *  mắt. TRAKE: mọi giai đoạn đã chọn. KIS/Q&A: mọi ứng viên đang trong giỏ. */
  const selectedKeys = useMemo(() => {
    const own = allBaskets[user]
    if (task === 'trake') {
      const keys = new Set<string>()
      for (const c of own?.chains ?? []) {
        for (const f of c.frame_ids) if (f != null) keys.add(`${c.video_id}:${f}`)
      }
      return keys
    }
    return new Set((own?.items || []).map((c) => candidateKey(c.video_id, c.frame_idx)))
  }, [allBaskets, user, task])

  /** Chuỗi hợp lệ: cùng MỘT video — DP đã bảo đảm, nhưng sửa tay thì không.
   *  Không bắt frame_idx tăng dần (bỏ 2026-09-15, validate.py cũng đã bỏ). */
  const chainValid = (c: Chain) => c.frames.every((f) => f.video_id === c.video_id)

  /** Thay đúng một mắt xích, giữ nguyên phần còn lại của chuỗi. */
  const replaceStage = (ci: number, si: number, f: FrameRef) =>
    setChains((cur) =>
      cur.map((c, j) =>
        j === ci ? { ...c, frames: c.frames.map((old, k) => (k === si ? f : old)) } : c,
      ),
    )

  // Map giữ thứ tự chèn, nên nhóm ra theo đúng thứ hạng của
  // chain tốt nhất trong nhóm — không được sắp lại, thứ tự top đầu là thứ
  // quyết định điểm. Thuần gom lại những gì ĐÃ có trong `chains` (tối đa 100
  // tổng, không phải 100/video) — per_video không còn là tham số request, xem
  // AGENTS.md §5.
  // Giữ kèm `ci` = chỉ số trong mảng `chains` PHẲNG. Bắt buộc: chainCard dùng
  // ci cho replaceStage/chainSubmitting, mà cả hai đánh vào `chains`; truyền
  // chỉ số trong nhóm thì sửa một mắt xích ở đây sẽ ghi nhầm sang chuỗi khác.
  const videoGroups = useMemo(() => {
    const byVideo = new Map<string, { chain: Chain; ci: number }[]>()
    chains.forEach((c, ci) => {
      const g = byVideo.get(c.video_id)
      if (g) g.push({ chain: c, ci })
      else byVideo.set(c.video_id, [{ chain: c, ci }])
    })
    return [...byVideo.values()]
  }, [chains])

  /** Một frame độc lập — thân của `chainCard` khi chuỗi chỉ có 1 giai đoạn, và
   *  của mỗi ô trong "Gom theo video". `stage` luôn 0 ở cả hai chỗ gọi: chuỗi 1
   *  giai đoạn nghĩa là `rows.length === 1` lúc tìm, tức chỉ có dòng 0.
   *  `ci` = vị trí trong danh sách đang render (top-level hoặc trong nhóm
   *  video) — 12 ô đầu tải ngay (`FrameImage priority`), phần còn lại vẫn lazy
   *  như cũ. `group.map(frameCard)` tự truyền index làm `ci`, không cần sửa
   *  chỗ gọi đó. */
  // `showVideoId=false` chỉ dùng trong .video-row (Gom theo video, 1 giai
  // đoạn): mọi card trong hàng đó CÙNG một video, đã ghi rõ ở header nhóm
  // ("L22_V025 · N frame · cao nhất …") — lặp lại video_id trên từng ảnh là
  // thông tin dư, mắt phải đọc lại một thứ không đổi N lần trong một hàng.
  const frameCard = (chain: Chain, ci = 0, showVideoId = true) => {
    const f = chain.frames[0]
    const dup = teamDupInfo(f.video_id, f.frame_idx)
    const v = verdictOf(f.video_id, f.frame_idx)
    return (
      <article
        id={`result-${columnForIndex(columnRanges, ci)?.mode ?? responseMode}-${ci}-${frameKey(f)}`}
        key={frameKey(f)}
        className={`result-card ${selectedKeys.has(frameKey(f)) ? 'selected' : ''} ${dup.cls} ${v ? VERDICT_BADGE[v.verdict].cls : ''}`}
        onClick={() => openInspect(f)}
        onMouseEnter={() => handleMouseEnter(f)}
        onMouseLeave={handleMouseLeave}
        tabIndex={0}
        title={dup.title ?? (v ? `${VERDICT_BADGE[v.verdict].label} — by ${v.user}` : 'Click to browse source frames — drag to search by image')}
        {...frameDragProps(f)}
      >
        <ZoomButton onZoom={() => setZoomed({ frame: f, stage: 0, chain: ci })} />
        <FrameImage frame={f} alt={`${f.video_id} ${f.frame_idx}`} priority={ci < 12} />
        <div className="card-meta">
          {showVideoId && <b>{f.video_id}</b>}
          <span>
            {f.frame_idx} · {chain.score.toFixed(3)}
          </span>
        </div>
        {/* TRAKE không có ⚡ (frame lẻ không nói được thuộc giai đoạn nào), còn
            🚀 thì nộp thẳng `TR-<video>-<frame>`. Cùng một hàng góc trên-phải. */}
        <div className="card-actions">
          <SelectButton
            onSelect={() => (task === 'trake' ? addTrakeFrame(f) : setKisQaItem(f))}
            title={task === 'trake' ? 'Put into the first empty TRAKE stage in your basket' : 'Select this frame as the answer'}
          />
          <QuickSubmitButton task={task} onSubmit={(answer) => directSubmit(f.video_id, f.frame_idx, answer)} />
        </div>
      </article>
    )
  }

  /** Một ô lưới `.chain-list`. 1 giai đoạn -> đúng `frameCard` (nhìn y hệt
   *  lưới simi cũ). N giai đoạn -> header cũ (Vào giỏ / Nộp chuỗi) + các frame
   *  xếp DỌC trong cùng một ô thay vì cuộn ngang (spec §7). */
  const chainCard = (chain: Chain, ci: number) => {
    if (chain.frames.length === 1) return frameCard(chain, ci)

    const ok = chainValid(chain)
    const invalidHint = 'Chain must share one video'
    return (
      <article
        className={`chain-row ${teamTaken[chain.video_id] ? 'team-dup-video' : ''}`}
        key={`${chain.video_id}-${ci}`}
        title={teamTaken[chain.video_id] ? `Also in ${teamTaken[chain.video_id].join(', ')}'s basket` : undefined}
      >
        <header>
          <b>{chain.video_id}</b>
          <div className="chain-row-actions">
            <button
              className="select-button"
              disabled={!ok}
              title={!ok ? invalidHint : 'Put the whole chain in the basket — replaces the current answer (if any)'}
              onClick={() => commitChain(chain)}
            >
              <BoltIcon />
            </button>
            <button
              className="submit-dres-button"
              disabled={!ok || chainSubmitting.has(submissionKey(chain)) || task !== 'trake'}
              title={
                task !== 'trake'
                  ? 'Switch "Submit as" to TRAKE to submit the whole chain'
                  : ok
                    ? 'Put the whole chain in the basket, then submit to DRES directly'
                    : invalidHint
              }
              onClick={() => submitChain(chain)}
            >
              <RocketIcon />
            </button>
          </div>
        </header>
        <div className="chain-frames">
          {chain.frames.map((f, si) => {
            const dup = teamDupInfo(f.video_id, f.frame_idx)
            const v = verdictOf(f.video_id, f.frame_idx)
            return (
            <article
              key={si}
              className={`result-card ${selectedKeys.has(frameKey(f)) ? 'selected' : ''} ${dup.cls} ${v ? VERDICT_BADGE[v.verdict].cls : ''}`}
              // DP chọn theo tổng điểm SigLIP; sai một frame là cả dòng mất
              // điểm, nên bấm vào một mắt xích là mở soi để tự chốt lại.
              onClick={() => {
                setEditing({ kind: 'chain', chain: ci, stage: si })
                openInspect(f)
              }}
              onMouseEnter={() => handleMouseEnter(f)}
              onMouseLeave={handleMouseLeave}
              title={dup.title ?? (v ? `${VERDICT_BADGE[v.verdict].label} — by ${v.user}` : `Stage ${si + 1} — click to change frame`)}
              {...frameDragProps(f)}
            >
              <ZoomButton onZoom={() => setZoomed({ frame: f, stage: si, chain: ci })} />
              <FrameImage frame={f} alt={`stage ${si + 1}`} />
              <div className="card-meta">
                <b>Stage {si + 1}</b>
                <span>{f.frame_idx}</span>
              </div>
              {/* Nộp NGAY một giai đoạn lẻ, không cần đợi cả chuỗi đúng hết.
                  Hình dạng ghi vào giỏ theo đúng "Nộp theo" hiện tại — TRAKE
                  thì đây là MỘT giai đoạn (setBasketStage, không đụng giai
                  đoạn khác); KIS/Q&A thì frame này TỰ nó là cả đáp án
                  (setKisQaItem), giống hệt bấm một kết quả rời ở lưới simi. */}
              <div className="card-actions">
                <SelectButton
                  title={
                    task === 'trake'
                      ? `Set this frame as stage ${si + 1} in the basket`
                      : 'Set this frame as the answer — replaces the current answer (if any)'
                  }
                  onSelect={() => (task === 'trake' ? writeOwnStage(si, f) : setKisQaItem(f))}
                />
                <QuickSubmitButton task={task} onSubmit={(answer) => directSubmit(f.video_id, f.frame_idx, answer)} />
              </div>
            </article>
            )
          })}
        </div>
      </article>
    )
  }

  /** KIS/Q&A: thêm một ứng viên vào giỏ (⚡ Chọn) — cộng dồn, không thay hẳn
   *  (2026-08-20, đảo quyết định cũ). Bấm lại frame đã có sẵn là no-op ở
   *  backend (`add_item` dedupe). */
  const setKisQaItem = async (f: FrameRef) => {
    await api.basket.addItem(basketKey, { video_id: f.video_id, frame_idx: f.frame_idx })
    reloadAllBaskets()
    flash('Added to basket')
  }

  /** KIS/Q&A: nộp thẳng MỘT frame lên DRES, không cần vào giỏ trước — đường
   *  "nộp nhanh" ở lưới kết quả (🚀) và ở team-strip. Frame đó nếu đang nằm
   *  trong giỏ của mình thì backend ĐÁNH DẤU `submitted`, không xoá. `video_id`/
   *  `frame_idx` luôn bắt buộc — Q&A nộp answer trơn không kèm frame đã bỏ
   *  (2026-09-03, yêu cầu người dùng "qa bây giờ có nộp frame rồi"). */
  const directSubmit = async (video_id: string, frame_idx: number, answer?: string) => {
    const r =
      task === 'trake'
        ? await api.basket.submitTrake(basketKey, { video_id, frame_ids: [frame_idx] }, trakeMaxSlots)
        : await api.basket.submitItem(basketKey, { video_id, frame_idx, answer })
    flashDres(r, 'Submitted')
    reloadAllBaskets()
    reloadVerdicts()
    return r
  }

  /** `description` = lời giải thích của DRES (nếu có) — với TRAKE đây là nơi
   *  duy nhất có thể nói giai đoạn nào sai, vì phán quyết chỉ có một cho cả chuỗi. */
  const flashDres = (r: DresSubmitReport, what: string) =>
    flash(
      r.ok
        ? `${what} to DRES${r.verdict ? ` — ${r.verdict}` : ''}${r.description ? ` · ${r.description}` : ''}`
        : `DRES submit failed: ${r.errors.join('; ')}`,
    )

  /** TRAKE: gán frame cho đúng một giai đoạn của chuỗi `chainIdx` trong giỏ
   *  của `owner`, không đụng giai đoạn khác lẫn các chuỗi khác. */
  const setBasketStage = async (owner: string, chainIdx: number, stage: number, f: FrameRef) => {
    await api.basket.setChainStage(owner, chainIdx, stage, { video_id: f.video_id, frame_idx: f.frame_idx })
    reloadAllBaskets()
    flash(`Set frame for ${owner === user ? '' : `${owner}'s `}stage ${stage + 1}`)
  }

  /** TRAKE: mở thêm MỘT ô trống ở cuối chuỗi `chainIdx` của `owner` (nút +
   *  trên team-strip) — ai cũng bấm được, nhất quán với nộp/xoá chuỗi của bất
   *  kỳ ai. Ô mở ra lưu ở backend (`revealChainStage`) nên mọi người thấy
   *  giống nhau, không phải trạng thái riêng của người bấm. */
  const revealTrakeStage = async (owner: string, chainIdx: number) => {
    await api.basket.revealChainStage(owner, chainIdx)
    reloadAllBaskets()
  }

  /** TRAKE: ghi frame vào đúng `stage` của CHUỖI ĐANG HOẠT ĐỘNG của mình —
   *  chuỗi CUỐI CÙNG trong danh sách nếu cùng video, ngược lại bắt đầu một
   *  chuỗi MỚI (2026-09-15, đảo "giỏ chỉ giữ 1 chuỗi"). KHÔNG xoá các chuỗi
   *  khác đang có, khác hẳn hành vi cũ (đổi video từng xoá sạch chuỗi duy
   *  nhất). Dùng cho ⚡ GĐ i tường minh trên bản xem trước MỘT chuỗi cụ thể —
   *  gộp theo video ở đây là CHỦ Ý (nhiều lần bấm GĐ 1/GĐ 2/... phải ghép
   *  thành đúng 1 chuỗi đang xây dần, không phải nhiều chuỗi rời). ⚡ Chọn
   *  (frame lẻ, `addTrakeFrame`) KHÔNG dùng hàm này nữa (đảo 2026-09-15) —
   *  luôn tạo chuỗi mới độc lập, không gộp. */
  const writeOwnStage = async (stage: number, f: FrameRef) => {
    const chains = allBaskets[user]?.chains ?? []
    const lastIdx = chains.length - 1
    if (lastIdx >= 0 && chains[lastIdx].video_id === f.video_id) {
      await setBasketStage(user, lastIdx, stage, f)
      return
    }
    const frame_ids: (number | null)[] = new Array(stage + 1).fill(null)
    frame_ids[stage] = f.frame_idx
    await api.basket.addChain(basketKey, { video_id: f.video_id, frame_ids })
    reloadAllBaskets()
    flash(`Started a new chain — stage ${stage + 1}`)
  }

  /** TRAKE ⚡ trên frame lẻ (kết quả 1 giai đoạn, không phải bản xem trước
   *  chuỗi nhiều giai đoạn): LUÔN tạo một chuỗi MỚI độc lập, 1 frame —
   *  KHÔNG gộp vào chuỗi cuối cùng dù trùng video (đảo 2026-09-15, theo yêu
   *  cầu người dùng: "đa người giữ nhiều trake khác video được thì 1 người
   *  cũng vậy" — gộp theo video từng khiến bấm ⚡ hai lần liên tiếp tưởng ra
   *  2 chuỗi rời lại lặng lẽ dồn vào 1 chuỗi 2 giai đoạn). Khác `writeOwnStage`
   *  (vẫn gộp theo video) — hàm đó phục vụ ⚡ GĐ i trên bản xem trước MỘT
   *  chuỗi cụ thể, nơi việc gộp là chủ ý (ghép nhiều lần bấm thành đúng 1
   *  chuỗi đang xây dựng dần). */
  const addTrakeFrame = async (f: FrameRef) => {
    await api.basket.addChain(basketKey, { video_id: f.video_id, frame_ids: [f.frame_idx] })
    reloadAllBaskets()
    flash('Added a new chain')
  }

  /** Thêm cả chuỗi đã xem trước vào giỏ như MỘT chuỗi MỚI trong danh sách
   *  (2026-09-15, đảo "thay hẳn đáp án" — giữ được nhiều chuỗi song song để
   *  so sánh trước khi nộp, xem `Basket.add_chain`). Một request duy nhất
   *  thay vì N lần `set_chain_stage` nối tiếp cho một chuỗi nguyên khối. */
  const commitChain = async (chain: Chain) => {
    await api.basket.addChain(basketKey, {
      video_id: chain.video_id,
      frame_ids: chain.frames.map((f) => f.frame_idx),
    })
    reloadAllBaskets()
    flash('Chain added to basket')
  }

  /** Nộp thẳng cả chuỗi qua `submit-trake` theo N của lần nộp này — KHÔNG ghi
   *  vào giỏ, chuỗi TRAKE đang ở giỏ giữ nguyên. */
  const submitChain = async (chain: Chain) => {
    const key = submissionKey(chain)
    const token = pendingSubmissions.current.begin(key)
    if (!token) return
    setChainSubmitting(pendingSubmissions.current.keys())
    try {
      flashDres(
        await api.basket.submitTrake(
          basketKey,
          { video_id: chain.video_id, frame_ids: chain.frames.map((f) => f.frame_idx) },
          trakeMaxSlots,
        ),
        'Chain submitted',
      )
      reloadAllBaskets()
      reloadVerdicts()
    } catch (e) {
      setError(`Chain submit failed: ${e instanceof Error ? e.message : e}`)
    } finally {
      pendingSubmissions.current.finish(key, token)
      setChainSubmitting(pendingSubmissions.current.keys())
    }
  }

  /** Nộp MỘT chuỗi TRAKE (`chainIdx`) của một khối trong team-strip — khác
   *  `submitChain` ở chỗ chuỗi đã NẰM SẴN trong giỏ của `owner` (không phải
   *  bản xem trước ở lưới kết quả), nên chỉ cần gọi thẳng submit-dres, không
   *  cần commitChain trước. `owner` có thể là chính mình hoặc bất kỳ ai trong
   *  team — ai cũng nộp được chuỗi của bất kỳ ai (nhất quán với nút × xoá đã
   *  có sẵn). Các chuỗi KHÁC của `owner` không bị đụng tới. */
  const submitTeamChain = async (owner: string, chainIdx: number) => {
    try {
      flashDres(await api.basket.submitDres(owner, chainIdx), 'Chain submitted')
      reloadAllBaskets()
      reloadVerdicts()
    } catch (e) {
      flash(`Chain submit failed: ${e instanceof Error ? e.message : e}`)
    }
  }

  /** Xoá MỘT chuỗi TRAKE (`chainIdx`) khỏi danh sách, không đụng các chuỗi
   *  khác của `owner` lẫn `items` KIS/QA — dùng `remove_chain` (một write
   *  atomic theo index), KHÔNG dùng `api.basket.clear()` như bản cũ từng làm
   *  (bug thật: clear() xoá SẠCH giỏ của owner, kể cả items KIS/QA nếu owner
   *  tình cờ còn giữ và các chuỗi TRAKE khác đang có). */
  const removeWholeChain = async (owner: string, chainIdx: number) => {
    await api.basket.removeChain(owner, chainIdx)
    reloadAllBaskets()
  }

  const basketUI = (
    <>
      {/* Nằm TRONG basketUI (không phải nhánh danh sách kết quả) để 🔍 của
          team-strip còn dùng được cả khi đang ở trang soi frame. */}
      {basketZoom && (
        <ZoomView
          videoId={basketZoom.video_id}
          frameIdx={basketZoom.frame_idx}
          onClose={() => setBasketZoom(null)}
          ocrQuery={mergeText(rows.map((r) => r.ocr))}
          asrQuery={mergeText(rows.map((r) => r.asr))}
          captionQuery={rowsQueryText(rows)}
          onUseAsImageQuery={() => {
            addImageRefToRow(Math.min(activeRow, rows.length - 1), basketZoom)
            setBasketZoom(null)
          }}
        />
      )}
    </>
  )

  if (inspecting)
    return (
      <>
        {basketUI}
        <ShotViewer
          frame={inspecting}
          task={task}
          onQuickSubmit={(f, answer) => directSubmit(f.video_id, f.frame_idx, answer)}
          ocrQuery={mergeText(rows.map((r) => r.ocr))}
          asrQuery={mergeText(rows.map((r) => r.asr))}
          captionQuery={rowsQueryText(rows)}
          onClose={closeInspect}
          onSubmitFrame={(f) => {
            if (editing?.kind === 'chain') {
              replaceStage(editing.chain, editing.stage, f)
              closeInspect()
              flash(`Changed frame for stage ${editing.stage + 1}`)
              return
            }
            if (editing?.kind === 'basket-stage') {
              setBasketStage(editing.owner, editing.chainIdx, editing.stage, f)
              closeInspect()
              return
            }
            if (task === 'trake') return
            setKisQaItem(f)
          }}
          dragProps={frameDragProps}
        />
        {/* Trang soi frame KHÔNG có `.query-row` (thay hẳn layout ngoài, xem
            nhánh `if (inspecting)` — sidebar/basketUI vẫn còn nhưng phần
            stage thì không) nên không có chỗ thả ảnh nào hiện sẵn. Ô nổi này
            chỉ xuất hiện TRONG LÚC đang kéo thật (không phải khung tĩnh).
            Nhiều giai đoạn thì KHÔNG đoán hộ "vô stage nào" (im lặng ghi vào
            activeRow từng gây khó hiểu, theo phản hồi người dùng) — hiện một
            ô thả RIÊNG cho từng số giai đoạn, người dùng tự chọn đích bằng
            mắt, giống hệt số thứ tự nhỏ ở đầu mỗi `.query-row`. Chỉ 1 giai
            đoạn thì khỏi cần chọn, còn đúng một ô chung. */}
        {draggingFrame && (
          <div className="image-drop-fallback">
            {rows.length > 1 ? (
              <>
                <span>Drop into stage</span>
                <div className="image-drop-fallback-stages">
                  {rows.map((_, i) => (
                    <div
                      key={i}
                      className="image-drop-fallback-stage"
                      onDragOver={(e) => e.preventDefault()}
                      onDrop={(e) => {
                        e.preventDefault()
                        const raw = e.dataTransfer.getData('application/x-frame')
                        if (!raw) return
                        addImageRefToRow(i, JSON.parse(raw) as ImageQueryRef)
                        setDraggingFrame(false)
                      }}
                    >
                      {i + 1}
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <div
                className="image-drop-fallback-stage image-drop-fallback-solo"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault()
                  const raw = e.dataTransfer.getData('application/x-frame')
                  if (!raw) return
                  addImageRefToRow(0, JSON.parse(raw) as ImageQueryRef)
                  setDraggingFrame(false)
                }}
              >
                Drop to use as image query
              </div>
            )}
          </div>
        )}
        {notice && (
          <div className="toast">
            <CheckIcon />
            {notice}
          </div>
        )}
      </>
    )

  return (
    <main className="retrieval-app">
      {basketUI}

      <section className="query-area">
        {/* Một icon mic DUY NHẤT cho cả sidebar (theo yêu cầu người dùng —
            trước đây mỗi ô Query/OCR/ASR tự có icon riêng, rối mắt). Bấm vào
            đây == Alt+M: thu vào đúng ô đang focus (toggleFocusedMic), dải
            chữ bên cạnh cho biết đang thu vào ô nào — ô đó cũng tự viền sáng
            lên (.mic-active) để không phải nhìn chữ mới biết.
            🗑 xoá giỏ cả team dời từ thanh kết quả sang ĐÂY (2026-09-16, theo
            yêu cầu người dùng) — tách khỏi cụm KIS/Q&A/TRAKE hay bấm liên tục
            để giảm rủi ro bấm nhầm một nút phá huỷ dữ liệu của cả 5 người.
            Cột trái vắng người qua lại hơn hẳn thanh kết quả bên phải. Nằm
            NGOÀI `{VOICE_OK && ...}` — phải luôn hiện bất kể trình duyệt có hỗ
            trợ mic hay không. */}
        <div className="mic-strip">
          {VOICE_OK && (
            <>
              <button
                type="button"
                className={`mic-strip-btn ${recording ? 'recording' : ''}`}
                title={
                  recording
                    ? 'Listening — click to stop'
                    : 'Click, then speak — fills the focused field'
                }
                onClick={toggleFocusedMic}
              >
                {recording ? <StopIcon /> : <MicIcon />}
              </button>
            </>
          )}
          <button
            type="button"
            className={`mic-strip-btn text ${autoTranslate ? 'active' : ''}`}
            title="Auto-translate & mix (Vietnamese + English): each query with diacritics is translated and blended with the original. ✨ still works when this is off."
            aria-pressed={autoTranslate}
            onClick={() => setAutoTranslate((v) => !v)}
          >
            VI+EN
          </button>
          <button
            type="button"
            className="mic-strip-btn text"
            title="Set the DRES evaluation ID (empty = auto-detect the ACTIVE one)"
            onClick={async () => {
              const cur = await api.dresEvaluation()
              const id = window.prompt('DRES evaluation ID (empty = auto)', cur.evaluation_id)
              if (id !== null) await api.setDresEvaluation(id)
            }}
          >
            EVAL
          </button>
          <button
            type="button"
            className={`mic-strip-btn text ${noteOpen ? 'active' : ''}`}
            title="Shared team note"
            aria-pressed={noteOpen}
            onClick={() => setNoteOpen((v) => !v)}
          >
            NOTE
          </button>
          <button
            type="button"
            className={`clear-team-basket-button ${confirmClearTeam ? 'confirm' : ''}`}
            onClick={clearAllTeamBaskets}
            title={
              confirmClearTeam
                ? 'Click again to permanently clear EVERYONE\'s basket'
                : `Clear basket for ALL team members (${KNOWN_USERS.join("/")}) — click twice`
            }
          >
            {confirmClearTeam ? 'Sure?' : <TrashIcon />}
          </button>
        </div>

        {noteOpen && (
          <textarea
            id="team-note"
            className="team-note"
            rows={2}
            value={note}
            placeholder="Note chung cho cả team"
            onChange={(e) => {
              const v = e.target.value
              setNote(v)
              window.clearTimeout(noteSave.current)
              noteSave.current = window.setTimeout(() => api.setNote(v), 500)
            }}
          />
        )}

        {/* Ô loại trừ: cùng khuôn hàng ảnh mẫu nhưng NGOÀI mọi `.query-row`
            (thả vào `.query-row` là thành ảnh mẫu), đầu cột trái ngay trên ô Query —
            cột này sticky nên cuộn kết quả tới đâu cũng thả được. */}
        <div
          className={`exclude-strip ${draggingFrame ? 'drop-ready' : ''} ${dragOverExclude ? 'drag-over' : ''}`}
          onDragOver={(e) => {
            if (!e.dataTransfer.types.includes('application/x-frame')) return
            e.preventDefault()
            setDragOverExclude(true)
          }}
          onDragLeave={() => setDragOverExclude(false)}
          onDrop={(e) => {
            const raw = e.dataTransfer.getData('application/x-frame')
            if (!raw) return
            e.preventDefault()
            setDragOverExclude(false)
            const { video_id, frame_idx } = JSON.parse(raw) as ImageQueryRef
            setExcludeRefs((cur) =>
              cur.some((x) => x.video_id === video_id && x.frame_idx === frame_idx)
                ? cur
                : [...cur, { video_id, frame_idx }],
            )
          }}
        >
          {excludeRefs.length === 0 ? (
            <span className="image-query-hint">Exclude (drag intro/logo frame here)</span>
          ) : (
            excludeRefs.map((f) => {
              const k = frameKey(f)
              const ex = exclusions[k]
              return (
                <span className={`image-query-chip exclude-chip ${excludePreview === k ? 'active' : ''}`} key={k}>
                  <img
                    src={api.imageUrl(f.video_id, f.frame_idx, 120)}
                    alt={k}
                    title={`${k} — click to see the least-similar frames it hides`}
                    onClick={() => setExcludePreview((v) => (v === k ? null : k))}
                  />
                  {ex && <b>−{ex.hidden}</b>}
                  <button
                    type="button"
                    title="Stop excluding"
                    onClick={() => {
                      setExcludeRefs((cur) => cur.filter((x) => frameKey(x) !== k))
                      setExcludePreview((v) => (v === k ? null : v))
                    }}
                  >
                    ×
                  </button>
                </span>
              )
            })
          )}
          {excludePreview && exclusions[excludePreview] && (
            <div className="exclude-preview">
              <div>
                {exclusions[excludePreview].edge.map(({ frame: e, score }) => (
                  <figure key={frameKey(e)} title={frameKey(e)}>
                    <img src={api.imageUrl(e.video_id, e.frame_idx, 240)} alt={frameKey(e)} />
                    <figcaption>{score.toFixed(3)}</figcaption>
                  </figure>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="structured-text-query">
          <div className="temporal-query-fields">
            {rows.map((r, i) => (
              <div
                className={`query-row ${draggingFrame && dragOverRow === i ? 'drag-over' : ''}`}
                key={i}
                onDragOver={(e) => {
                  if (!e.dataTransfer.types.includes('application/x-frame')) return
                  e.preventDefault()
                  setDragOverRow(i)
                }}
                onDragLeave={() => setDragOverRow((v) => (v === i ? null : v))}
                onDrop={(e) => {
                  const raw = e.dataTransfer.getData('application/x-frame')
                  if (!raw) return
                  e.preventDefault()
                  setDragOverRow(null)
                  addImageRefToRow(i, JSON.parse(raw) as ImageQueryRef)
                }}
              >
                {/* Ô Query và các ô gợi ý dùng CHUNG một khối: backend chấm
                    điểm chúng bình đẳng (soft_intersect), khác nhau chỉ là thụt
                    lề, nhãn và nút xoá. */}
                {r.lines.map((l, j) => {
                  const thuAm = Boolean(
                    recording && sameTarget(recording, { kind: 'line', row: i, line: j }),
                  )
                  const isLastLine = j === r.lines.length - 1
                  return (
                    <div className="query-line" key={j}>
                      <div className={`field-input-shell ${thuAm ? 'mic-active' : ''}`}>
                        <AutoGrowTextarea
                          id={j === 0 ? `query-row-${i}-main` : undefined}
                          value={l.text}
                          onChange={(v) => patchLine(i, j, { text: v })}
                          onKeyDown={(e) => {
                            if (e.key !== 'Enter' || e.shiftKey) return
                            e.preventDefault()
                            search()
                          }}
                          onFocus={() => onFieldFocus({ kind: 'line', row: i, line: j })}
                          placeholder={j > 0 ? 'Detail' : 'Query'}
                        />
                        {/* ✨ dịch ĐÚNG ô này sang tiếng Anh bằng model dịch tại chỗ */}
                        <button
                          type="button"
                          className="rewrite-btn"
                          disabled={l.loading || !l.text.trim()}
                          title="Translate to English (local model) — click a sentence to fill this box"
                          onClick={async () => {
                            patchLine(i, j, { loading: true })
                            try {
                              const d = await api.rewrite(l.text.trim())
                              patchLine(i, j, { variants: d.queries, loading: false })
                              if (!d.queries.length) flash("Translation failed — model may not be loaded")
                            } catch {
                              patchLine(i, j, { loading: false })
                              flash('Translation call failed')
                            }
                          }}
                        >
                          {l.loading ? '...' : <SparkleIcon />}
                        </button>
                        {j > 0 && (
                          <button
                            type="button"
                            className="hint-remove"
                            title="Delete this hint"
                            onClick={() => {
                              // Xoá ô đang thu (hoặc ô đứng trước nó) làm chỉ số
                              // lệch -> chữ rơi sang ô khác. Dừng micro trước.
                              stopVoiceIfRecording(
                                (rec) => rec.kind === 'line' && rec.row === i && rec.line >= j,
                              )
                              patchRow(i, { lines: r.lines.filter((_, k) => k !== j) })
                            }}
                          >
                            ×
                          </button>
                        )}
                        {/* Xoá CẢ giai đoạn — chỉ ở ô Query (j===0), cùng
                            khuôn/màu với × xoá "Detail" (`.hint-remove`) ngay
                            trên, không phải style nổi tối màu như trước (theo
                            phản hồi người dùng "che mất nút kia, màu không ăn
                            nhập") — chỉ khác class để phân biệt hành động lớn
                            hơn (xoá cả stage) khỏi hành động nhỏ (xoá 1 câu). */}
                        {j === 0 && rows.length > 1 && (
                          <button
                            type="button"
                            className="stage-remove"
                            title="Delete this stage"
                            onClick={() => {
                              // 'row' in rec: bắt cả micro đang thu ở ô
                              // OCR/ASR của giai đoạn bị xoá, không chỉ Query.
                              stopVoiceIfRecording((rec) => 'row' in rec && rec.row >= i)
                              setRows((c) => c.filter((_, k) => k !== i))
                            }}
                          >
                            ×
                          </button>
                        )}
                        {/* "+" gọn — thêm một câu nữa tả CÙNG cảnh này (khác
                            "+ Stage": không phải mốc thời gian mới). Chỉ hiện
                            ở dòng cuối, ngay cạnh chỗ đang gõ, không còn là
                            một khối riêng bên dưới toàn bộ danh sách câu. */}
                        {isLastLine && (
                          <button
                            type="button"
                            className="add-hint-icon"
                            title="Add another sentence for this same scene. Each is searched independently then merged — frames matching more parts rank higher"
                            onClick={() => patchRow(i, { lines: [...r.lines, emptyLine()] })}
                          >
                            +
                          </button>
                        )}
                      </div>

                      {translations[l.text.trim()] && (
                        <div className="auto-translation" title="Blended into this query's search vector">
                          EN: {translations[l.text.trim()]}
                        </div>
                      )}

                      {l.variants.length > 0 && (
                        <div className="variant-picker">
                          {l.variants.map((v, vi) => (
                            <button
                              key={vi}
                              type="button"
                              className={l.text.trim() === v ? 'active' : ''}
                              title={`Click to fill the box with: ${v}`}
                              // Điền vào ô, KHÔNG tự tìm — người dùng còn sửa
                              // tiếp rồi mới bấm Tìm kiếm.
                              onClick={() => patchLine(i, j, { text: v })}
                            >
                              {v}
                            </button>
                          ))}
                          <small>click a sentence to fill the box, editable before search</small>
                        </div>
                      )}
                    </div>
                  )
                })}

                <FilterLine
                  id={`ocr-row-${i}`}
                  value={r.ocr}
                  onChange={(v) => patchRow(i, { ocr: v })}
                  onEnter={search}
                  onFocus={() => onFieldFocus({ kind: 'ocr', row: i })}
                  placeholder="OCR"
                  recording={Boolean(
                    recording && sameTarget(recording, { kind: 'ocr', row: i }),
                  )}
                />
                <FilterLine
                  id={`asr-row-${i}`}
                  value={r.asr}
                  onChange={(v) => patchRow(i, { asr: v })}
                  onEnter={search}
                  onFocus={() => onFieldFocus({ kind: 'asr', row: i })}
                  placeholder="ASR"
                  recording={Boolean(
                    recording && sameTarget(recording, { kind: 'asr', row: i }),
                  )}
                />
                <div className="row-filters-half">
                  <ObjectPicker
                    id={`video-row-${i}`}
                    selected={r.videoIds}
                    classes={videoOptions}
                    onChange={(ids) => patchRow(i, { videoIds: ids })}
                    placeholder="Video"
                    onEnter={search}
                    onFocusField={() => onVideoFieldFocus(i)}
                  />
                </div>

                {/* Ảnh mẫu — không có khung "kéo vào đây" riêng (theo yêu cầu
                    người dùng): thả TRỰC TIẾP vào bất kỳ đâu trong stage này,
                    xem onDrop ở .query-row. Hàng này chỉ HIỂN THỊ chip đã có
                    (hoặc gợi ý mờ khi trống), cùng khuôn cao/viền như OCR/ASR
                    để cả stage đọc như MỘT danh sách filter đồng nhất. */}
                <div className="image-query-row">
                  {r.imageRefs.length === 0 ? (
                    <span className="image-query-hint">Image (drag frame here)</span>
                  ) : (
                    r.imageRefs.map((f, fi) => (
                      <span className="image-query-chip" key={frameKey(f)}>
                        <img src={api.imageUrl(f.video_id, f.frame_idx, 120)} alt={`${f.video_id} ${f.frame_idx}`} />
                        <button type="button" onClick={() => removeImageRefFromRow(i, fi)} title="Remove">
                          ×
                        </button>
                      </span>
                    ))
                  )}
                </div>
              </div>
            ))}
            <div className="stage-actions">
              <button onClick={() => setRows((c) => [...c, emptyRow()])}>+ Stage</button>
            </div>
          </div>

          <div className="query-actions">
            <button className="run-search" onClick={search} disabled={loading}>
              {loading ? 'Searching...' : <><BoltIcon /> Search</>}
            </button>
            <button
              className="clear-all"
              onClick={clearAll}
              title="Clear Query, rewrite, OCR, ASR, Object, Video, results, and all search options"
            >
              ✕ Clear
            </button>
            {/* Ô này LÀ khoá giỏ. Trùng tên nhau là dùng chung một giỏ và ghi
                đè nhau, nên để ngay cạnh nút tìm cho thấy mình đang giữ giỏ nào. */}
            <label className="toggle-line">
              User
              <input
                value={user}
                onChange={(e) => setUser(e.target.value)}
                title="Your name — the answer basket is separate per name. Same name means a shared basket"
              />
            </label>
          </div>

          {error && (
            <div className="filter-panel error-panel">
              <span>{error}</span>
            </div>
          )}
        </div>
      </section>

      <section className={`results-area ${loading ? 'is-loading' : ''}`}>
        {loading && <div className="loading-line" />}

        {/* Dải hoạt động của team — ĐỘC LẬP với kết quả tìm hiện tại, và từ
            2026-08-21 là nơi DUY NHẤT để nộp DRES (giỏ hàng popover đã bỏ).
            Click một ảnh mở Inspector y hệt bấm một kết quả tìm bình thường. */}
        {teamPicks.entries.length > 0 && (
          <div className="team-strip">
            <div className="team-strip-row">
              {/* Một khuôn DUY NHẤT cho cả KIS/QA lẫn TRAKE: header (tên +
                  hành động cho CẢ khối) + .chain-frames (từng ảnh riêng) —
                  tái dùng nguyên .chain-row của chainCard ở lưới kết quả
                  chính, không bịa layout mới. KIS/QA là trường hợp 1 ảnh của
                  cùng khuôn đó, không phải một dạng thẻ khác.

                  MỘT `.map()` duy nhất trên `entries` (đã sắp theo `added_at`
                  giảm dần, mới nhất trước) — không phải kisQa rồi trakeGroups
                  nối tiếp như trước (2026-09-15, theo yêu cầu người dùng
                  "muốn hiện theo thời gian, đang theo thứ tự theo người"):
                  DOM phải theo
                  ĐÚNG thứ tự entries thì mới interleave được 2 loại card
                  theo thời gian thật, tách map ra sẽ luôn ra "mọi kisQa rồi
                  mới tới mọi trake" bất kể thời gian. */}
              {teamPicks.entries.map((e, idx) => {
                if (e.kind === 'kisqa') {
                  const p = e.p
                  return (
                    <article
                      key={`kq${idx}`}
                      className={`chain-row team-strip-item ${p.submitted ? 'pick-submitted' : ''} ${verdictOf(p.frame.video_id, p.frame.frame_idx) ? VERDICT_BADGE[verdictOf(p.frame.video_id, p.frame.frame_idx)!.verdict].cls : ''}`}
                    >
                      <header>
                        <b>{p.user}</b>
                        {!verdictOf(p.frame.video_id, p.frame.frame_idx) && p.submitted && <SubmittedTag />}
                        <div className="chain-row-actions">
                                                  <QuickSubmitButton
                              task={task}
                              onSubmit={(answer) => directSubmit(p.frame.video_id, p.frame.frame_idx, answer)}
                            />
                          <button
                            className="select-button team-remove-chain"
                            title={`Remove ${p.user}'s pick`}
                            onClick={() =>
                              api.basket
                                .removeItem(p.user, { video_id: p.frame.video_id, frame_idx: p.frame.frame_idx })
                                .then(reloadAllBaskets)
                                .catch(() => {})
                            }
                          >
                            <XIcon />
                          </button>
                        </div>
                      </header>
                      <div className="chain-frames">
                        {(() => {
                          const v = verdictOf(p.frame.video_id, p.frame.frame_idx)
                          return (
                        <article
                          className={`result-card ${p.dup ? `dup-${p.dup}` : ''} ${v ? VERDICT_BADGE[v.verdict].cls : ''}`}
                          onClick={() => openInspect(p.frame)}
                          title={
                            v
                              ? `${VERDICT_BADGE[v.verdict].label} — by ${v.user}`
                              : p.dup === 'frame'
                                ? 'Same video AND frame as another pick'
                                : p.dup === 'video'
                                  ? 'Same video as another pick'
                                  : 'Click to browse source frames around here'
                          }
                          {...frameDragProps(p.frame)}
                        >
                          <ZoomButton onZoom={() => setZoomed({ frame: p.frame, stage: 0, chain: -1 })} />
                          <FrameImage frame={p.frame} alt={`${p.frame.video_id} ${p.frame.frame_idx}`} />
                          <div className="card-meta">
                            <b>{p.frame.video_id}</b>
                            <span>{p.frame.frame_idx}</span>
                          </div>
                        </article>
                          )
                        })()}
                      </div>
                    </article>
                  )
                }
                const g = e.g
                const filled = g.stages.filter((f) => f != null).length
                // Stage phải điền liền từ đầu: có khung trống nằm trước khung đã điền thì chưa nộp được.
                const gap = g.stages.some((f, i) => f == null && g.stages.slice(i + 1).some((x) => x != null))
                return (
                  <article
                    key={`tk${g.user}-${g.chainIdx}`}
                    className={`chain-row team-strip-item ${g.submitted ? 'pick-submitted' : ''} ${chainVerdict(g.stages) ? VERDICT_BADGE[chainVerdict(g.stages)!.verdict].cls : ''}`}
                  >
                    <header>
                      <b>
                        {g.user} <span>{g.video_id}</span>
                      </b>
                      {!chainVerdict(g.stages) && g.submitted && <SubmittedTag />}
                      <div className="chain-row-actions">
                        <button
                          className="submit-dres-button"
                          disabled={filled === 0 || gap}
                          title={
                            gap
                              ? 'Fill stages in order — an empty stage sits before a filled one'
                              : `Submit ${g.user}'s chain to DRES — empty trailing slots are skipped`
                          }
                          onClick={() => submitTeamChain(g.user, g.chainIdx)}
                        >
                          <RocketIcon />
                        </button>
                        <button
                          className="select-button team-remove-chain"
                          title={`Remove ${g.user}'s whole chain`}
                          onClick={() => removeWholeChain(g.user, g.chainIdx)}
                        >
                          <XIcon />
                        </button>
                      </div>
                    </header>
                    <div className="chain-frames">
                      {g.stages.map((f, si) => {
                        const v = f ? verdictOf(f.video_id, f.frame_idx) : undefined
                        return (
                        <article
                          key={si}
                          className={`result-card ${g.dup[si] ? `dup-${g.dup[si]}` : ''} ${v ? VERDICT_BADGE[v.verdict].cls : ''}`}
                            onClick={() => {
                              if (f) return openInspect(f)
                              // Khung trống: mở soi ở giai đoạn đã điền gần nhất (cùng video) để chọn frame cho đúng vị trí này.
                              setEditing({ kind: 'basket-stage', owner: g.user, chainIdx: g.chainIdx, stage: si })
                              openInspect(g.stages.find((x) => x != null)!)
                            }}
                          title={v ? `${VERDICT_BADGE[v.verdict].label} — by ${v.user}` : undefined}
                          {...(f ? frameDragProps(f) : {})}
                        >
                          {f ? (
                            <>
                              <ZoomButton onZoom={() => setZoomed({ frame: f, stage: si, chain: -1 })} />
                              <FrameImage frame={f} alt={`stage ${si + 1}`} />
                              <div className="card-meta">
                                <b>Stage {si + 1}</b>
                                <span>{f.frame_idx}</span>
                              </div>
                              <div className="card-actions">
                                {/* Ai cũng sửa được giai đoạn của bất kỳ ai — ghi thẳng vào giỏ của `g.user`. */}
                                <button
                                  className="select-button"
                                  title={`Browse and re-pick a frame for ${g.user}'s stage ${si + 1}`}
                                  onClick={(e) => {
                                    e.stopPropagation()
                                    setEditing({ kind: 'basket-stage', owner: g.user, chainIdx: g.chainIdx, stage: si })
                                    openInspect(f)
                                  }}
                                >
                                  <PencilIcon />
                                </button>
                                <button
                                  className="select-button"
                                  title={`Clear ${g.user}'s stage ${si + 1} (other stages stay)`}
                                  onClick={(e) => {
                                    e.stopPropagation()
                                    api.basket.removeChainStage(g.user, g.chainIdx, si).then(reloadAllBaskets).catch(() => {})
                                  }}
                                >
                                  <XIcon />
                                </button>
                                {/* Nộp NGAY một mình frame này (bỏ qua cả chuỗi) — giống
                                    hệt nút 🚀 trên mỗi giai đoạn ở chainCard lưới kết quả
                                    chính; ở TRAKE nộp thẳng `TR-<video>-<frame>`. Ai cũng bấm được, không riêng
                                    chính chủ — cùng luật với 🚀/× ở header. */}
                                  <QuickSubmitButton
                                    task={task}
                                    onSubmit={(answer) => directSubmit(f.video_id, f.frame_idx, answer)}
                                  />
                              </div>
                            </>
                          ) : (
                            <div className="team-chain-stage-empty" title="Click to pick a frame for this stage">
                              + S{si + 1} · pick frame
                            </div>
                          )}
                        </article>
                        )
                      })}
                      {g.stages.length < trakeMaxSlots && (
                        <button
                          className="team-chain-stage-reveal"
                          title={`Open one more empty stage for ${g.user}'s chain (max ${trakeMaxSlots})`}
                          onClick={() => revealTrakeStage(g.user, g.chainIdx)}
                        >
                          +
                        </button>
                      )}
                    </div>
                  </article>
                )
              })}
            </div>
          </div>
        )}

        <div className="stage-tabs">
          <button className="active">{comparison ? 'ASR comparison' : `${ASR_LABELS[responseMode]} · ${chains.length} results / ${total}`}</button>
          <label className="asr-mode-select">ASR ranking
            <select aria-label="ASR ranking" value={asrSelection} onChange={e => setAsrSelection(e.target.value as AsrMode | 'all')}>
              {[...ASR_MODES, 'all' as const].map(mode => <option key={mode} value={mode}>{ASR_LABELS[mode]}</option>)}
            </select>
          </label>
          {/* "Nộp theo" — chuyển từ panel giỏ lên đây (2026-08-20, theo yêu
              cầu người dùng), cùng hàng với số kết quả. Vẫn ĐÚNG MỘT nơi ghi
              (`changeTask`), giỏ không còn dựng lại control này nữa. */}
          <div className="model-switch stage-task-switch">
            {TASKS.map((t) => (
              <button
                key={t.key}
                className={task === t.key ? 'active' : ''}
                onClick={() => changeTask(t.key)}
                title={`Answer format for ${t.label} — keeps everything you've already picked`}
              >
                {t.label}
              </button>
            ))}
          </div>
          {/* Chỉ HIỆN gợi ý, không tự bấm hộ (bỏ auto-sync 2026-09-04, xem
              cảnh báo tại khai báo `dresTask` — tự bấm hộ từng khoá luôn
              đường chuyển tay khi DRES đang mở một task khác định dạng
              đang chọn). Hiện cả khi `dresTask.kind` khớp KIS/QA/TRAKE lẫn
              khi null (taskGroup lạ, không suy ra được) — người dùng luôn
              cần biết DRES đang mở gì để tự quyết có đổi hay không. */}
          {dresTask && dresTask.kind !== task && (
            <span
              className="dres-task-hint"
              title={
                dresTask.kind
                  ? `DRES is running "${dresTask.name}" (${dresTask.kind.toUpperCase()}) — click ${dresTask.kind.toUpperCase()} above to match`
                  : `DRES is running "${dresTask.name}" — unknown format, check manually`
              }
            >
              DRES: {dresTask.name}
              {dresTask.kind ? ` (${dresTask.kind.toUpperCase()})` : ''}
            </span>
          )}
          <button
            className={`group-toggle ${groupByVideo ? 'active' : ''}`}
            disabled={comparison !== null}
            onClick={() => setGroupByVideo((v) => !v)}
            title="One block per video. Multiple stages lay out as a matrix: row = stage, column = a candidate chain"
          >
            Group by video
          </button>
        </div>

        {comparison ? (
          <div className="asr-compare-scroll" role="region" aria-label="ASR ranking comparison" tabIndex={0}>
            <div className="asr-compare-grid">
              {columnRanges.map(range => (
                <header className="asr-compare-header" key={`${range.mode}-header`}>
                  <b>{ASR_LABELS[range.mode]}</b>
                </header>
              ))}
              {Array.from({ length: comparisonRankCount }, (_, rank) => columnRanges.map(range => {
                const ci = range.start + rank
                const chain = ci < range.end ? chains[ci] : null
                // Nhập tay theo mode + danh tính frame, không lấy transcript từ API.
                const transcriptKey = chain ? `${range.mode}:${chain.frames.map(frameKey).join(',')}` : ''
                return (
                  <div className="asr-compare-cell" key={`${range.mode}-${rank}`}>
                    {chain ? (
                      <>
                        {chainCard(chain, ci)}
                        <textarea
                          className="asr-compare-transcript"
                          aria-label={`${ASR_LABELS[range.mode]} transcript ${rank + 1}`}
                          placeholder="Transcript…"
                          rows={3}
                          value={comparisonTranscripts[transcriptKey] ?? ''}
                          onChange={e => setComparisonTranscripts(previous => ({ ...previous, [transcriptKey]: e.target.value }))}
                        />
                      </>
                    ) : <span className="asr-compare-empty">—</span>}
                  </div>
                )
              }))}
            </div>
          </div>
        ) : groupByVideo ? (
          <div className="video-group-list">
            {videoGroups.map((group) => {
              // Mọi chuỗi của một video có ĐÚNG N frame (align_video loại video
              // thiếu dù một giai đoạn), nên xếp chúng cạnh nhau là tự thành ma
              // trận thẳng hàng: quét ngang một hàng = so mọi ứng viên của cùng
              // một giai đoạn.
              const nStages = group[0].chain.frames.length
              return (
                <article
                  className={`chain-row video-row ${teamTaken[group[0].chain.video_id] ? 'team-dup-video' : ''}`}
                  key={group[0].chain.video_id}
                  title={
                    teamTaken[group[0].chain.video_id]
                      ? `Also in ${teamTaken[group[0].chain.video_id].join(', ')}'s basket`
                      : undefined
                  }
                >
                  <header>
                    <span>{group[0].chain.video_id}</span>
                  </header>
                  {nStages > 1 ? (
                    // Không có cột nhãn riêng: mỗi ô frame của chainCard đã tự
                    // mang nhãn "Giai đoạn i" trong card-meta. Thêm gutter là
                    // thêm một cây DOM thứ hai phải căn thẳng hàng bằng chiều
                    // cao cố định — hỏng ngay khi một meta xuống hai dòng.
                    <div className="video-matrix">
                      {group.map(({ chain, ci }) => chainCard(chain, ci))}
                    </div>
                  ) : (
                    <div className="chain-frames">
                      {group.map(({ chain, ci }) => frameCard(chain, ci, false))}
                    </div>
                  )}
                </article>
              )
            })}
          </div>
        ) : (
          <div className="chain-list">{chains.map(chainCard)}</div>
        )}

        {/* Chỉ để DUYỆT tìm ảnh đúng khi nó rớt ngoài top 100 — hạng đó không
            bao giờ tính điểm (xem `runSearch`/`loadMore`), nên ẩn hẳn nút này
            nếu không còn gì thêm để xem. */}
        {chains.length > 0 && (comparison ? columnRanges.some(r => r.end - r.start < comparison.results[r.mode].total) : chains.length < total) && (
          <button className="load-more-button" onClick={loadMore} disabled={loading}>
            {loading ? 'Loading…' : comparison ? 'Load 100 more per method (past top 100)' : `Load 100 more (${total - chains.length} left, past top 100 — won't score)`}
          </button>
        )}
      </section>

      {zoomed && (
        <ZoomView
          videoId={zoomed.frame.video_id}
          frameIdx={zoomed.frame.frame_idx}
          onClose={() => setZoomed(null)}
          onSelect={() => (task === 'trake' ? addTrakeFrame(zoomed.frame) : setKisQaItem(zoomed.frame))}
          task={task}
          onDirectSubmit={(answer) => directSubmit(zoomed.frame.video_id, zoomed.frame.frame_idx, answer)}
          ocrQuery={usedRows()[zoomed.stage]?.ocr}
          asrQuery={usedRows()[zoomed.stage]?.asr}
          captionQuery={rowsQueryText(usedRows().slice(zoomed.stage, zoomed.stage + 1))}
          onUseAsImageQuery={() => {
            addImageRefToRow(Math.min(zoomed.stage, rows.length - 1), zoomed.frame)
            setZoomed(null)
          }}
        />
      )}

      {notice && (
        <div className="toast">
          <CheckIcon />
          {notice}
        </div>
      )}
    </main>
  )
}
