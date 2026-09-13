import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import Hls from 'hls.js'

import {
  api,
  frameToTime,
  KNOWN_USERS,
  loadUser,
  saveUser,
  withTaskSuffix,
  type BasketCandidate,
  type BasketItem,
  type Chain,
  type Filters,
  type FrameRef,
  type TaskKind,
  type Verdict,
} from './api'
import { BoltIcon, CartIcon, CheckIcon, FilmIcon, MicIcon, PencilIcon, RocketIcon, SearchIcon, SparkleIcon, StopIcon, XIcon } from './icons'
import Round1Panel from './Round1Panel'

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
}

const emptyLine = (): QueryLine => ({ text: '', variants: [], loading: false })

const emptyRow = (): Row => ({
  lines: [emptyLine()],
  ocr: '',
  asr: '',
  videoIds: [],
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
  rowQueries(r).length > 0 || !!r.ocr.trim() || !!r.asr.trim() || r.videoIds.length > 0

/** Các TẬP video của batch1, gộp theo chủ đề. Tên chủ đề KHÔNG có trong DB
 *  (`GET /videos` chỉ trả `L21_V001`…) nên phải chép cứng ở đây — nhưng SỰ TỒN
 *  TẠI của một tập vẫn do dữ liệu quyết định, xem `videoSetOptions`: tập nào
 *  chưa ingest video nào thì không hiện trong ô chọn.
 *
 *  `label` chính là giá trị lưu trong `Row.videoIds` (ObjectPicker lưu đúng
 *  chuỗi nó hiển thị) — nên nó vừa là nhãn vừa là khoá tra ngược ở
 *  `expandVideoIds`. Không cần parse gì từ chuỗi hiển thị. */
const VIDEO_SETS: { label: string; prefixes: string[] }[] = [
  { label: 'bản tin (L21, L22)', prefixes: ['L21', 'L22'] },
  { label: 'đua xe đạp (L23)', prefixes: ['L23'] },
  { label: 'lân (L24)', prefixes: ['L24'] },
  { label: 'bài giảng (L25)', prefixes: ['L25'] },
  { label: 'nấu ăn (L26)', prefixes: ['L26'] },
  { label: 'du lịch (L27)', prefixes: ['L27'] },
  { label: 'vlog nhà thơ Trương Chí Hùng (L28)', prefixes: ['L28'] },
  { label: 'đôi mắt Mekong (L29)', prefixes: ['L29'] },
  { label: 'cuộc thi năng lượng tích cực (L30)', prefixes: ['L30'] },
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
    return set ? all.filter((v) => set.prefixes.some((p) => v.startsWith(p + '_'))) : [s]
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
      .filter((c) => !selected.includes(c) && (!q || noAccent(c).includes(q)))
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
}: {
  frame: FrameRef
  alt: string
  priority?: boolean
}) {
  return (
    <img
      className="result-image"
      loading={priority ? 'eager' : 'lazy'}
      fetchPriority={priority ? 'high' : 'auto'}
      src={api.imageUrl(frame.video_id, frame.frame_idx, GRID_THUMB_WIDTH)}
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
    <span className="submitted-tag" title="Đã nộp lên DRES">
      ✅ đã nộp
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

/** Nhãn nhỏ trên góc một card đã có phán quyết DRES — chỉ đúng frame đã NỘP,
 *  không lan sang video/frame khác (theo yêu cầu người dùng: video có thể
 *  không liên hệ, chỉ khoảng frame mới quyết định đúng/sai của KIS). */
function VerdictTag({ v }: { v: Verdict }) {
  const b = VERDICT_BADGE[v.verdict]
  return (
    <span className={`verdict-tag ${b.cls}`} title={`${b.label} — nộp bởi ${v.user}`}>
      {b.icon} {b.label}
    </span>
  )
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
 *  sự gửi. Ẩn ở TRAKE — một frame lẻ không nói được nó thuộc giai đoạn nào,
 *  giống lý do ⚡ cũng ẩn ở đó. */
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

  if (task === 'trake') return null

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
  onClose,
  onSelect,
  task,
  onDirectSubmit,
  ocrQuery,
  asrQuery,
}: {
  videoId: string
  frameIdx: number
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
}) {
  // null = đang tải, 'error' = fetch lỗi (thường là 404 — frame không phải
  // keyframe nên không có trong Mongo `frames`, xem AGENTS.md §3.3), object =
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
          <img src={api.imageUrl(videoId, frameIdx)} alt={`frame ${frameIdx}`} />
          <div className="zoom-actions">
            {onSelect && (
              <button className="select-button quick-submit" onClick={onSelect}>
                <BoltIcon />
                <b>Select this frame</b>
              </button>
            )}
            {task && onDirectSubmit && <QuickSubmitButton task={task} onSubmit={onDirectSubmit} />}
            <button className="zoom-close" onClick={onClose}>
              Close <kbd>Esc</kbd>
            </button>
          </div>
        </div>
        <aside className="zoom-asr">
          <section className="zoom-text-block">
            <h4>OCR</h4>
            {info === 'error' || (info && !info.ocr_api && !info.ocr_text) ? (
              <em>No OCR for this moment</em>
            ) : (
              <p>{info ? highlightMatch(info.ocr_api || info.ocr_text, ocrQuery || '') : ''}</p>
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

// ── Trang soi frame ──────────────────────────────────────────────────────

function ShotViewer({
  frame,
  onClose,
  onSubmitFrame,
  task,
  onQuickSubmit,
  ocrQuery,
  asrQuery,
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
  const [step, setStep] = useState(10)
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
  const videoRef = useRef<HTMLVideoElement>(null)
  // Vị trí cuộn của lưới keyframe, giữ qua lượt đi xuống mức 'neighbors' rồi
  // quay lại — đổi `view` là unmount cả lưới, trình duyệt tự đưa về đầu trang.
  const kfScroll = useRef(0)
  // src cố định theo video_id — đổi src mỗi lần đổi focus buộc trình duyệt tải
  // lại nguyên file mp4 (đo được đây là nguyên nhân chính gây lag khi soi frame).
  // Đổi khoảnh khắc bằng cách seek currentTime thay vì đổi src: cùng một kết nối
  // Range nên chỉ tải thêm vài chục KB thay vì tải lại từ đầu.
  const videoSrc = useMemo(() => api.videoUrl(frame.video_id, frame.frame_idx / 25), [frame.video_id])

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

  // Bật/tắt video đổi số cột của lưới -> trang ngắn/dài lại. Giữ nguyên chỗ
  // đang xem thay vì để trình duyệt kéo về đầu.
  useKeepScroll([showVideo])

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
      // Đang phóng to thì Esc chỉ đóng ảnh phóng. Ở mức 'neighbors' thì Esc lùi
      // về mức 'keyframes' trước, bấm Esc lần nữa (hoặc Quay lại) mới thoát hẳn.
      if (e.key === 'Escape') {
        if (zoomed !== null) setZoomed(null)
        else if (view === 'neighbors') setView('keyframes')
        else onClose()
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
  }, [view, focused, neighbors.length, kfFocused, keyframes, enterNeighbors, onClose, submit, zoomed])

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

  // Nạp nguồn video khi thẻ <video> gắn vào DOM (bấm "Xem video") hoặc đổi
  // video_id. HLS (bộ build sẵn) ưu tiên vì trình duyệt chỉ tải segment quanh
  // vị trí đang xem; hls.js cho trình duyệt không hỗ trợ HLS gốc (Chrome/
  // Firefox), Safari dùng thẳng vì đã hỗ trợ native. Video chưa có trong bộ
  // HLS (hls.js báo lỗi fatal ngay ở manifest) thì lùi về mp4 nguyên file cũ.
  useEffect(() => {
    const el = videoRef.current
    if (!showVideo || !el) return
    const hlsSrc = api.hlsUrl(frame.video_id)
    let hls: Hls | null = null
    if (Hls.isSupported()) {
      hls = new Hls()
      hls.on(Hls.Events.ERROR, (_evt, data) => {
        if (data.fatal) {
          hls?.destroy()
          hls = null
          el.src = videoSrc
        }
      })
      hls.loadSource(hlsSrc)
      hls.attachMedia(el)
    } else if (el.canPlayType('application/vnd.apple.mpegurl')) {
      el.src = hlsSrc
    } else {
      el.src = videoSrc
    }
    return () => {
      hls?.destroy()
    }
  }, [showVideo, frame.video_id, videoSrc])

  // Tua tới đúng khoảnh khắc đang xem. Chạy cả lúc vừa bấm "Xem video" (thẻ
  // <video> mới gắn vào) lẫn mỗi lần đổi frame đang chọn.
  useEffect(() => {
    const el = videoRef.current
    if (!showVideo || !el) return
    const idx = view === 'neighbors' ? neighbors[focused]?.frame_idx : keyframes[kfFocused]?.frame_idx
    el.currentTime = (idx ?? center) / (fps || 25)
  }, [showVideo, focused, neighbors, keyframes, kfFocused, fps, center, view])

  // Nút 🎬: video là thứ phải tự bấm mới hiện, ở CẢ hai mức soi. Nó tua sẵn tới
  // frame đang xem nên bấm xong là đúng khoảnh khắc, không phải tự dò.
  const videoToggle = (
    <button
      className={`video-toggle-btn ${showVideo ? 'view-shot' : ''}`}
      onClick={() => setShowVideo((v) => !v)}
      title="Open source video, seeked to the current frame"
    >
      <FilmIcon /> {showVideo ? 'Hide video' : 'Show video'}
    </button>
  )

  const videoAside = showVideo && (
    <aside className="shot-video">
      <video ref={videoRef} controls />
      <small>
        {frame.video_id} ·{' '}
        {frameToTime(
          (view === 'neighbors' ? neighbors[focused]?.frame_idx : keyframes[kfFocused]?.frame_idx) ??
            center,
          fps,
        )}
      </small>
    </aside>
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

          <div className={`shot-body ${showVideo ? '' : 'no-video'}`}>
            {videoAside}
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
                  >
                    <ZoomButton onZoom={() => setZoomed(k.frame_idx)} />
                    <FrameImage frame={{ ...frame, frame_idx: k.frame_idx }} alt={`keyframe ${k.frame_idx}`} />
                    <div className="card-meta">
                      <b>{k.frame_idx}</b>
                      <span>{frameToTime(k.frame_idx, fps)}</span>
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

          <div className={`shot-body ${showVideo ? '' : 'no-video'}`}>
            {videoAside}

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
                  >
                    <ZoomButton onZoom={() => setZoomed(n.frame_idx)} />
                    <FrameImage
                      frame={{ ...frame, frame_idx: n.frame_idx }}
                      alt={`frame ${n.frame_idx}`}
                    />
                    <div className="card-meta">
                      <b>{n.frame_idx}</b>
                      <span>{frameToTime(n.frame_idx, fps)}</span>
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
          onClose={() => setZoomed(null)}
          onSelect={() => pick(zoomed)}
          ocrQuery={ocrQuery}
          asrQuery={asrQuery}
        />
      )}
    </>
  )
}

// ── Icon mở panel Sơ tuyển (CSV) — giỏ DRES đã bỏ, xem team-strip ─────────

function BasketTrigger({ label, open, onToggle }: { label: string; open: boolean; onToggle: () => void }) {
  return (
    <button className={`basket-trigger ${open ? 'active' : ''}`} onClick={onToggle} aria-label="Answer basket">
      <CartIcon />
      {label && <span className="basket-badge">{label}</span>}
    </button>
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

  // ── Nộp Sơ Tuyển (CSV) ────────────────────────────────────────────────
  // Trục ĐỘC LẬP với giỏ DRES: chỉ quyết định nút chọn trên lưới kết quả ghi
  // vào đâu và panel hiện cái gì. Hai đường dữ liệu không giao nhau, nên gỡ
  // tính năng chỉ cần xoá khối này + Round1Panel.tsx (xem spec 2026-08-20).
  const [round1Mode, setRound1Mode] = useState(false)
  const [round1Token, setRound1Token] = useState(0)

  /** Thêm một frame (kis/qa) hoặc cả chuỗi (trake) vào CUỐI danh sách sơ tuyển
   *  — rank do backend tự gán, UI không bao giờ tự tính thứ tự. */
  const round1Add = async (row: {
    video_id: string
    frame_idx?: number
    frame_ids?: number[]
  }) => {
    try {
      const r = await api.round1.addRow(user, row)
      setRound1Token((t) => t + 1)
      flash(
        r.duplicate
          ? 'This row is already in the list'
          : `Added — ${r.list.rows.length}/100 rows`,
      )
    } catch (e) {
      flash(String(e))
    }
  }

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

  const [chains, setChains] = useState<Chain[]>([])
  // 1 giai đoạn: nhóm các chain 1-frame theo video, mỗi video một dòng cuộn
  // ngang. >=2 giai đoạn: ma trận, hàng = giai đoạn, cột = một chuỗi ứng viên
  // của video đó.
  const [groupByVideo, setGroupByVideo] = useState(false)
  // "Gom theo video" đổi hẳn cách bày kết quả (lưới ô vuông <-> các dòng cuộn
  // ngang) nên chiều cao trang đổi theo. Giữ nguyên chỗ đang xem.
  useKeepScroll([groupByVideo])
  // Giai đoạn đang sửa tay khi ShotViewer đang mở: 'chain' sửa một mắt xích
  // trong bản xem trước (chưa vào giỏ), 'basket-stage' sửa trực tiếp giai đoạn
  // đã có trong giỏ (đáp án cuối cùng).
  const [editing, setEditing] = useState<
    { kind: 'chain'; chain: number; stage: number } | { kind: 'basket-stage'; stage: number } | null
  >(null)
  const [total, setTotal] = useState(0)
  // Chỉ số chuỗi đang nộp thẳng lên DRES, null = không nộp gì.
  const [chainSubmitting, setChainSubmitting] = useState<number | null>(null)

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
  const [zoomed, setZoomed] = useState<{ frame: FrameRef; stage: number } | null>(null)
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
  const [basketOpen, setBasketOpen] = useState(false)
  // Frame đang phóng to TỪ TRONG team-strip (🔍) — state riêng chứ không dùng
  // chung `zoomed` của lưới kết quả: team-strip nổi trên MỌI màn (kể cả trang
  // soi frame), mà `zoomed` chỉ được render ở nhánh danh sách kết quả.
  const [basketZoom, setBasketZoom] = useState<BasketCandidate | null>(null)
  // Giỏ của TẤT CẢ KNOWN_USERS — dùng chung cho team picks (global shared state).
  // Mọi người đều thấy giống nhau và đều có thể thao tác (xóa, submit).
  const [allBaskets, setAllBaskets] = useState<
    Record<string, { task_type: TaskKind; item: BasketItem | null; items: BasketCandidate[] }>
  >({})
  const [videoIds, setVideoIds] = useState<string[]>([])
  /** Lựa chọn của ô Video: các TẬP trước (gõ "nấu ăn" là ra ngay), rồi tới
   *  từng video một. Chỉ hiện tập nào thực sự có video trong DB — tên tập chép
   *  cứng nhưng sự tồn tại thì do `GET /videos` quyết định, nên kho ingest tới
   *  đâu ô chọn đúng tới đó. */
  const videoOptions = useMemo(
    () => [
      ...VIDEO_SETS.filter((v) =>
        videoIds.some((id) => v.prefixes.some((p) => id.startsWith(p + '_'))),
      ).map((v) => v.label),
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
   *  Chỉ标记 khi item có frame thật (frame_ids != all None) hoặc có items (kis/qa). */
  const teamTaken = useMemo(() => {
    const m: Record<string, string[]> = {}
    for (const [u, d] of Object.entries(allBaskets)) {
      if (u === user) continue
      const vids = new Set<string>()
      if (d.item) {
        const hasFrame = d.item.frame_ids.some((f) => f != null)
        if (hasFrame) vids.add(d.item.video_id)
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
      const item = d.item
      if (item) item.frame_ids.forEach((fi) => fi != null && keys.add(`${item.video_id}#${fi}`))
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

  /** Dải "Team picks" — global shared state: mọi người thấy giống nhau, ai
   *  cũng có thể thao tác (xóa, nộp). Đọc từ allBaskets (tất cả users), là
   *  nơi DUY NHẤT nộp DRES từ 2026-08-21 (thay hẳn giỏ hàng popover cũ).
   *
   *  KIS/Q&A: mỗi ứng viên là một card rời (`kisQa`), y hệt trước đây.
   *  TRAKE: các giai đoạn của CÙNG một user gộp thành MỘT khối
   *  (`trakeGroups`) — cần gộp mới có chỗ đặt nút "Nộp cả chuỗi", và giữ
   *  nguyên `null` cho giai đoạn chưa chọn (không lọc bỏ như trước) để còn
   *  hiện được ô trống "chưa chọn", giống panel giỏ cũ. */
  type Dup = 'frame' | 'video' | null
  const teamPicks = useMemo(() => {
    const toFrame = (video_id: string, frame_idx: number): FrameRef => ({
      video_id,
      frame_idx,
      keyframe_id: '',
      shot_id: '',
      timestamp_ms: 0,
    })
    const kisQaRaw: { frame: FrameRef; user: string; submitted: boolean }[] = []
    const trakeRaw: {
      user: string
      video_id: string
      stages: (FrameRef | null)[]
      submitted: boolean
    }[] = []
    for (const [u, d] of Object.entries(allBaskets)) {
      if (d.item && d.item.frame_ids.some((fi) => fi != null)) {
        trakeRaw.push({
          user: u,
          video_id: d.item.video_id,
          stages: d.item.frame_ids.map((fi) => (fi != null ? toFrame(d.item!.video_id, fi) : null)),
          submitted: Boolean(d.item.submitted),
        })
      }
      d.items.forEach((c) =>
        kisQaRaw.push({
          frame: toFrame(c.video_id, c.frame_idx),
          user: u,
          submitted: Boolean(c.submitted),
        }),
      )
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
    return {
      kisQa: kisQaRaw.map((p) => ({ ...p, dup: dupOf(p.frame.video_id, p.frame.frame_idx) })),
      trakeGroups: trakeRaw.map((g) => ({
        ...g,
        dup: g.stages.map((f): Dup => (f ? dupOf(f.video_id, f.frame_idx) : null)),
      })),
    }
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

  /** Đổi định dạng nộp — lời ghi task_type DUY NHẤT, cho CẢ giỏ DRES lẫn danh
   *  sách Sơ tuyển (2026-08-20: panel Sơ tuyển bỏ ô chọn task riêng, gộp về
   *  đây — hai chỗ chọn task cho cùng một thứ chỉ tạo cơ hội lệch nhau).
   *
   *  Cả hai backend đều XOÁ dữ liệu cũ khi task đổi (hình dạng dòng kis/qa vs
   *  trake khác nhau), nên hỏi trước khi mất danh sách sơ tuyển đã dựng tay —
   *  giỏ DRES thì tối đa vài dòng, còn danh sách kia có thể là 100 dòng đã xếp
   *  thứ hạng. */
  const changeTask = async (t: TaskKind) => {
    if (t === task) return
    const prev = task
    setTask(t) // đổi tab ngay, không đợi round1.get() — round1 chỉ quyết định có cần hỏi/revert hay không
    const r1 = await api.round1.get(user).catch(() => null)
    if (
      r1 &&
      r1.task !== t &&
      r1.rows.length &&
      !confirm(
        `Switching to ${t.toUpperCase()} will delete ${r1.rows.length} rows from the Prelim list. Continue?`,
      )
    ) {
      setTask(prev)
      return
    }
    api.basket.setType(basketKey, t).then(reloadAllBaskets).catch(() => {})
    api.round1
      .setMeta(user, withTaskSuffix(r1?.name || '', t), t)
      .then(() => setRound1Token((x) => x + 1))
      .catch(() => {})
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

  /** Nhãn ngắn cho dải trạng thái mic — "đang thu vào đâu". */
  const voiceTargetLabel = (t: VoiceTarget): string => {
    // `kind` của nhánh ocr/asr là một UNION hai literal ('ocr'|'asr'), nên so
    // sánh trực tiếp t.kind === 'ocr' không đủ để TS loại trừ nhánh đó khỏi
    // union — dùng `'line' in t` (kiểm tra thuộc tính) để narrow đúng.
    if (!('line' in t)) return t.kind.toUpperCase()
    if (t.line > 0) return `Hint ${t.line}`
    return rows.length > 1 ? `Stage ${t.row + 1}` : 'Query'
  }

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

  const search = async () => {
    setLoading(true)
    setError('')
    try {
      const used = usedRows()
      if (!used.length) throw new Error('Enter a description or pick at least one filter (OCR/ASR/Object/Video)')

      // MỘT request mang cả danh sách giai đoạn, mỗi giai đoạn mang các câu tả
      // cùng cảnh + filter của nó — backend giao mềm trong từng giai đoạn rồi
      // căn thời gian giữa các giai đoạn, nên luật xếp hạng chỉ tồn tại ở
      // `core/`, không bị chép lại ở đây. 1 giai đoạn cũng hợp lệ: nó rút gọn
      // đúng bằng thứ tự simi cũ.
      //
      // KHÔNG gửi `min_match`: mặc định ceil(M/2) của backend là nguồn sự thật.
      //
      // KHÔNG gửi `top_k` (độ sâu retrieval) lẫn `limit` (số kết quả trả về):
      // cả hai là tham số hệ thống, nguồn sự thật DUY NHẤT là
      // `backend/config/settings.py` (`TOP_K` / `MAX_ANSWERS`).
      const d = await api.search({
        stages: used.map((r) => ({ queries: rowQueries(r), filters: toFilters(r, videoIds) })),
      })

      setChains(d.chains)
      setEditing(null)
      setTotal(d.total)
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e))
    } finally {
      setLoading(false)
    }
  }

  /** Xoá SẠCH mọi điều kiện tìm kiếm, đưa giao diện về như chưa nhập gì.
   *
   *  Phải dọn cả state không hiện trên màn hình (editing) chứ không chỉ text
   *  trong các ô: sót lại thì lượt tìm sau vẫn mang theo điều kiện cũ mà
   *  không nhìn ra được ở đâu.
   *  Giữ nguyên task / Query ID — đó là "đang làm câu nào", không phải
   *  điều kiện tìm kiếm.
   */
  const clearAll = () => {
    // Micro đang thu mà xoá sạch thì chữ tiếp theo rơi vào một dòng vừa bị dựng lại.
    stopVoiceIfRecording(() => true)
    setRows([emptyRow()])
    setChains([])
    setTotal(0)
    setEditing(null)
    setError('')
    setGroupByVideo(false)
    flash('Cleared all search conditions')
  }

  /** Các frame đang trong đáp án/giỏ của qid này — để tô trạng thái "đang
   *  chọn" lên đúng ô trong lưới kết quả, khỏi phải mở giỏ ra đối chiếu bằng
   *  mắt. TRAKE: mọi giai đoạn đã chọn. KIS/Q&A: mọi ứng viên đang trong giỏ. */
  const selectedKeys = useMemo(() => {
    const own = allBaskets[user]
    if (task === 'trake') {
      if (!own?.item) return new Set<string>()
      return new Set(
        (own.item.frame_ids || [])
          .filter((f): f is number => f != null)
          .map((f) => `${own.item!.video_id}:${f}`),
      )
    }
    return new Set((own?.items || []).map((c) => candidateKey(c.video_id, c.frame_idx)))
  }, [allBaskets, user, task])

  /** Chuỗi hợp lệ: cùng MỘT video và frame_idx tăng dần. validate.py chặn cả hai,
   *  nên chặn luôn ở đây cho biết sớm — DP đã bảo đảm, nhưng sửa tay thì không. */
  const chainValid = (c: Chain) =>
    c.frames.every(
      (f, i) => f.video_id === c.video_id && (i === 0 || f.frame_idx > c.frames[i - 1].frame_idx),
    )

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
        id={`result-${frameKey(f)}`}
        key={frameKey(f)}
        className={`result-card ${selectedKeys.has(frameKey(f)) ? 'selected' : ''} ${dup.cls} ${v ? VERDICT_BADGE[v.verdict].cls : ''}`}
        onClick={() => openInspect(f)}
        onMouseEnter={() => handleMouseEnter(f)}
        onMouseLeave={handleMouseLeave}
        tabIndex={0}
        title={dup.title ?? (v ? `${VERDICT_BADGE[v.verdict].label} — nộp bởi ${v.user}` : 'Click to browse source frames around here')}
      >
        <ZoomButton onZoom={() => setZoomed({ frame: f, stage: 0 })} />
        <FrameImage frame={f} alt={`${f.video_id} ${f.frame_idx}`} priority={ci < 12} />
        {v && <VerdictTag v={v} />}
        <div className="card-meta">
          {showVideoId && <b>{f.video_id}</b>}
          <span>
            {f.frame_idx} · {chain.score.toFixed(3)}
          </span>
        </div>
        {/* TRAKE không có hai nút này: một frame lẻ không nói được nó thuộc
            giai đoạn nào — chọn theo chuỗi nhiều giai đoạn ở bên dưới. Cùng
            một hàng góc trên-phải (card-actions), không phải hai góc riêng. */}
        {task !== 'trake' && (
          <div className="card-actions">
            <SelectButton
              onSelect={() =>
                round1Mode
                  ? round1Add({ video_id: f.video_id, frame_idx: f.frame_idx })
                  : setKisQaItem(f)
              }
              title={
                round1Mode
                  ? 'Append to the end of the Prelim submission list'
                  : 'Select this frame as the answer'
              }
            />
            {!round1Mode && (
              <QuickSubmitButton
                task={task}
                onSubmit={(answer) => directSubmit(f.video_id, f.frame_idx, answer)}
              />
            )}
          </div>
        )}
      </article>
    )
  }

  /** Một ô lưới `.chain-list`. 1 giai đoạn -> đúng `frameCard` (nhìn y hệt
   *  lưới simi cũ). N giai đoạn -> header cũ (Vào giỏ / Nộp chuỗi) + các frame
   *  xếp DỌC trong cùng một ô thay vì cuộn ngang (spec §7). */
  const chainCard = (chain: Chain, ci: number) => {
    if (chain.frames.length === 1) return frameCard(chain, ci)

    const ok = chainValid(chain)
    const invalidHint = 'Chain must share one video with frame_idx increasing'
    return (
      <article
        className={`chain-row ${teamTaken[chain.video_id] ? 'team-dup-video' : ''}`}
        key={`${chain.video_id}-${ci}`}
        title={teamTaken[chain.video_id] ? `Also in ${teamTaken[chain.video_id].join(', ')}'s basket` : undefined}
      >
        <header>
          <b>{chain.video_id}</b>
          <div className="chain-row-actions">
            {/* Chế độ sơ tuyển: cả chuỗi thành MỘT dòng TRAKE trong file CSV
                (nút y hệt, chỉ khác đích ghi — xem §3.7 AGENTS.md). */}
            <button
              className="select-button"
              disabled={!ok}
              title={
                !ok
                  ? invalidHint
                  : round1Mode
                    ? 'Add the whole chain as one row in the Prelim submission list'
                    : 'Put the whole chain in the basket — replaces the current answer (if any)'
              }
              onClick={() =>
                round1Mode
                  ? round1Add({
                      video_id: chain.video_id,
                      frame_ids: chain.frames.map((f) => f.frame_idx),
                    })
                  : commitChain(chain)
              }
            >
              <BoltIcon />
            </button>
            {/* Nộp thẳng cả chuỗi: đặt đủ N giai đoạn rồi gọi luôn /submit-dres.
                Không phải bỏ từng frame vào giỏ rồi mở giỏ ra bấm nộp. */}
            {!round1Mode && (
              <button
                className="submit-dres-button"
                disabled={!ok || chainSubmitting === ci || task !== 'trake'}
                title={
                  task !== 'trake'
                    ? 'Switch "Submit as" to TRAKE to submit the whole chain'
                    : ok
                      ? 'Put the whole chain in the basket, then submit to DRES directly'
                      : invalidHint
                }
                onClick={() => submitChain(chain, ci)}
              >
                <RocketIcon />
              </button>
            )}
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
              title={dup.title ?? (v ? `${VERDICT_BADGE[v.verdict].label} — nộp bởi ${v.user}` : `Stage ${si + 1} — click to change frame`)}
            >
              <ZoomButton onZoom={() => setZoomed({ frame: f, stage: si })} />
              <FrameImage frame={f} alt={`stage ${si + 1}`} />
              {v && <VerdictTag v={v} />}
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
                  onSelect={() =>
                    round1Mode
                      ? round1Add({ video_id: f.video_id, frame_idx: f.frame_idx })
                      : task === 'trake'
                        ? setBasketStage(si, f)
                        : setKisQaItem(f)
                  }
                />
                {/* Chỉ có ý nghĩa cho kis/qa — một giai đoạn TRAKE không tự
                    nộp thẳng được, phải đủ cả chuỗi (nút 🚀 Nộp chuỗi riêng). */}
                {!round1Mode && (
                  <QuickSubmitButton
                    task={task}
                    onSubmit={(answer) => directSubmit(f.video_id, f.frame_idx, answer)}
                  />
                )}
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
    const r = await api.basket.submitItem(basketKey, { video_id, frame_idx, answer })
    flash(r.ok ? `Submitted to DRES${r.verdict ? ` — ${r.verdict}` : ''}` : `DRES submit failed: ${r.errors.join('; ')}`)
    reloadAllBaskets()
    reloadVerdicts()
    return r
  }

  /** TRAKE: gán frame cho đúng một giai đoạn trong giỏ, không đụng giai đoạn khác. */
  const setBasketStage = async (stage: number, f: FrameRef) => {
    await api.basket.setStage(basketKey, stage, { video_id: f.video_id, frame_idx: f.frame_idx })
    reloadAllBaskets()
    flash(`Set frame for stage ${stage + 1}`)
  }

  /** Đặt cả chuỗi đã xem trước vào giỏ trong MỘT request, thay hẳn đáp án TRAKE
   *  hiện tại (kể cả khi nó nhiều/ít giai đoạn hơn chuỗi mới).
   *
   *  `setStages` thay hẳn item nên không cần xoá trước; trước đây là
   *  `removeItem` + N lần `setStage` nối tiếp, tức N+1 vòng đi-về cho một thao
   *  tác vốn nguyên khối. */
  const commitChain = async (chain: Chain) => {
    await api.basket.setStages(basketKey, {
      video_id: chain.video_id,
      frame_ids: chain.frames.map((f) => f.frame_idx),
    })
    reloadAllBaskets()
    flash('Chain added to basket')
  }

  /** Nộp thẳng cả chuỗi: đặt đủ N giai đoạn rồi gọi luôn submit-dres.
   *
   *  Dùng chung đúng một đường nộp với KIS/Q&A (giỏ → validate → DRES), không
   *  có endpoint riêng cho TRAKE — nộp thành công thì backend tự dọn giỏ. */
  const submitChain = async (chain: Chain, ci: number) => {
    setChainSubmitting(ci)
    try {
      await commitChain(chain)
      const r = await api.basket.submitDres(basketKey, chain.frames.length)
      flash(r.ok ? `Chain submitted to DRES${r.verdict ? ` — ${r.verdict}` : ''}` : `DRES submit failed: ${r.errors.join('; ')}`)
      reloadAllBaskets()
      reloadVerdicts()
    } catch (e) {
      setError(`Chain submit failed: ${e instanceof Error ? e.message : e}`)
    } finally {
      setChainSubmitting(null)
    }
  }

  /** Nộp cả chuỗi TRAKE của một khối trong team-strip — khác `submitChain` ở
   *  chỗ chuỗi đã NẰM SẴN trong giỏ của `owner` (không phải bản xem trước ở
   *  lưới kết quả), nên chỉ cần gọi thẳng submit-dres, không cần commitChain
   *  trước. `owner` có thể là chính mình hoặc bất kỳ ai trong team — ai cũng
   *  nộp được chuỗi của bất kỳ ai (nhất quán với nút × xoá đã có sẵn). */
  const submitTeamChain = async (owner: string, nStages: number) => {
    try {
      const r = await api.basket.submitDres(owner, nStages)
      flash(r.ok ? `Chain submitted to DRES${r.verdict ? ` — ${r.verdict}` : ''}` : `DRES submit failed: ${r.errors.join('; ')}`)
      reloadAllBaskets()
      reloadVerdicts()
    } catch (e) {
      flash(`Chain submit failed: ${e instanceof Error ? e.message : e}`)
    }
  }

  /** Xoá CẢ chuỗi TRAKE của một khối trong team-strip, không chỉ một giai
   *  đoạn — người dùng có nút × riêng cho từng giai đoạn, nhưng chưa có cách
   *  bỏ hẳn cả pick cùng lúc. Xoá từng giai đoạn (`removeStage`) thay vì gọi
   *  `api.basket.clear()`: clear xoá SẠCH giỏ của owner (cả `items` KIS/QA
   *  nếu owner tình cờ còn giữ), trong khi ở đây chỉ nên xoá đúng phần TRAKE
   *  đang hiện trong khối này.
   *
   *  TUẦN TỰ, không `Promise.all`: `remove_stage` ở backend đọc-sửa-ghi
   *  không atomic, bắn song song N request cùng sửa một doc thì request ghi
   *  sau đè mất kết quả của request ghi trước — chỉ một giai đoạn bị xoá dù
   *  bấm × một lần. */
  const removeWholeChain = async (owner: string) => {
    await api.basket.clear(owner)
    reloadAllBaskets()
  }

  // Giỏ hàng popover đã bỏ (2026-08-21) — team-strip giờ là nơi DUY NHẤT nộp
  // DRES. Icon 🛒 chỉ còn phục vụ panel Sơ tuyển (CSV), nên chỉ hiện khi
  // round1Mode bật; công tắc round1Mode vì vậy phải đứng RIÊNG, không còn
  // nằm trong popover của icon 🛒 (trước đây bấm 🛒 rồi mới thấy 2 tab
  // "Direct DRES"/"Prelim" để bật/tắt — giờ 🛒 không có gì để mở nếu chưa
  // bật round1Mode trước).
  useEffect(() => {
    if (!round1Mode) setBasketOpen(false)
  }, [round1Mode])
  useEffect(() => {
    if (basketOpen) reloadAllBaskets()
  }, [basketOpen, reloadAllBaskets])

  const basketUI = (
    <>
      <button
        className={`round1-toggle ${round1Mode ? 'active' : ''}`}
        onClick={() => setRound1Mode((v) => !v)}
        title="Toggle Prelim (CSV) submission mode"
      >
        Prelim (CSV)
      </button>
      {round1Mode && (
        <BasketTrigger label="" open={basketOpen} onToggle={() => setBasketOpen((v) => !v)} />
      )}
      {basketOpen && round1Mode && (
        <Round1Panel
          user={user}
          task={task}
          chains={chains}
          onNotice={flash}
          onClose={() => setBasketOpen(false)}
          onViewFrame={(f) => {
            setBasketOpen(false)
            openInspect(f)
          }}
          reloadToken={round1Token}
        />
      )}
      {/* Nằm TRONG basketUI (không phải nhánh danh sách kết quả) để 🔍 của
          team-strip còn dùng được cả khi đang ở trang soi frame. */}
      {basketZoom && (
        <ZoomView
          videoId={basketZoom.video_id}
          frameIdx={basketZoom.frame_idx}
          onClose={() => setBasketZoom(null)}
          ocrQuery={mergeText(rows.map((r) => r.ocr))}
          asrQuery={mergeText(rows.map((r) => r.asr))}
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
          task={round1Mode ? undefined : task}
          onQuickSubmit={
            round1Mode ? undefined : (f, answer) => directSubmit(f.video_id, f.frame_idx, answer)
          }
          ocrQuery={mergeText(rows.map((r) => r.ocr))}
          asrQuery={mergeText(rows.map((r) => r.asr))}
          onClose={closeInspect}
          onSubmitFrame={(f) => {
            // Mở từ một mắt xích đang xem trước: "chọn frame" nghĩa là THAY
            // đúng mắt xích đó trong bản xem trước, CHƯA chạm tới giỏ/danh
            // sách — chỉ sửa lại candidate cục bộ, nên không cần phân biệt
            // round1Mode ở đây (áp dụng cho cả hai đích ghi phía sau).
            if (editing?.kind === 'chain') {
              replaceStage(editing.chain, editing.stage, f)
              closeInspect()
              flash(`Changed frame for stage ${editing.stage + 1}`)
              return
            }
            // Mở từ một giai đoạn đã có trong giỏ DRES: sửa thẳng giai đoạn
            // đó — chỗ này chỉ mở được từ panel giỏ DRES (không có ở panel
            // sơ tuyển), nên round1Mode không tác động.
            if (editing?.kind === 'basket-stage') {
              setBasketStage(editing.stage, f)
              closeInspect()
              return
            }
            // ⚠️ Chốt "⚡ Chọn" thuần (không đang sửa gì) phải theo đúng chế
            // độ đang mở — bug đã gặp thật: bấm chọn ở màn soi keyframe/frame
            // lân cận luôn rơi vào giỏ DRES dù đang ở panel Sơ tuyển. Cùng
            // luật với ⚡ trên lưới kết quả (frameCard/chainCard): round1Mode
            // thì thêm MỘT frame vào danh sách, không phân biệt task.
            if (round1Mode) {
              round1Add({ video_id: f.video_id, frame_idx: f.frame_idx })
              return
            }
            if (task === 'trake') return
            setKisQaItem(f)
          }}
        />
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
            lên (.mic-active) để không phải nhìn chữ mới biết. */}
        {VOICE_OK && (
          <div className="mic-strip">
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
            <span>
              {recording ? voiceTargetLabel(recording) : 'Mic'}
            </span>
          </div>
        )}

        <div className="structured-text-query">
          <div className="temporal-query-fields">
            {rows.map((r, i) => (
              <div className="query-row" key={i}>
                {rows.length > 1 && (
                  <span className="row-head">
                    <i>{i + 1}</i>
                    <strong>{`Stage ${i + 1}`}</strong>
                    <button
                      type="button"
                      className="row-remove"
                      title="Delete this stage"
                      onClick={() => {
                        // 'row' in rec: bắt cả micro đang thu ở ô OCR/ASR của
                        // giai đoạn bị xoá, không chỉ ô Query.
                        stopVoiceIfRecording((rec) => 'row' in rec && rec.row >= i)
                        setRows((c) => c.filter((_, j) => j !== i))
                      }}
                    >
                      ×
                    </button>
                  </span>
                )}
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
                          placeholder={
                            j > 0
                              ? 'Detail'
                              : rows.length > 1
                                ? `Moment ${i + 1}`
                                : 'Query'
                          }
                        />
                        {/* ✨ dịch ĐÚNG ô này sang tiếng Anh, giữ nguyên ý. */}
                        <button
                          type="button"
                          className="rewrite-btn"
                          disabled={l.loading || !l.text.trim()}
                          title="Gemini translates to English, keeps the meaning — click a sentence to fill this box"
                          onClick={async () => {
                            patchLine(i, j, { loading: true })
                            try {
                              const d = await api.rewrite(l.text.trim())
                              patchLine(i, j, { variants: d.queries, loading: false })
                              if (!d.queries.length) flash("Gemini couldn't rewrite this sentence")
                            } catch {
                              patchLine(i, j, { loading: false })
                              flash('Gemini call failed')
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
        {(teamPicks.kisQa.length > 0 || teamPicks.trakeGroups.length > 0) && (
          <div className="team-strip">
            <div className="team-strip-row">
              {/* Một khuôn DUY NHẤT cho cả KIS/QA lẫn TRAKE: header (tên +
                  hành động cho CẢ khối) + .chain-frames (từng ảnh riêng) —
                  tái dùng nguyên .chain-row của chainCard ở lưới kết quả
                  chính, không bịa layout mới. KIS/QA là trường hợp 1 ảnh của
                  cùng khuôn đó, không phải một dạng thẻ khác. */}
              {teamPicks.kisQa.map((p, idx) => (
                <article
                  key={`kq${idx}`}
                  className={`chain-row team-strip-item ${p.submitted ? 'pick-submitted' : ''}`}
                >
                  <header>
                    <b>{p.user}</b>
                    {p.submitted && <SubmittedTag />}
                    <div className="chain-row-actions">
                      {task !== 'trake' && (
                        <QuickSubmitButton
                          task={task}
                          onSubmit={(answer) => directSubmit(p.frame.video_id, p.frame.frame_idx, answer)}
                        />
                      )}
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
                          ? `${VERDICT_BADGE[v.verdict].label} — nộp bởi ${v.user}`
                          : p.dup === 'frame'
                            ? 'Same video AND frame as another pick'
                            : p.dup === 'video'
                              ? 'Same video as another pick'
                              : 'Click to browse source frames around here'
                      }
                    >
                      <ZoomButton onZoom={() => setZoomed({ frame: p.frame, stage: 0 })} />
                      <FrameImage frame={p.frame} alt={`${p.frame.video_id} ${p.frame.frame_idx}`} />
                      {v && <VerdictTag v={v} />}
                      <div className="card-meta">
                        <b>{p.frame.video_id}</b>
                        <span>{p.frame.frame_idx}</span>
                      </div>
                    </article>
                      )
                    })()}
                  </div>
                </article>
              ))}
              {teamPicks.trakeGroups.map((g) => {
                const filled = g.stages.filter((f) => f != null).length
                return (
                  <article
                    key={`tk${g.user}`}
                    className={`chain-row team-strip-item ${g.submitted ? 'pick-submitted' : ''}`}
                  >
                    <header>
                      <b>
                        {g.user} <span>{g.video_id}</span>
                      </b>
                      {g.submitted && <SubmittedTag />}
                      <div className="chain-row-actions">
                        <button
                          className="submit-dres-button"
                          disabled={filled < g.stages.length}
                          title={
                            filled < g.stages.length
                              ? 'All stages must be filled before submitting the chain'
                              : `Submit ${g.user}'s chain to DRES`
                          }
                          onClick={() => submitTeamChain(g.user, g.stages.length)}
                        >
                          <RocketIcon />
                        </button>
                        <button
                          className="select-button team-remove-chain"
                          title={`Remove ${g.user}'s whole chain`}
                          onClick={() => removeWholeChain(g.user)}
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
                          onClick={f ? () => openInspect(f) : undefined}
                          title={v ? `${VERDICT_BADGE[v.verdict].label} — nộp bởi ${v.user}` : undefined}
                        >
                          {f ? (
                            <>
                              <ZoomButton onZoom={() => setZoomed({ frame: f, stage: si })} />
                              <FrameImage frame={f} alt={`stage ${si + 1}`} />
                              {v && <VerdictTag v={v} />}
                              <div className="card-meta">
                                <b>Stage {si + 1}</b>
                                <span>{f.frame_idx}</span>
                              </div>
                              <div className="card-actions">
                                {/* Sửa nội dung một giai đoạn — chỉ cho chính chủ,
                                    người khác chỉ xem/nộp (đã chốt với người dùng). */}
                                {g.user === user && (
                                  <button
                                    className="select-button"
                                    title="Browse and re-pick a frame for this stage"
                                    onClick={(e) => {
                                      e.stopPropagation()
                                      setEditing({ kind: 'basket-stage', stage: si })
                                      openInspect(f)
                                    }}
                                  >
                                    <PencilIcon />
                                  </button>
                                )}
                                {/* Nộp NGAY một mình frame này (bỏ qua cả chuỗi) — giống
                                    hệt nút 🚀 trên mỗi giai đoạn ở chainCard lưới kết quả
                                    chính; ẩn khi đang nộp theo TRAKE vì một frame lẻ
                                    không tự nộp được ở định dạng đó (đã có "Submit chain"
                                    riêng cho việc đó). Ai cũng bấm được, không riêng
                                    chính chủ — cùng luật với 🚀/× ở header. */}
                                {task !== 'trake' && (
                                  <QuickSubmitButton
                                    task={task}
                                    onSubmit={(answer) => directSubmit(f.video_id, f.frame_idx, answer)}
                                  />
                                )}
                              </div>
                            </>
                          ) : (
                            <div className="team-chain-stage-empty">S{si + 1} · not selected</div>
                          )}
                        </article>
                        )
                      })}
                    </div>
                  </article>
                )
              })}
            </div>
          </div>
        )}

        <div className="stage-tabs">
          <button className="active">{`${chains.length} results / ${total}`}</button>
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
                  ? `DRES đang chạy "${dresTask.name}" (${dresTask.kind.toUpperCase()}) — bấm ${dresTask.kind.toUpperCase()} ở trên nếu muốn khớp`
                  : `DRES đang chạy "${dresTask.name}" — chưa nhận ra định dạng, tự kiểm tra`
              }
            >
              DRES: {dresTask.name}
              {dresTask.kind ? ` (${dresTask.kind.toUpperCase()})` : ''}
            </span>
          )}
          <button
            className={`group-toggle ${groupByVideo ? 'active' : ''}`}
            onClick={() => setGroupByVideo((v) => !v)}
            title="One block per video. Multiple stages lay out as a matrix: row = stage, column = a candidate chain"
          >
            Group by video
          </button>
        </div>

        {groupByVideo ? (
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
      </section>

      {zoomed && (
        <ZoomView
          videoId={zoomed.frame.video_id}
          frameIdx={zoomed.frame.frame_idx}
          onClose={() => setZoomed(null)}
          // Cùng luật với ⚡ trên lưới kết quả: round1Mode thêm MỘT frame vào
          // danh sách sơ tuyển (không phân biệt task), không thì mới đi
          // đường DRES cũ (ẩn ở TRAKE — một frame lẻ không tự là đáp án).
          onSelect={
            round1Mode
              ? () => round1Add({ video_id: zoomed.frame.video_id, frame_idx: zoomed.frame.frame_idx })
              : task === 'trake'
                ? undefined
                : () => setKisQaItem(zoomed.frame)
          }
          // 🚀 nộp nhanh là hành động DRES-only (nộp thẳng, không có khái
          // niệm "nộp nhanh vào CSV") — ẩn hẳn khi đang ở panel sơ tuyển.
          task={round1Mode ? undefined : task === 'trake' ? undefined : task}
          onDirectSubmit={(answer) => directSubmit(zoomed.frame.video_id, zoomed.frame.frame_idx, answer)}
          ocrQuery={usedRows()[zoomed.stage]?.ocr}
          asrQuery={usedRows()[zoomed.stage]?.asr}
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
