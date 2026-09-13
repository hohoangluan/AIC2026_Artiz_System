/** Panel nộp bài vòng sơ tuyển (CSV).
 *
 *  CHỈ giỏ của CHÍNH MÌNH — không hiện cột của 4 người khác như panel giỏ DRES
 *  (bỏ 2026-08-20 theo yêu cầu người dùng: nộp sơ tuyển là việc từng người tự
 *  chốt danh sách, nhìn giỏ người khác chỉ làm rối).
 *
 *  ⚠️ Tính năng "cột chỉ-xem của 4 người khác" đã THỬ RỒI BỎ trong CHÍNH NGÀY
 *  2026-08-20 — thêm vào theo yêu cầu "cho xem giỏ người khác như DRES", rồi
 *  bị yêu cầu revert ngay sau đó ("trả UI sơ tuyển về lúc nãy"). Đừng thêm lại
 *  mà không hỏi trước; nếu cần tra lại cách đã làm thì xem lịch sử sửa file
 *  này (đã áp dụng đúng cơ chế `otherBaskets`/`reloadOtherBaskets` của giỏ
 *  DRES, dùng lại `.basket-item-list`/`.basket-item-readonly`).
 *
 *  **Thứ tự bấm ⚡ CHÍNH LÀ thứ tự dòng trong file CSV** — nên số thứ tự phải
 *  hiện to, rõ, ngay đầu mỗi dòng, không phải badge nhỏ nấp trên ảnh: người
 *  dùng cần liếc một cái là biết frame nào đang đứng hạng mấy trước khi nộp.
 *
 *  Nút ⚡ trên lưới kết quả là CHÍNH nút ⚡ Chọn của giỏ DRES (không có nút
 *  riêng cho sơ tuyển) — cùng chỗ, cùng quy tắc hiện/ẩn, chỉ khác đích ghi.
 *
 *  **Nút Fill** đổ nốt kết quả tìm kiếm vào các chỗ trống còn lại: điểm thi là
 *  trung bình R@1..R@100 nên nộp vài dòng tự chọn là vứt gần hết điểm.
 *
 *  MỘT danh sách tại một thời điểm — xong một query thì Xuất CSV rồi "Xoá
 *  danh sách" để bắt đầu query kế.
 *
 *  TỰ CHỨA: mọi state sống ở đây, App.tsx chỉ truyền `user` + token tải lại.
 *  Gỡ tính năng = xoá file này + khối `round1` trong api.ts + vài dòng nối
 *  trong App.tsx. Xem docs/superpowers/specs/2026-08-20-round1-submission-design.md.
 */
import { useEffect, useState } from 'react'

import {
  api,
  withTaskSuffix,
  type Chain,
  type FrameRef,
  type Round1List,
  type Round1Row,
  type Round1RowIn,
  type TaskKind,
} from './api'

const MAX_ROWS = 100

/** Các frame của một dòng. TRAKE một dòng là cả chuỗi nên trả nhiều frame;
 *  kis/qa trả đúng một. */
const rowFrames = (task: TaskKind, r: Round1Row): number[] =>
  task === 'trake' ? r.frame_ids || [] : r.frame_idx == null ? [] : [r.frame_idx]

const asFrameRef = (video_id: string, frame_idx: number): FrameRef => ({
  video_id,
  frame_idx,
  keyframe_id: '',
  shot_id: '',
  timestamp_ms: 0,
})

export default function Round1Panel({
  user,
  task,
  chains,
  onNotice,
  onClose,
  onViewFrame,
  reloadToken,
}: {
  user: string
  /** Task của HỆ THỐNG (thanh kết quả) — panel này không còn ô chọn task
   *  riêng (2026-08-20). Chỉ dùng để phát hiện lệch với `doc.task`; nơi ghi
   *  task là `App.tsx::changeTask`. */
  task: TaskKind
  /** Kết quả tìm kiếm ĐANG hiện trên lưới — nguồn của nút "Fill". Truyền
   *  nguyên `Chain[]` chứ không phải hàng đã dựng sẵn vì hình dạng dòng phụ
   *  thuộc `doc.task`, mà task chỉ panel này biết. */
  chains: Chain[]
  onNotice: (msg: string) => void
  onClose: () => void
  /** Bấm một ảnh mở ShotViewer — dùng chung `openInspect` của App. */
  onViewFrame: (f: FrameRef) => void
  /** Đổi giá trị này để bắt panel tải lại — App.tsx tăng nó sau mỗi lần thêm
   *  dòng từ lưới kết quả, nếu không panel đang mở sẽ không thấy dòng mới. */
  reloadToken: number
}) {
  const [doc, setDoc] = useState<Round1List | null>(null)
  const [name, setName] = useState('')
  const [filling, setFilling] = useState(false)

  useEffect(() => {
    api.round1
      .get(user)
      .then((d) => {
        setDoc(d)
        setName(d.name)
      })
      .catch(() => {})
  }, [user, reloadToken])

  // Danh sách RỖNG mà lệch task với hệ thống thì đồng bộ luôn — không mất gì,
  // và đây là ca thật: mở trang lúc giỏ DRES đang TRAKE trong khi doc round1
  // chưa tồn tại (mặc định 'kis'). Còn dòng thì KHÔNG tự xoá, chỉ cảnh báo
  // (xem `taskLech` bên dưới) — quyết định xoá 100 dòng phải là của người dùng.
  useEffect(() => {
    if (!doc || doc.task === task || doc.rows.length) return
    api.round1
      .setMeta(user, withTaskSuffix(doc.name, task), task)
      .then((d) => {
        setDoc(d)
        setName(d.name)
      })
      .catch(() => {})
  }, [doc, task, user])

  if (!doc) return null

  const taskLech = doc.task !== task

  const call = async (p: Promise<Round1List>) => {
    try {
      setDoc(await p)
    } catch (e) {
      onNotice(String(e))
    }
  }

  /** Đổ kết quả tìm kiếm vào các chỗ còn trống, GIỮ NGUYÊN thứ hạng của
   *  retrieval. Điểm thi là trung bình R@1..R@100 nên bỏ trống 97 dòng là vứt
   *  gần hết điểm — dòng người dùng tự chọn vẫn đứng trước vì chúng đã có rank
   *  nhỏ hơn, backend chỉ append phần còn thiếu và tự bỏ trùng. */
  const fill = async () => {
    const rows: Round1RowIn[] = chains
      .filter((c) => c.frames.length > 0)
      .map((c) =>
        doc.task === 'trake'
          ? { video_id: c.video_id, frame_ids: c.frames.map((f) => f.frame_idx) }
          : { video_id: c.video_id, frame_idx: c.frames[0].frame_idx },
      )
    setFilling(true)
    try {
      const r = await api.round1.addRows(user, rows)
      setDoc(r.list)
      onNotice(r.added ? `Filled ${r.added} more rows` : 'Nothing left to fill')
    } catch (e) {
      onNotice(String(e))
    } finally {
      setFilling(false)
    }
  }

  /** Lan answer của một dòng sang mọi dòng CÙNG VIDEO — 100 dòng trải trên
   *  27-73 video khác nhau (đo trên kho thật), nên gõ tay từng dòng là không
   *  làm nổi; nhưng các dòng cùng video hầu như luôn cùng một cảnh, cùng đáp
   *  án. */
  const spread = async (rank: number) => {
    try {
      const r = await api.round1.spreadAnswer(user, rank)
      setDoc(r.list)
      onNotice(r.touched ? `Spread to ${r.touched} rows in the same video` : 'This video has only this row')
    } catch (e) {
      onNotice(String(e))
    }
  }

  /** Điền mọi dòng còn trống bằng answer của dòng #1. Answer rỗng bị chấm 0
   *  kể cả khi đúng video+frame (§2.2 đề) — để trống là tự vứt dòng, nên đuôi
   *  danh sách thà mang phỏng đoán tốt nhất đang có còn hơn để trắng. */
  const fillEmpty = async () => {
    try {
      const r = await api.round1.fillEmptyAnswers(user)
      setDoc(r.list)
      onNotice(r.filled ? `Filled ${r.filled} empty rows` : 'No empty rows left')
    } catch (e) {
      onNotice(String(e))
    }
  }

  const remaining = MAX_ROWS - doc.rows.length
  const emptyAnswers =
    doc.task === 'qa' ? doc.rows.filter((r) => !(r.answer || '').trim()).length : 0
  const topAnswer = (doc.rows.find((r) => r.rank === 1)?.answer || '').trim()

  return (
    <aside className="filter-panel basket-panel basket-popover round1-panel">
      <div className="filter-panel-head">
        <strong>Prelim Submission (CSV)</strong>
        <button className="basket-close" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      <div className="round1-meta">
        <input
          value={name}
          placeholder="query-p1-1-kis"
          onChange={(e) => setName(e.target.value)}
          onBlur={() => name && name !== doc.name && call(api.round1.setMeta(user, name, doc.task))}
          title="CSV file name — must match the organizer's query name. The task suffix follows Submit as on the results bar"
        />
        {/* Chỉ HIỆN, không chọn: nơi đổi task là "Nộp theo" ở thanh kết quả. */}
        <b className="round1-task">{doc.task.toUpperCase()}</b>
      </div>

      {taskLech && (
        <p className="round1-warn">
          ⚠ The list is <b>{doc.task.toUpperCase()}</b> but "Submit as" is{' '}
          <b>{task.toUpperCase()}</b> — the CSV will export as {doc.task.toUpperCase()}. Clear the list
          and switch, or set "Submit as" back to {doc.task.toUpperCase()}.
        </p>
      )}

      <p className="round1-hint">
        Click order for ⚡ is the row order in the CSV — <b>{doc.rows.length}</b>/{MAX_ROWS} rows
      </p>

      {/* Điểm = trung bình R@1..R@100, nộp 3 dòng là bỏ phí 97 chỗ. Fill giữ
          nguyên thứ hạng retrieval và append SAU các dòng đã chọn tay. */}
      <button
        className="round1-fill"
        disabled={filling || remaining === 0 || chains.length === 0}
        title={
          chains.length === 0
            ? 'No search results to fill from yet'
            : remaining === 0
              ? 'List already has 100 rows'
              : `Fill ${remaining} empty slots with ${Math.min(chains.length, remaining)} results`
        }
        onClick={fill}
      >
        {filling ? 'Filling…' : `⤓ Fill ${remaining} empty slots from results`}
      </button>

      {doc.task === 'qa' && (
        <button
          className="round1-fill round1-fill-answers"
          disabled={!topAnswer || emptyAnswers === 0}
          title={
            !topAnswer
              ? 'Type an answer for row #1 first — it becomes the template for the rest'
              : `Fill ${emptyAnswers} rows without an answer with "${topAnswer}"`
          }
          onClick={fillEmpty}
        >
          ⤓ Fill {emptyAnswers} empty rows with answer #1
        </button>
      )}

      {doc.rows.length === 0 ? (
        <p className="basket-empty">Empty — click ⚡ on a result to add, or Fill.</p>
      ) : (
        <ol className="round1-list">
          {doc.rows.map((r) => (
            <li className="round1-item" key={r.rank}>
              <span className="round1-rank" title={`Row ${r.rank} in the CSV file`}>
                {r.rank}
              </span>

              <div className="round1-thumbs">
                {rowFrames(doc.task, r).map((f, i) => (
                  <button
                    key={f}
                    className="round1-thumb"
                    title={`${r.video_id} · ${f} — click to browse frame`}
                    onClick={() => onViewFrame(asFrameRef(r.video_id, f))}
                  >
                    <img loading="lazy" src={api.imageUrl(r.video_id, f)} alt={`${r.video_id} ${f}`} />
                    {/* TRAKE: mỗi ảnh là một GIAI ĐOẠN, đánh số riêng để không
                        nhầm với số thứ tự dòng bên trái. */}
                    {doc.task === 'trake' && <span className="round1-stage">S{i + 1}</span>}
                  </button>
                ))}
              </div>

              <div className="round1-info">
                <b>{r.video_id}</b>
                <span>{rowFrames(doc.task, r).join(' → ')}</span>
                {doc.task === 'qa' && (
                  <div className="round1-answer-row">
                    <input
                      // key theo answer từ SERVER: input là uncontrolled
                      // (defaultValue), không remount thì sau khi "lan"/"điền
                      // dòng trống" nó vẫn hiện chữ cũ dù DB đã đổi.
                      key={`${r.rank}:${r.answer || ''}`}
                      id={`round1-answer-${r.rank}`}
                      className="round1-answer"
                      placeholder="answer"
                      defaultValue={r.answer || ''}
                      onBlur={(e) =>
                        e.target.value !== (r.answer || '') &&
                        call(api.round1.setAnswer(user, r.rank, e.target.value))
                      }
                      onKeyDown={(e) => {
                        if (e.key !== 'Enter') return
                        e.preventDefault()
                        // Lưu rồi nhảy xuống ô kế — gõ liền mạch top-N mà
                        // không rời tay khỏi bàn phím. Focus TRƯỚC khi doc kịp
                        // đổi: chỉ input của DÒNG NÀY remount (key đổi), dòng
                        // kế giữ nguyên nên không mất focus.
                        if (e.currentTarget.value !== (r.answer || ''))
                          call(api.round1.setAnswer(user, r.rank, e.currentTarget.value))
                        document.getElementById(`round1-answer-${r.rank + 1}`)?.focus()
                      }}
                    />
                    <button
                      className="round1-spread"
                      title={`Spread this answer to every row in video ${r.video_id}`}
                      onClick={() => spread(r.rank)}
                    >
                      ⤵
                    </button>
                  </div>
                )}
              </div>

              <div className="round1-item-actions">
                <button
                  title="Move up"
                  disabled={r.rank === 1}
                  onClick={() => call(api.round1.reorder(user, r.rank, r.rank - 1))}
                >
                  ↑
                </button>
                <button
                  title="Move down"
                  disabled={r.rank === doc.rows.length}
                  onClick={() => call(api.round1.reorder(user, r.rank, r.rank + 1))}
                >
                  ↓
                </button>
                <button title="Delete row" onClick={() => call(api.round1.removeRow(user, r.rank))}>
                  ×
                </button>
              </div>
            </li>
          ))}
        </ol>
      )}

      <footer className="round1-actions">
        <a className="export-link" href={api.round1.csvUrl(user)} download>
          Export {doc.name}.csv
        </a>
        <button
          className="round1-clear"
          disabled={!doc.rows.length}
          title="Clear all rows to start the next query"
          onClick={() =>
            confirm(`Delete ${doc.rows.length} rows to start the next query?`) && call(api.round1.clear(user))
          }
        >
          Clear list
        </button>
      </footer>
    </aside>
  )
}
