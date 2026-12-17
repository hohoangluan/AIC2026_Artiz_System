export const ASR_MODES = ['current', 'bm25', 'bm25p'] as const
export type AsrMode = typeof ASR_MODES[number]
export const ASR_LABELS: Record<AsrMode | 'all', string> = { current: 'STAR', bm25: 'BM25', bm25p: 'BM25P', all: 'Compare all' }
export type ColumnRange = { mode: AsrMode; start: number; end: number }
export function comparisonRanges(counts: Record<AsrMode, number>): ColumnRange[] {
  let start = 0
  return ASR_MODES.map(mode => {
    const range = { mode, start, end: start + counts[mode] }
    start = range.end
    return range
  })
}
export function columnForIndex(ranges: ColumnRange[], index: number) {
  return ranges.find(r => index >= r.start && index < r.end)
}
export function neighboringFrame(chains: { frames: unknown[] }[], cursor: { chain: number; stage: number }, direction: -1 | 1, range: { start: number; end: number }) {
  const positions = chains.slice(range.start, range.end).flatMap((c, i) => c.frames.map((_, stage) => ({ chain: range.start + i, stage })))
  const index = positions.findIndex(p => p.chain === cursor.chain && p.stage === cursor.stage)
  return index < 0 ? null : positions[index + direction] ?? null
}

/** Submission operations outlive result requests; completion owns only its token. */
export class PendingSubmissions {
  private operations = new Map<string, symbol>()
  begin(key: string): symbol | null {
    if (this.operations.has(key)) return null
    const token = Symbol(key)
    this.operations.set(key, token)
    return token
  }
  finish(key: string, token: symbol) {
    if (this.operations.get(key) === token) this.operations.delete(key)
  }
  has(key: string) { return this.operations.has(key) }
  keys() { return new Set(this.operations.keys()) }
}
