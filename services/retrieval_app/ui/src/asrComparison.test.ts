import { test } from 'node:test'
import assert from 'node:assert/strict'
import { comparisonRanges, columnForIndex, neighboringFrame } from './asrComparison.ts'

test('unequal rankings retain global identities and empty column boundaries', () => {
  const ranges = comparisonRanges({ current: 2, bm25: 0, bm25p: 3 })
  assert.deepEqual(ranges.map(r => [r.mode, r.start, r.end]), [['current',0,2],['bm25',2,2],['bm25p',2,5]])
  assert.equal(columnForIndex(ranges, 2)?.mode, 'bm25p')
  assert.equal(columnForIndex(ranges, 5), undefined)
})
test('zoom uses chain and stage identity even for repeated frames and stops at column edges', () => {
  const chains = [{frames:[{id:'same'}, {id:'b'}]}, {frames:[{id:'same'}]}, {frames:[{id:'other'}]}]
  assert.deepEqual(neighboringFrame(chains, {chain:0, stage:1}, 1, {start:0,end:2}), {chain:1,stage:0})
  assert.equal(neighboringFrame(chains, {chain:1, stage:0}, 1, {start:0,end:2}), null)
  assert.equal(neighboringFrame(chains, {chain:2, stage:0}, -1, {start:2,end:3}), null)
})

test('submission lifecycle survives failed searches, prevents duplicates and retains other operations', async () => {
  const { PendingSubmissions } = await import('./asrComparison.ts')
  const pending = new PendingSubmissions()
  const first = pending.begin('team:V:1,2')!
  assert.equal(pending.begin('team:V:1,2'), null)
  const second = pending.begin('team:W:3,4')!
  // A newer search fails: no submission lifecycle operation occurs.
  pending.finish('team:V:1,2', first)
  assert.deepEqual([...pending.keys()], ['team:W:3,4'])
  const newerFirst = pending.begin('team:V:1,2')!
  pending.finish('team:V:1,2', first)
  assert.equal(pending.has('team:V:1,2'), true)
  pending.finish('team:V:1,2', newerFirst)
  pending.finish('team:W:3,4', second)
  assert.equal(pending.keys().size, 0)
})
