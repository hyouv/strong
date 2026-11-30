import test from 'node:test';
import assert from 'node:assert/strict';
import { gunzipSync } from 'node:zlib';
import { RoomSession } from '../simulator/js/session.mjs';
import { writeExamples } from '../simulator/js/examples.mjs';

test('all solo levels naturally draw only boss_17, including replay levels', () => {
  const session = new RoomSession();
  try {
    for (const mode of ['mode_single_funny', ...Array.from({ length: 20 }, (_, i) => `mode_single_${i + 1}`)]) {
      for (const seed of [17, 2026, 610000]) {
        const frame = session.reset(seed, mode);
        assert.equal(frame.pub.bossId, 'boss_17', `${mode}, seed=${seed}`);
      }
    }
  } finally { session.dispose(); }
});

test('fresh BC demonstrations also contain only boss_17', () => {
  const result = writeExamples(null, 'mode_single_5', 42, 64 * 1024 * 1024);
  assert.equal(result.ok, true);
  const frames = result.chunks.map(c => JSON.parse(gunzipSync(c).toString('utf8'))).filter(row => row.frame);
  assert.ok(frames.length > 20);
  assert.deepEqual([...new Set(frames.map(row => row.frame.pub.bossId))], ['boss_17']);
});
