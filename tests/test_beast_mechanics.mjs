// SPDX-License-Identifier: GPL-3.0-or-later
import { data } from '../simulator/js/context.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { Battle } from '../simulator/engine/server/sim/Battle.js';
import { Unit } from '../simulator/engine/server/sim/units.js';
import { COLS } from '../simulator/engine/server/sim/constants.js';
import { enforceBlockCapacity } from '../simulator/engine/server/sim/ai.js';

const BEAST = 'enemy_2124_dyjsfg';

function fixture(template = 'act3autochess_h07_11_s') {
  const wave = data.waves[template];
  const b = new Battle({
    seed: 1, kind: 'boss', modeId: 'mode_single_20', round: 14, data,
    stage: { id: 'test-floor', rows: Array(19).fill('r'.repeat(21)) },
    autoFinish: false, players: [], spawns: [], routes: wave.routes,
    enemyOverrides: wave.overrides, waveId: wave.id,
  });
  const boss = b.spawnEnemy(BEAST, { pos: [2, 6], tag: 'boss', routeIndex: 9 });
  return { b, boss };
}

function ally(b, cap = 3) {
  const u = new Unit({
    id: ++b._idSeq, side: 'ally', kind: 'op', def: {}, x: 6, y: 2,
    base: { maxHp: 100000, atk: 0, def: 0, res: 0, blockCnt: cap, aspd: 100, bat: 1 },
  });
  u.deployed = true;
  u.ground = true;
  u.profile = { noAttack: true };
  b.units.push(u);
  b.allyUnits.push(u);
  b._occ[2 * COLS + 6] = u;
  return u;
}

function tick(b, seconds) {
  for (let i = 0; i < Math.round(seconds / 0.05); i++) b.emit('tick', { dt: 0.05 });
}

test('Beast heavy strike fires once per new block, independently of cooldown', () => {
  const { b, boss } = fixture();
  const u = ally(b);
  const hits = [];
  b.on('damaged', c => { if (c.source === boss && c.target === u) hits.push(c.amount); });
  assert.equal(b._checkBlock(boss), true);
  assert.deepEqual(hits, [1310]);
  tick(b, 10);
  // Four normal 2.5-second pulses, no additional heavy strikes while held.
  assert.deepEqual(hits, [1310, 655, 655, 655, 655]);
  b._unblock(boss);
  assert.equal(b._checkBlock(boss), true);
  assert.equal(hits.at(-1), 1310);
  assert.equal(hits.length, 6);
  b._checkBlock(boss);
  assert.equal(hits.length, 6);
  assert.deepEqual(b.errors, []);
});

test('Beast resistance applies only to physical and arts HP damage', () => {
  for (const stopped of [false, true]) {
    for (const [type, base] of [['phys', 1000], ['arts', 1800], ['true', 2000], ['elemental', 2000]]) {
      const { b, boss } = fixture();
      if (stopped) b.addBuff(boss, { key: 'test-stop', persist: true, flags: { noMove: true } });
      const hp = boss.hp;
      b.dealDamage({ source: null, target: boss, amount: 2000, type });
      const expected = base * (type === 'phys' || type === 'arts' ? stopped ? 0.8 : 0.5 : 1);
      assert.ok(Math.abs(hp - boss.hp - expected) < 1e-6, `${type}, stopped=${stopped}`);
      assert.deepEqual(b.errors, []);
    }
  }
});

test('Regulation Beast requires two slots, then three once below half HP', () => {
  assert.equal(data.enemies[BEAST].stats.blockCnt, 3, 'standard enemy occupies three slots');
  for (const template of ['act3autochess_h07_11_s', 'act3autochess_h07_11']) {
    const { b, boss } = fixture(template);
    const u = ally(b, 1);
    assert.equal(boss.blockWeight, 2);
    assert.equal(b._checkBlock(boss), false);
    u.base.blockCnt = 2; u.markDirty();
    assert.equal(b._checkBlock(boss), true);
    boss.hp = boss.s.maxHp * 0.5; tick(b, 0.05);
    assert.equal(boss.blockWeight, 2);
    boss.hp = boss.s.maxHp * 0.49; tick(b, 0.05);
    assert.equal(boss.blockWeight, 3);
    enforceBlockCapacity(b, u);
    assert.equal(boss.blockedBy, null);
    assert.equal(b._checkBlock(boss), false);
    u.base.blockCnt = 3; u.markDirty();
    assert.equal(b._checkBlock(boss), true);
    tick(b, 1);
    assert.equal(boss.blockWeight, 3, 'overload must not stack on later ticks');
    assert.deepEqual(b.errors, []);
  }
});

test('Beast death/leak explosion is sourceless while retaining damage credit', () => {
  for (const exit of ['kill', 'leak']) {
    const { b, boss } = fixture();
    const u = ally(b);
    b.addBuff(boss, { key: 'test-source-multiplier', persist: true, mods: { dmgDealtMul: 3 } });
    const hits = [];
    b.on('damaged', c => { if (c.target === u) hits.push(c); });
    b[exit](boss);
    assert.equal(hits.length, 1);
    assert.equal(hits[0].source, null);
    assert.equal(hits[0].credit, boss);
    assert.equal(hits[0].amount, 1310, 'source damage multipliers must not amplify the explosion');
    assert.deepEqual(b.errors, []);
  }
});
