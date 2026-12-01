"""Small rule prototype distilled from non-boss_17 teacher observations.

No model, replay, RNG, simulator internals or hidden-state access. Public static
game metadata is shared with the observation encoder. The fallback geometry and
equipment scoring are explicitly generic heuristics, not claimed teacher rules.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'simulator/engine/data/versions/act3autochess-v3_1'

# Hand-written priorities motivated by teacher purchases and final boards.
# These are scores, not fitted parameters or action lookup/replay tables.
PRIORITY = {
    '艾雅法拉': 64, '霍尔海雅': 60, '黑键': 58,
    '纯烬艾雅法拉': 59, '薇薇安娜': 54, '迷迭香': 56,
    '折光': 33, '复奏': 35, '地灵': 30, '空弦': 41,
    '灰喉': 23, '摆渡人': 19, '烈夏': 22, '折桠': 17,
    '卡涅利安': 34, '维伊': 38, '真理': 27,
    '深靛': 20, '卡达': 19, '承曦格雷伊': 25,
}

# Map formation hypothesis: recurring R7/R13 ranged positions from the 89
# non-boss_17 discovery games. Ordered by cross-game frequency, not seed or turn.
# Compact string format is row,col,direction (R/U/L/D); 9 maps x 8 placements.
FORMATIONS = {
    '02': '11,3,R 11,5,D 10,4,R 11,4,R 10,3,R 10,5,R 9,3,R 9,4,R',
    '03': '12,5,D 10,3,R 10,4,R 9,3,R 10,5,D 9,4,R 10,7,D 9,5,U',
    '04': '11,3,R 11,4,R 11,5,D 10,3,R 9,3,R 11,6,D 10,4,R 9,4,U',
    '05': '11,4,R 11,6,D 10,4,R 12,4,R 11,5,D 12,5,D 10,5,R 12,6,D',
    '06': '12,6,D 11,5,D 11,6,D 10,4,R 10,5,R 9,3,R 9,4,R 10,8,L',
    '09': '11,3,R 10,3,R 12,4,R 11,4,R 12,3,R 12,5,R 12,6,D 10,6,U',
    '10': '11,3,R 11,5,D 10,3,R 10,4,R 10,5,D 9,3,R 9,4,U 11,4,R',
    '11': '11,3,R 10,3,R 10,4,R 11,4,R 11,5,D 12,5,D 12,4,D 9,3,R',
    '12': '11,3,R 9,4,U 10,3,R 12,3,R 11,5,D 11,4,R 12,4,D 12,5,D',
}
BOSS_FORMATION = '11,5,R 11,6,R 10,5,R 10,6,R 12,6,R 12,5,R 10,7,R 11,7,D 10,8,U 9,7,U'


@lru_cache(None)
def formation_scores(spec):
    directions = dict(R='RIGHT', U='UP', L='LEFT', D='DOWN')
    return {(int(r), int(c), directions[d]): 30-i for i, (r,c,d) in enumerate(s.split(',') for s in spec.split())}


@lru_cache(None)
def metadata():
    return {n: json.loads((DATA / (n + '.json')).read_text()) for n in ('chess', 'items', 'stages', 'bonds', 'choices')}


def stable_action(a):
    return json.dumps(a, sort_keys=True, separators=(',', ':'))


class RulePolicy:
    def __init__(self, variant='v3'):
        if variant not in ('v1', 'v2', 'v3', 'v4'):
            raise ValueError(variant)
        self.variant = variant
        self.data = metadata()

    def meta(self, p):
        return self.data['chess'].get(p['id'], self.data['items'].get(p['id'], {}))

    def base(self, p):
        return self.meta(p).get('baseId', p['id'])

    def strength(self, p):
        m = self.meta(p)
        if p.get('kind') != 'chess':
            return 0
        return PRIORITY.get(m.get('name'), 8 + 5 * m.get('tier', 1)) + 20 * bool(p.get('golden') or m.get('isGolden')) + 3 * len(p.get('items', []))

    def lineup(self, pieces, cap, disabled):
        """Generic greedy lineup; distinct core members and one medic get bonuses."""
        selected, bases, bonds = [], set(), Counter()
        candidates = [p for p in pieces if p['kind'] == 'chess']
        while candidates and len(selected) < cap:
            def score(p):
                m = self.meta(p)
                val = self.strength(p)
                if self.base(p) not in bases:
                    for b in m.get('bonds', []):
                        if b in disabled:
                            continue
                        if b == 'lethaniaShip':
                            val += (24 if self.variant != 'v1' else 12) if bonds[b] < 6 else 0
                        elif b in ('arcaneShip', 'preciShip'):
                            val += 8 if bonds[b] < 3 else 0
                else:
                    val -= 12
                if m.get('profession') == 'MEDIC':
                    val += 10 if not any(self.meta(s).get('profession') == 'MEDIC' for s in selected) else -25
                return (-val, p['uid'])
            best = min(candidates, key=score)
            candidates.remove(best)
            selected.append(best)
            if self.base(best) not in bases:
                bonds.update(self.meta(best).get('bonds', []))
                bases.add(self.base(best))
        return selected

    @staticmethod
    @lru_cache(maxsize=128)
    def paths(stage_id, boss):
        stage = metadata()['stages'].get(stage_id, {})
        weights = defaultdict(float)
        for pts in (stage.get('groundPathsWithDevices') or stage.get('groundPaths') or {}).values():
            if not pts or (pts[0][0] <= 8) != boss or pts[0][1] > 10 or pts[-1][1] > 10:
                continue
            for j, (r, c) in enumerate(pts):
                r += 7 if boss else 0
                if 9 <= r <= 12 and 2 <= c <= 10:
                    weights[(r, c)] += 1 + j / max(1, len(pts) - 1)
        return dict(weights)

    @staticmethod
    def rotated(dr, dc, direction):
        # Engine convention: row 0 is the bottom, so UP increases row.
        return {'RIGHT': (dr, dc), 'UP': (dc, -dr), 'LEFT': (-dr, -dc), 'DOWN': (-dc, dr)}[direction]

    def position(self, p, r, c, direction, pub):
        """Generic static route coverage, no simulated future battles."""
        m = self.meta(p)
        boss = pub['round'] >= pub.get('bossRound', 99)
        paths = self.paths(pub.get('stageId'), boss)
        covered = []
        for dr, dc in m.get('rangeGrid', [[0, 0]]):
            dr, dc = self.rotated(dr, dc, direction)
            covered.append((r + dr, c + dc))
        coverage = sum(paths.get(pos, 0) for pos in covered)
        melee = m.get('position') == 'MELEE'
        if melee:
            coverage += 4 * paths.get((r, c), 0)
        # Small deterministic tie-break preferences: face right and protect exits.
        result = coverage + (10 - c) * .04 + (.01 if direction == 'RIGHT' else 0)
        if self.variant in ('v3', 'v4'):
            active_boss = pub.get('hiddenBossId') if pub['round'] == pub.get('hiddenRound') else pub.get('bossId')
            advance = boss and active_boss != 'boss_2'
            if m.get('profession') == 'MEDIC':
                spec = '12,4,R 12,3,R 11,4,R 12,5,D 10,4,R' if advance else '12,4,R 12,3,D 12,5,D 11,4,R 10,4,R'
                result = .1 * result + formation_scores(spec).get((r,c,direction), 0)
            elif not melee:
                spec = BOSS_FORMATION if advance else FORMATIONS.get((pub.get('stageId') or '')[-2:], '')
                result = .1 * result + formation_scores(spec).get((r,c,direction), 0)
            elif advance:
                result += 2 * (c - 3)
        return result

    def act(self, frame, prep_steps=0):
        # Reads only fields represented in the model observation, plus legal action
        # identifiers. In particular, detail/previous/seed/decision_id are ignored.
        acts, own, pub = frame['actions'], frame['own'], frame['pub']
        by_type = defaultdict(list)
        for i, a in enumerate(acts):
            by_type[a['t']].append(i)
        def choose(indices, score=lambda a: 0):
            return min(indices, key=lambda i: (-score(acts[i]), stable_action(acts[i])))
        if by_type['g.bondGroup']:
            return choose(by_type['g.bondGroup'], lambda a: 100 * ('lethaniaShip' in pub['bondChoice']['groups'][a['idx']]))
        if by_type['g.infoReady']:
            return choose(by_type['g.infoReady'])
        if by_type['g.band']:
            # No boss_17 specialist: user requested a general-policy experiment.
            return choose(by_type['g.band'], lambda a: 100 * (a['bandId'] == 'band_bonus'))
        if by_type['g.diyBring']:
            return choose(by_type['g.diyBring'])

        pieces = [p for ar in ('board', 'hand', 'temp') for p in own.get(ar, []) if p]
        units = {p['uid']: p for p in pieces}
        board = {p['uid']: p for p in own['board']}
        tiles = {(p['row'], p['col']): p for p in own['board']}
        counts = Counter(self.base(p) for p in pieces if p['kind'] == 'chess' and not p.get('golden'))
        elites = Counter(self.base(p) for p in pieces if p['kind'] == 'chess' and p.get('golden'))
        wanted = self.lineup(pieces, own.get('deployCap', 8), pub.get('disabledBonds', []))
        wanted_ids = {p['uid'] for p in wanted}
        shop = own['shop']; rnd = pub['round']; funds = own['funds']

        def purchase(p):
            if p['kind'] != 'chess':
                return -100
            m = self.meta(p); base = self.base(p)
            n = counts[base]; val = self.strength(p)
            if n >= m.get('upgradeNum', 3) - 1:
                return val + 100
            if n:
                val += 24
            if elites[base]:
                val -= 60 if m.get('name') not in ('艾雅法拉', '霍尔海雅', '黑键') else 30 * elites[base]
            if not elites[base] and 'lethaniaShip' in m.get('bonds', []):
                val += 12
            if self.variant != 'v1' and not elites[base] and m.get('name') in ('地灵', '折光', '复奏'):
                val += 20
            if len(wanted) < own.get('deployCap', 8):
                val += 15
            if self.variant == 'v4':
                core = m.get('name') in ('艾雅法拉', '霍尔海雅', '黑键')
                if core and not elites[base]:
                    val += 40
                if not core and n == 0 and (elites[base] or (rnd >= 8 and m.get('tier', 1) <= 3)):
                    return -100
                if rnd > 1 and n == 0 and self.strength(p) <= 17:
                    return -100
            return val

        for t, source in [('g.commandChoice', own.get('commandDraft')), ('g.choice', own.get('personalChoice') or pub.get('sp'))]:
            if by_type[t]:
                cards = (source or {}).get('cards', [])
                def card_score(a):
                    card = next((c for j,c in enumerate(cards) if c.get('idx', j) == a['idx']), {})
                    tier = card.get('tier') or 0
                    if self.variant != 'v1':
                        bounties = {c['effectId']: c for c in self.data['choices']['cards']['bounty']}
                        c = bounties.get(card.get('id'))
                        if c:
                            # Teacher repeatedly picks W or Big Bob over the harder
                            # R9 contracts; for unseen contracts choose lower tier.
                            return {'enemyeffect_b_13': 10, 'enemyeffect_b_10': 9}.get(card.get('id'), -tier)
                    return tier
                return choose(by_type[t], card_score)
        if by_type['g.reward']:
            return choose(by_type['g.reward'], lambda a: purchase(shop['rewardOffer']['slots'][a['idx']]))

        # The observed upgrade envelope: R4 -> 2, R6 -> 3, R7 -> 4.
        target = 4 if rnd >= 7 else 3 if rnd >= 6 else 2 if rnd >= 4 else 1
        if self.variant != 'v1' and rnd == 7 and not any(b.get('active') and b['bondId'] == 'lethaniaShip' for b in own['bonds']):
            target = 3
        if self.variant == 'v4' and rnd >= 12 and all(elites[k] for k in ('chess_char_4_02_a', 'chess_char_4_01_a', 'chess_char_4_18_a')):
            target = 5
        buy_indices = by_type['g.buy']
        buy = choose(buy_indices, lambda a: purchase(shop['slots'][a['slot']])) if buy_indices else None
        buy_score = purchase(shop['slots'][acts[buy]['slot']]) if buy is not None else -100
        if buy is not None and buy_score >= 100:
            return buy
        if by_type['g.levelUp'] and shop['level'] < target:
            return choose(by_type['g.levelUp'])
        threshold = 27 if rnd <= 3 else 43 if shop['level'] <= 2 else 53
        if buy is not None and buy_score >= threshold:
            return buy

        # Keep prospective pairs; sell units outside the selected lineup that no
        # longer contribute to the core or have already yielded their merge reward.
        sales=[]
        for i in by_type['g.sell']:
            p=units[acts[i]['uid']]; m=self.meta(p); base=self.base(p)
            if p['uid'] in wanted_ids:
                continue
            keep_pair = not p.get('golden') and counts[base] >= 2
            keep_core = not p.get('golden') and m.get('name') in PRIORITY and not elites[base]
            if not keep_pair and (not keep_core or all(own['hand'])):
                sales.append(i)
        if sales:
            return choose(sales, lambda a: -self.strength(units[a['uid']]))

        if by_type['g.refresh']:
            return choose(by_type['g.refresh'])

        # Strictly improving independent placement potential avoids movement loops.
        # Canonical action serialization breaks every tie, without RNG or history.
        moves=[]
        for i in by_type['g.move']:
            a=acts[i]; p=units[a['uid']]; to=a['to']
            if to['area'] != 'board' or p['uid'] not in wanted_ids:
                continue
            r,c,d=to['row'],to['col'],a.get('dir','RIGHT')
            occupant=tiles.get((r,c))
            benefit=self.position(p,r,c,d,pub)
            if p['uid'] in board:
                benefit-=self.position(p,p['row'],p['col'],p.get('dir','RIGHT'),pub)
                if occupant and occupant['uid']!=p['uid']:
                    # The simulator swaps the other piece to the source tile and
                    # preserves its direction.
                    benefit += self.position(occupant,p['row'],p['col'],occupant.get('dir','RIGHT'),pub)-self.position(occupant,r,c,occupant.get('dir','RIGHT'),pub)
            else:
                benefit+=1000+self.strength(p)
                if occupant:
                    if occupant['uid'] in wanted_ids:
                        continue
                    benefit-=self.strength(occupant)
            if benefit>.1:
                moves.append((benefit,i))
        if moves:
            return min(moves,key=lambda x:(-x[0],stable_action(acts[x[1]])))[1]

        equips=[i for i in by_type['g.equip'] if acts[i]['targetUid'] in board and 'replaceUid' not in acts[i]]
        if equips:
            return choose(equips,lambda a:self.strength(units[a['targetUid']]))
        if by_type['g.ready']:
            return choose(by_type['g.ready'])
        # Temp inventory can block ready; resolve only visible inventory.
        temp={p['uid'] for p in own.get('temp',[]) if p}
        for t in ('g.destroy','g.sell'):
            options=[i for i in by_type[t] if acts[i].get('uid') in temp]
            if options:
                return choose(options)
        for t in ('g.destroy','g.sell','g.command'):
            if by_type[t]:
                return choose(by_type[t])
        return choose(range(len(acts)))
