"""Multi-seat team observation encoder, Cross-Seat Transformer, and CTDE CoopPolicy."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from .catalog import GameCatalog, get_catalog
from .codec import (
    CONT_DIM,
    NUM_CAT_FIELDS,
    NUM_TOKENS,
    VALUE_CLS_IDX,
    _fill_features_numpy,
    compute_team_pool_context,
    encode_frame_into,
)
from .distributional import VALUE_BINS, VALUE_MAX, VALUE_MIN, expected_value
from .model import PolicyConfig, StrongholdPolicyNet, inventory_positions


def team_token_count(frame: Mapping[str, Any]) -> int:
    """Compute per-seat token width `N >= NUM_TOKENS` covering all 4 seats' temp inventories."""
    max_temp = len((frame.get("own") or {}).get("temp") or ())
    for entry in frame.get("team") or ():
        tlen = len((entry.get("own") or {}).get("temp") or ())
        if tlen > max_temp:
            max_temp = tlen
    return NUM_TOKENS + max(0, max_temp - 5)


def encode_team_into(
    frame: Mapping[str, Any],
    catalog: GameCatalog,
    cat: np.ndarray,
    cont: np.ndarray,
    valid: np.ndarray,
    prep: Mapping[int, int] | list[int] | tuple[int, ...],
    *,
    own_encoded: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    """Populate 4 relative-seat observation blocks `(4, N, ...)` in place."""
    n = cat.size // (4 * NUM_CAT_FIELDS)
    cat = cat.reshape(4, n, NUM_CAT_FIELDS)
    cont = cont.reshape(4, n, CONT_DIM)
    valid = valid.reshape(4, n)

    seat = int(frame["seat"])
    players = {int(p["seat"]): p for p in frame["pub"]["players"]}
    own_by_seat = {int(p["seat"]): p["own"] for p in frame["team"]}
    detail_by_seat = {int(p["seat"]): p.get("detail") for p in frame["team"]}
    if detail_by_seat.get(seat) is None and frame.get("detail") is not None:
        detail_by_seat[seat] = frame["detail"]
    meta_by_seat = {int(p["seat"]): p for p in frame["teamMeta"]}
    actor_id = players[seat]["playerId"]
    pair = next((p for p in frame["pub"].get("bossPairs") or [] if actor_id in p), [])

    coords: dict[str, dict[int, Mapping[str, Any]]] = {}
    for m in frame["teamMeta"]:
        mate = m.get("bossMate")
        if mate:
            coords[mate["playerId"]] = {int(u["uid"]): u for u in mate["units"]}

    for rel in range(4):
        s = (seat + rel) % 4
        p = players[s]
        own = own_by_seat[s]
        if rel == 0 and own_encoded is not None:
            np.copyto(cat[0], own_encoded[0])
            np.copyto(cont[0], own_encoded[1])
            np.copyto(valid[0], own_encoded[2])
        else:
            mock = {
                "phase": frame["phase"],
                "pub": frame["pub"],
                "own": own,
                "detail": detail_by_seat.get(s),
            }
            team_ctx = compute_team_pool_context(frame, catalog, for_seat=s)
            _fill_features_numpy(mock, catalog, cat[rel], cont[rel], valid[rel], int(prep[s]), team_ctx=team_ctx)

        # Token 1 carries public seat relationship, readiness, Boss pairing, and draft turn state.
        f = cont[rel, 1]
        f[:] = 0.0
        f[:12] = [
            1.0,
            float(p["alive"]),
            float(p.get("ready", False)),
            float(p["playerId"] in pair and s != seat),
            s / 3.0,
            rel / 3.0,
            float(p.get("shopLevel", 1)) / 6.0,
            float(p.get("boardCount", 0)) / 12.0,
            float(frame["pub"].get("teamLp") or 0) / 120.0,
            float(prep[s]) / 80.0,
            float(bool(meta_by_seat[s].get("bossMate"))),
            float(s == seat),
        ]
        mate = meta_by_seat[s].get("bossMate") or {}
        f[12] = float(mate.get("side") == "R")
        f[13] = float(mate.get("side") == "L")
        draft = (
            frame["pub"].get("draft")
            if frame["phase"] == "BAND_DRAFT"
            else frame["pub"].get("sp")
            if frame["phase"] == "SP_DRAFT"
            else None
        )
        if draft and p["playerId"] in (draft.get("order") or []):
            order = draft["order"]
            picks = draft.get("picks") or {}
            f[14] = order.index(p["playerId"]) / max(1, len(order) - 1)
            f[15] = 1.0
            f[16] = float(draft.get("turn") == p["playerId"])
            f[17] = float(p["playerId"] in picks and picks[p["playerId"]] is not None)
            f[18] = float((draft.get("skipsLeft") or {}).get(p["playerId"], 0)) / 2.0
            f[19] = sum(x not in picks or picks[x] is None for x in order) / max(1, len(order))

        world = coords.get(p["playerId"], {})
        for unit in own.get("board") or []:
            w = world.get(int(unit["uid"]))
            if w:
                idx = 12 + (int(unit["row"]) - 9) * 9 + int(unit["col"]) - 2
                cont[rel, idx, 18] = float(w["y"]) / 12.0
                cont[rel, idx, 19] = float(w["x"]) / 20.0
                cat[rel, idx, 11] = {"RIGHT": 1, "UP": 2, "LEFT": 3, "DOWN": 4}.get(w.get("dir"), 0)


def encode_coop_frame(
    frame: Mapping[str, Any],
    catalog: GameCatalog | None = None,
    *,
    prep_by_seat: Mapping[int, int] | list[int] | tuple[int, ...] = (0, 0, 0, 0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]:
    """Encode a 4-seat coop frame into `[5*N, ...]` tensors + `FastActionDecoder`."""
    cat = catalog if catalog is not None else get_catalog()
    n = team_token_count(frame)
    cat_np = np.empty((5 * n, NUM_CAT_FIELDS), dtype=np.int32)
    cont_np = np.empty((5 * n, CONT_DIM), dtype=np.float32)
    valid_np = np.empty(5 * n, dtype=np.bool_)

    seat = int(frame["seat"])
    team_ctx = compute_team_pool_context(frame, cat, for_seat=seat)
    decoder = encode_frame_into(
        frame,
        cat,
        cat_np[:n],
        cont_np[:n],
        valid_np[:n],
        prep_steps=int(prep_by_seat[seat]),
        team_ctx=team_ctx,
    )
    encode_team_into(
        frame,
        cat,
        cat_np[n:],
        cont_np[n:],
        valid_np[n:],
        prep_by_seat,
        own_encoded=(cat_np[:n], cont_np[:n], valid_np[:n]),
    )
    return (
        torch.from_numpy(cat_np.astype(np.int64)),
        torch.from_numpy(cont_np),
        torch.from_numpy(valid_np),
        decoder,
    )


class SmallTeamEncoder(nn.Module):
    """Per-seat token Transformer + 4-query pooling + 2-layer Cross-Seat Transformer."""

    def __init__(self, catalog: GameCatalog, width: int = 128) -> None:
        super().__init__()
        self.width = width
        sizes = (
            [16, catalog.num_entities]
            + [catalog.num_items] * 6
            + [catalog.num_bands + 1, catalog.num_bonds + 1, catalog.num_stages, 5]
        )
        self.emb = nn.ModuleList(nn.Embedding(n, width) for n in sizes)
        self.register_buffer("embedding_offsets", torch.tensor([0] + list(np.cumsum(sizes)[:-1])), persistent=False)
        self.vectorized_embeddings = True
        self.slot = nn.Embedding(NUM_TOKENS, width)
        self.seat = nn.Embedding(4, width)
        self.cont = nn.Sequential(nn.Linear(CONT_DIM, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        layer = nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(4, width) * 0.02)
        self.pool = nn.MultiheadAttention(width, 4, batch_first=True)
        cross_layer = nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.cross_seat = nn.TransformerEncoder(cross_layer, 2, enable_nested_tensor=False)

    @torch.no_grad()
    def seed_from_actor(self, actor: StrongholdPolicyNet) -> None:
        """Carry over entity/equipment/bond semantics from a solo backbone via orthogonal projection."""
        gen = torch.Generator().manual_seed(20261201)
        d_in = actor.cfg.d_model
        if d_in >= self.width:
            projection = torch.linalg.qr(torch.randn(d_in, self.width, generator=gen), mode="reduced").Q
        else:
            projection = torch.linalg.qr(torch.randn(self.width, d_in, generator=gen), mode="reduced").Q.T
        tables = [actor.seg_emb.weight, actor.entity_emb.weight + actor.bond_prior_proj(actor.entity_bond_table)]
        tables += [actor.equip_emb.weight + actor.equip_slot_emb.weight[j] for j in range(6)]
        tables += [actor.band_emb.weight, actor.bond_emb.weight, actor.stage_emb.weight, actor.dir_emb.weight]
        for emb, table in zip(self.emb, tables):
            emb.weight.copy_(table @ projection)
        self.slot.weight.copy_(actor.slot_emb.weight @ projection)

    def forward(self, cat: torch.Tensor, cont: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = cat.shape[0]
        n = cat.numel() // (b * 4 * NUM_CAT_FIELDS)
        cat = cat.reshape(b * 4, n, NUM_CAT_FIELDS).long()
        cont = cont.reshape(b * 4, n, CONT_DIM).float()
        valid = valid.reshape(b * 4, n)
        x = self.cont(cont) + inventory_positions(self.slot, n)[None]
        if self.vectorized_embeddings:
            pieces = [
                torch.cat((e.weight.new_zeros((1, self.width)), e.weight[1:]), dim=0) if 2 <= i < 8 else e.weight
                for i, e in enumerate(self.emb)
            ]
            table = torch.cat(pieces, dim=0)
            flat_idx = (cat + self.embedding_offsets).reshape(-1, NUM_CAT_FIELDS)
            x = x + nn.functional.embedding_bag(flat_idx, table, mode="sum").reshape(b * 4, n, self.width)
        else:
            for i, emb in enumerate(self.emb):
                y = emb(cat[:, :, i])
                if 2 <= i < 8:
                    y = y * (cat[:, :, i] > 0).unsqueeze(-1)
                x = x + y
        x = x + self.seat.weight.repeat(b, 1).unsqueeze(1)
        x = self.encoder(self.norm(x), src_key_padding_mask=~valid)
        q = self.queries.unsqueeze(0).expand(b * 4, -1, -1)
        pooled, _ = self.pool(q, x, x, key_padding_mask=~valid, need_weights=False)
        pooled = self.cross_seat(pooled.reshape(b, 16, self.width))
        return pooled, x.reshape(b, 4, n, self.width)


class CoopPolicy(StrongholdPolicyNet):
    """CTDE 4-seat policy: mid/top residual team fusion + Two-Hot centralized Critic + multi-task aux head."""

    def __init__(self, catalog: GameCatalog | None = None, config: PolicyConfig | None = None, variant: str = "team") -> None:
        cat = catalog if catalog is not None else get_catalog()
        cfg = config if config is not None else PolicyConfig()
        super().__init__(cat, cfg)
        self.variant = variant
        self.team_encoder = SmallTeamEncoder(cat)
        self.team_project = nn.Linear(128, cfg.d_model)
        self.team_mid_norm = nn.LayerNorm(cfg.d_model)
        self.team_mid_attention = nn.MultiheadAttention(cfg.d_model, 8, batch_first=True)
        self.team_mid_out = nn.Linear(cfg.d_model, cfg.d_model)
        nn.init.zeros_(self.team_mid_out.weight)
        nn.init.zeros_(self.team_mid_out.bias)

        self.team_attention = nn.MultiheadAttention(cfg.d_model, 8, batch_first=True)
        self.team_out = nn.Linear(cfg.d_model, cfg.d_model)
        nn.init.zeros_(self.team_out.weight)
        nn.init.zeros_(self.team_out.bias)
        self.team_norm = nn.LayerNorm(cfg.d_model)

        self.critic_encoder = SmallTeamEncoder(cat)
        self.critic_own_proj = nn.Sequential(nn.Linear(cfg.d_model, 256), nn.LayerNorm(256), nn.GELU())
        self.critic_team_proj = nn.Sequential(nn.Flatten(1), nn.Linear(16 * 128, 256), nn.LayerNorm(256), nn.GELU())
        self.critic_head = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, VALUE_BINS))
        nn.init.zeros_(self.critic_head[-1].weight)
        nn.init.zeros_(self.critic_head[-1].bias)
        self.register_buffer("value_bins", torch.linspace(VALUE_MIN, VALUE_MAX, VALUE_BINS), persistent=False)

        self.aux_head = nn.Sequential(nn.Linear(cfg.d_model, 256), nn.GELU(), nn.Linear(256, 4))

        visible = torch.zeros(NUM_TOKENS, dtype=torch.bool)
        visible[:4] = True
        visible[5:63] = True
        visible[87:] = True
        self.register_buffer("public_token_mask", visible, persistent=False)

        self._team_value: torch.Tensor | None = None
        self._team_value_logits: torch.Tensor | None = None

    def encode_tokens(
        self,
        cat_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        compute_value: bool = True,
    ) -> torch.Tensor:
        if cat_ids.shape[1] % 5 != 0 or cat_ids.shape[1] < 5 * NUM_TOKENS:
            raise ValueError(f"Expected 5*N coop token blocks (>= {5 * NUM_TOKENS}), got {cat_ids.shape[1]}")
        n = cat_ids.shape[1] // 5
        cat_ids = cat_ids.long()
        cont_feats = cont_feats.float()
        own_cat = cat_ids[:, :n]
        own_cont = cont_feats[:, :n]
        own_valid = valid_mask[:, :n]
        tc = cat_ids[:, n:].reshape(-1, 4, n, NUM_CAT_FIELDS)
        tf = cont_feats[:, n:].reshape(-1, 4, n, CONT_DIM)
        tv = valid_mask[:, n:].reshape(-1, 4, n)

        ctx = None
        ctx_valid = None
        if self.variant == "team":
            # Actor-only public projection: mask private economy, shop offers, rewards, choices, and leaks.
            ac = tc.clone()
            af = tf.clone()
            av = tv & torch.cat((self.public_token_mask, torch.ones(n - NUM_TOKENS, dtype=torch.bool, device=tv.device)))
            ac[:, :, 5, :] = 0
            ac[:, :, 5, 0] = 5
            ac[:, :, 5, 8] = tc[:, :, 5, 8]
            af[:, :, 5, :] = 0.0
            af[:, :, 2, 27] = 0.0
            pooled, units = self.team_encoder(ac, af, av)
            mate = tf[:, :, 1, 3] > 0.5
            mate_idx = mate.long().argmax(1)
            batch = torch.arange(len(tc), device=tc.device)
            spatial = units[batch, mate_idx, 12:48]
            spatial_valid = av[batch, mate_idx, 12:48] & mate.any(1)[:, None] & (tf[batch, mate_idx, 1, 10] > 0.5)[:, None]
            ctx = self.team_project(torch.cat((pooled, spatial), dim=1))
            ctx_valid = torch.cat((torch.ones((len(tc), 16), dtype=torch.bool, device=tc.device), spatial_valid), dim=1)

        x = self._embed_own_tokens(own_cat, own_cont)
        pad_mask = ~own_valid
        layers = self.encoder.layers
        mid = len(layers) // 2
        for layer in layers[:mid]:
            x = layer(x, src_key_padding_mask=pad_mask)
        if ctx is not None and mid > 0:
            mid_update, _ = self.team_mid_attention(
                self.team_mid_norm(x), ctx, ctx, key_padding_mask=~ctx_valid, need_weights=False
            )
            x = x + self.team_mid_out(mid_update)
        for layer in layers[mid:]:
            x = layer(x, src_key_padding_mask=pad_mask)
        h = self.out_drop(self.out_norm(x))
        if ctx is not None:
            update, _ = self.team_attention(
                self.team_norm(h), ctx, ctx, key_padding_mask=~ctx_valid, need_weights=False
            )
            h = h + self.team_out(update)

        if compute_value:
            cp, _ = self.critic_encoder(tc, tf, tv)
            own_v = self.critic_own_proj(h[:, VALUE_CLS_IDX])
            team_v = self.critic_team_proj(cp)
            logits = self.critic_head(torch.cat((own_v, team_v), dim=-1)).float()
            self._team_value_logits = logits
            self._team_value = expected_value(logits, self.value_bins)
        else:
            self._team_value_logits = None
            self._team_value = None
        return h

    def predict_values(self, g_val: torch.Tensor) -> torch.Tensor:
        if self._team_value is None:
            raise RuntimeError("CoopPolicy critic requires compute_value=True")
        return self._team_value

    def predict_value_logits(self) -> torch.Tensor:
        if self._team_value_logits is None:
            raise RuntimeError("CoopPolicy critic logits require compute_value=True")
        return self._team_value_logits

    def predict_aux(self, g_val: torch.Tensor) -> torch.Tensor:
        return self.aux_head(g_val).float()

    def configure_trainable(self, stage: str = "full") -> None:
        """Select trainable parameter groups: 'critic', 'adapter', or 'full'."""
        if stage not in ("critic", "adapter", "full"):
            raise ValueError(f"Unsupported trainable stage: {stage!r}")
        for name, p in self.named_parameters():
            is_critic = name.startswith(("critic_encoder.", "critic_own_proj.", "critic_team_proj.", "critic_head."))
            is_adapter = name.startswith(("team_encoder.", "team_project.", "team_attention.", "team_out.", "team_norm.", "team_mid_"))
            is_legacy_value = name.startswith("value_head.")
            want = (not is_legacy_value) and (
                is_critic or (stage != "critic" and is_adapter and self.variant == "team") or stage == "full"
            )
            p.requires_grad_(want)


def adapt_solo_cont_proj_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Zero-pad legacy `CONT_DIM=28` `cont_proj.0.weight` to `CONT_DIM=36` for warm-starting."""
    w = state_dict.get("cont_proj.0.weight")
    if w is not None and w.ndim == 2 and w.shape[1] < CONT_DIM:
        out = dict(state_dict)
        padded = w.new_zeros((w.shape[0], CONT_DIM))
        padded[:, : w.shape[1]] = w
        out["cont_proj.0.weight"] = padded
        return out
    return state_dict


def load_coop_checkpoint(
    path: str | Path,
    catalog: GameCatalog | None = None,
    *,
    variant: str = "team",
    device: torch.device | str = "cpu",
) -> tuple[CoopPolicy, dict[str, Any]]:
    """Load either a native CoopPolicy checkpoint or warm-start from a solo StrongholdPolicyNet checkpoint."""
    cat = catalog if catalog is not None else get_catalog()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = PolicyConfig.from_dict(payload["config"])
    cfg = replace(cfg, dropout=0.0)
    is_coop = "coop" in payload
    if is_coop:
        variant = payload["coop"].get("variant", variant)
    model = CoopPolicy(cat, cfg, variant=variant)
    sd = adapt_solo_cont_proj_state_dict(payload["state_dict"])
    incompatible = model.load_state_dict(sd, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {incompatible.unexpected_keys}")
    if is_coop and incompatible.missing_keys:
        raise RuntimeError(f"Missing coop checkpoint keys: {incompatible.missing_keys}")
    if not is_coop:
        allowed_prefixes = ("team_", "critic_", "aux_head.")
        bad = [k for k in incompatible.missing_keys if not k.startswith(allowed_prefixes)]
        if bad:
            raise RuntimeError(f"Missing solo backbone keys: {bad}")
        model.team_encoder.seed_from_actor(model)
        model.critic_encoder.seed_from_actor(model)
    return model.to(device), dict(payload.get("extra") or {})
