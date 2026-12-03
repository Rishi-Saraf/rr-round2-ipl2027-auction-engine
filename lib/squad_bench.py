"""The given squad against the ten IPL 2027 squads: strength score, department ranks, weakest departments, pitch mix, rival room.

`World` holds everything that does not depend on the given squad and is loaded once. `Context` is the world seen from one squad:
its players are taken out of the auction pool and, in the comparison, off any real squad they sit on. The rivals keep their real purses
and slots in the auction room (Assumption). One seat in the room is the given squad's."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import market as MK
from fastscore_jit import load_jit
from squad_config import LIST_FILES, LIST_FOLDER, ROUND_2_POOL, TEAMS

ROOT = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[1])
DEPTS = ["bat_pp", "bat_mid_pace", "bat_mid_spin", "bat_death", "bowl_pp_pace", "bowl_mid_pace", "bowl_mid_spin", "bowl_death", "wk_depth"]
DEPT_NAME = {"bat_pp": "Powerplay batting", "bat_mid_pace": "Middle-overs batting against pace",
             "bat_mid_spin": "Middle-overs batting against spin", "bat_death": "Death-overs batting",
             "bowl_pp_pace": "Powerplay pace bowling", "bowl_mid_pace": "Middle-overs pace bowling",
             "bowl_mid_spin": "Middle-overs spin bowling", "bowl_death": "Death-overs bowling", "wk_depth": "Wicket-keeping depth"}
DEPT_OVERS = {"bat_pp": "1-6", "bat_mid_pace": "7-15", "bat_mid_spin": "7-15", "bat_death": "16-20", "bowl_pp_pace": "1-6",
              "bowl_mid_pace": "7-15", "bowl_mid_spin": "7-15", "bowl_death": "16-20", "wk_depth": "All"}
PITCH = ["Flat pace roads", "Pace-leaning balanced", "Slow, gripping spin", "High-scoring, spin-heavy"]
PITCH_KEY = {"flat": 0, "pace": 1, "slow": 2, "spin": 2, "high_scoring_spin": 3, "high scoring spin": 3}
PITCH_KEY.update({f"c{i}": i for i in range(4)})
CITY = {"jaipur": "RR", "sawai mansingh": "RR", "guwahati": "RR", "mumbai": "MI", "wankhede": "MI", "chennai": "CSK", "chepauk": "CSK",
        "kolkata": "KKR", "eden gardens": "KKR", "bengaluru": "RCB", "bangalore": "RCB", "chinnaswamy": "RCB", "delhi": "DC",
        "arun jaitley": "DC", "ahmedabad": "GT", "narendra modi": "GT", "lucknow": "LSG", "ekana": "LSG", "hyderabad": "SRH",
        "uppal": "SRH", "mullanpur": "PBKS", "mohali": "PBKS", "chandigarh": "PBKS", "new chandigarh": "PBKS", "dharamsala": "PBKS"}
ENGINES = {"v5": "s3_skills/out/engine_state_v5.pkl", "v42": "inputs/engine/engine_state.pkl"}
ENGINE_NAME = {"v5": "Current ratings", "v42": "Checkpoint ratings"}


class World:
    """The data that does not depend on the squad. The auction pool starts as the Round 2 pool; `use_list` puts another list in its place."""

    def __init__(self, root=ROOT):
        root = self.root = Path(root)
        self.rost = pd.read_csv(root / "s4_squad_audit/out/team_rosters_pid.csv").dropna(subset=["pid"])
        self.rost["pid"] = self.rost.pid.astype(int)
        self.tb = pd.read_csv(root / "s4_squad_audit/out/team_best12_scores.csv")
        self.mix = {t.team: np.array(json.loads(t.fixture_mix), float) for t in self.tb.itertuples()}
        self.order = self.tb.team.tolist()
        self.teams = pd.read_csv(root / "s0_setup/out/teams_2027.csv").set_index("team")
        self.pool = pd.read_csv(root / "s0_setup/out/pool_2027.csv")
        self.price = pd.read_csv(root / "s5_prices/out/price_2027.csv")
        self.pmf = pd.read_csv(root / "s5_prices/out/price_2027_pmf.csv")
        self.roles = pd.read_csv(root / "s2_roles/out/roles.csv")
        self.role_name = self.roles.drop_duplicates("role_id").set_index("role_id").role_name.to_dict()
        self.neigh = pd.read_csv(root / "s2_roles/out/neighbours.csv")
        self.players = pd.read_csv(root / "inputs/data_pack/players.csv").set_index("player_id")
        self.balls = self.roles.groupby("pid").balls.max()
        m = pd.read_csv(root / "inputs/data_pack/matches.csv", usecols=["match_id", "comp_id"])
        cp = pd.read_csv(root / "inputs/data_pack/comps.csv")
        x = pd.read_csv(root / "inputs/data_pack/playing_eleven.csv", usecols=["match_id", "player_id", "is_played"])
        x = x[(x.is_played.astype(str).str.lower() == "true") & x.match_id.isin(m[m.comp_id.isin(cp[cp.comp_name.str.startswith("IPL")].comp_id)].match_id)]
        self.ipl_matches = x.groupby("player_id").match_id.nunique()
        ven = pd.read_csv(root / "inputs/v4_reference/05_venues_fixture_and_skill_weights.csv").set_index("item")
        self.home = {t: ven.loc[f"Home-ground mix: {t}"].to_numpy(float) for t in TEAMS}
        self.home = {t: v / v.sum() for t, v in self.home.items()}
        self._base_os = {int(p): bool(o) for p, o in zip(self.rost.pid, self.rost.overseas)}
        pp = self.pool[self.pool.pid.notna()]
        self._base_os.update({int(p): bool(o) for p, o in zip(pp.pid, pp.overseas)})

        self._lists, self.list_name = {ROUND_2_POOL: (self.pool, self.price, self.pmf, self.neigh)}, ROUND_2_POOL

    def use_list(self, name):
        """The auction list of this run: pool, prices and look-alikes. Asking twice for the same list changes nothing."""
        if name not in self._lists:
            d = self.root / LIST_FOLDER[name]
            self._lists[name] = tuple(pd.read_csv(d / f) for f in LIST_FILES)
        self.pool, self.price, self.pmf, self.neigh = self._lists[name]
        self.list_name = name
        pp = self.pool[self.pool.pid.notna()]
        self._base_os.update({int(p): bool(o) for p, o in zip(pp.pid, pp.overseas)})

    def scorers(self, extra_os, max_os=MK.MAX_PLAYING_OVERSEAS):
        om = {**self._base_os, **{int(k): bool(v) for k, v in extra_os.items()}}
        out = {}
        for e, f in ENGINES.items():
            out[e], st = load_jit(self.root / f, extra_os=om, max_os=max_os, root=self.root)
            self.state_mix = np.asarray(st["params"][1], float)  # RR's own fixture mix, at full precision
            self.params = st["params"]
        return out

    def fixture_mix(self, venue, seat):
        """(mix, description). Half the fixtures at home, half spread over the other nine home grounds (as in the squad audit)."""
        v = re.sub(r"\s+", " ", str(venue or "").strip().lower())
        others = [t for t in TEAMS if t != seat]
        away = np.mean([self.home[t] for t in others], axis=0)
        if not v or v == "none":
            return np.mean([self.mix[t] for t in TEAMS], axis=0), "League-average fixture mix: no home venue is stated (Assumption)"
        code = v.upper() if v.upper() in TEAMS else next((t for k, t in CITY.items() if k in v), None)
        if code == "RR":
            return self.state_mix.copy(), "Rajasthan Royals' home grounds for half the fixtures (Data)"
        if code:
            return self.mix[code] / self.mix[code].sum(), f"{code}'s home ground for half the fixtures (Data)"
        key = next((i for k, i in PITCH_KEY.items() if v == k), None)
        if key is None:
            key = next((i for i, n in enumerate(PITCH) if v == n.lower()), None)
        if key is None:
            raise ValueError(f"Home venue '{venue}' is not known. Use a team code, a home city, or flat, pace, slow or high_scoring_spin.")
        h = np.eye(4)[key]
        return 0.5 * h + 0.5 * away, f"Home pitch stated as '{PITCH[key]}' for half the fixtures (Assumption)"


class Context:
    """The ten-team picture for one given squad."""

    def __init__(self, world, squad, sold=None):
        self.w, self.s = world, squad
        self.roster = squad.pids
        eo = {int(r.pid): bool(r.overseas) for r in squad.players.itertuples() if not pd.isna(r.pid)}
        self.sc = world.scorers(eo, squad.max_play_os)
        rated = self.sc["v5"].row
        self.unrated = [r.player_name for r in squad.players.itertuples() if pd.isna(r.pid) or int(r.pid) not in rated]
        self.mix, self.mix_note = world.fixture_mix(squad.cfg.get("home_venue"), squad.seat)
        for j in self.sc.values():
            j.set_mix(self.mix)
        mine = set(self.roster)
        self.moved = []  # given players who sit on a real squad: taken off it
        self.real = {}
        for t in world.order:
            ids = world.rost[world.rost.team == t].pid.tolist()
            if t == squad.label:
                continue
            gone = [p for p in ids if p in mine]
            if not (t == squad.seat and squad.replaces_in_ranks):
                self.moved += [(t, p) for p in gone]
            self.real[t] = [p for p in ids if p not in mine]
        self.yard = [t for t in world.order if t in self.real and not (squad.replaces_in_ranks and t == squad.seat)]
        self.n_ranked = len(self.yard) + 1
        T = world.teams.copy()
        T["held"] = MK.MAX_SQUAD - T.open_slots
        self.room = T[T.index != squad.seat].copy()
        self.refresh_room()
        self.sold = sold or {}
        self.base = {e: j.expected(self.roster)[0] for e, j in self.sc.items()}
        self._bench = None

    # ---------- gains
    def gains(self, plans):
        """Squad-strength gain of each plan (list of player IDs): v5, v4.2 and their mean."""
        if not len(plans):
            return np.zeros((0, 3))
        R = [self.roster + list(p) for p in plans]
        g5 = self.sc["v5"].many(R)[0] - self.base["v5"]
        g4 = self.sc["v42"].many(R)[0] - self.base["v42"]
        return np.c_[g5, g4, (g5 + g4) / 2]

    # ---------- ten-team benchmark (same method as s7_after_benchmark.py)
    def bench(self):
        if self._bench is None:
            rows, caps = [], []
            for e, j in self.sc.items():
                for t in self.yard:
                    j.set_mix(self.w.mix[t] / self.w.mix[t].sum())
                    ex, fu = j.expected(self.real[t])
                    rows.append({"engine": e, "team": t, "expected": ex, "full": fu})
                    caps.append({"engine": e, "team": t, **dict(zip(j.skills, j.capacities(self.real[t])))})
                j.set_mix(self.mix)
            self._bench = (pd.DataFrame(rows), pd.DataFrame(caps))
        return self._bench

    def state(self, plan=()):
        """Score, rank and department ranks of the given squad with a plan added, under both rating sets."""
        S, K = self.bench()
        out = []
        for e, j in self.sc.items():
            r = self.roster + list(plan)
            ex, fu = j.expected(r)
            cap = dict(zip(j.skills, j.capacities(r)))
            s, k = S[S.engine == e], K[K.engine == e]
            d = {"engine": e, "expected": ex, "rank_expected": int((s.expected.round(3) > round(ex, 3)).sum()) + 1, "full": fu,
                 "rank_full": int((s.full.round(3) > round(fu, 3)).sum()) + 1}
            for x in DEPTS:
                d[f"cap_{x}"] = cap[x]
                d[f"rank_{x}"] = int((k[x].round(3) > round(cap[x], 3)).sum()) + 1
                d[f"avg_{x}"] = float(k[x].mean())
                d[f"best_{x}"] = float(k[x].max())
            out.append(d)
        return pd.DataFrame(out).set_index("engine")

    def weak_departments(self, st=None):
        """Departments from weakest to strongest: mean rank over the two rating sets, then the larger shortfall to the average team."""
        st = self.state() if st is None else st
        rows = []
        for x in DEPTS:
            rk = st[f"rank_{x}"]
            short = float(np.mean([(st.loc[e, f"avg_{x}"] - st.loc[e, f"cap_{x}"]) / st.loc[e, f"avg_{x}"] for e in st.index]))
            rows.append({"department": x, "name": DEPT_NAME[x], "overs": DEPT_OVERS[x], "rank_v5": int(rk["v5"]), "rank_v42": int(rk["v42"]),
                         "mean_rank": float(rk.mean()), "shortfall_to_average": short, "rating": float(st.loc["v5", f"cap_{x}"]),
                         "league_average": float(st.loc["v5", f"avg_{x}"]), "league_best": float(st.loc["v5", f"best_{x}"])})
        return pd.DataFrame(rows).sort_values(["mean_rank", "shortfall_to_average"], ascending=False).reset_index(drop=True)

    # ---------- what each player is worth to the rivals (as in s6a_team_gains.py: full-strength score, v4.2 ratings)
    def team_gains(self, ids):
        G, _ = MK.team_gain_table(self.sc["v42"], self.rival_teams() + [self.our_team()], ids)
        return pd.DataFrame(G.T, index=pd.Index(ids, name="pid"), columns=list(self.room.index) + ["Given squad"])

    def hammer_cap(self):
        mb = self.room.max_bid.tolist() + [self.s.max_bid(0, 0)]
        return MK.hammer_cap([max(x, 0.0) for x in mb])

    # ---------- the teams in the room, as the simulator and the plan search see them
    def refresh_room(self):
        """The highest bid each rival can make (called again after every sale on auction day)."""
        self.room["max_bid"] = [MK.max_bid(r.purse_cr, MK.MIN_SQUAD, r.held) if r.open_slots > 0 else 0.0 for r in self.room.itertuples()]

    def rival_teams(self):
        return [MK.Team(t, list(self.real[t]), float(r.purse_cr), int(r.open_slots), int(r.open_os_slots), int(r.held), mix=self.w.mix[t]) for t, r in self.room.iterrows()]

    def our_team(self):
        s = self.s
        return MK.Team(s.label, list(self.roster), s.purse, s.slots, s.os_slots, s.held, s.held + s.min_buys, mix=self.mix)
