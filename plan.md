# RL-Based Pokémon Battle Arena: Project Plan (v2)

## 1. Project Overview

A turn-based 2v2 strategy game where a human player competes against four AI opponents of varying intelligence, from a rule-based heuristic bot to Reinforcement Learning (RL) agents trained on increasing volumes of data. Players draft **2 Pokémon each** from a shared pool of **14** using a snake draft, then compete in a round-robin tournament. Both **drafting** and **battling** are learned end-to-end by the RL agents.

**Changes from v1:** 14-Pokémon pool, snake draft, 2v2 battles with both Pokémon active, per-turn actor/move/target selection, softer stamina scaling, turn cap and draw rules, revised RL action space and reward shaping.

---

## 2. Players & AI Tiers

There are 5 participants in every tournament:

1. **Player 1 (User):** Human player via CLI or UI.
2. **Player 2 (Heuristic Bot):** Rule-based AI. Drafts for type coverage and base stats. In battle it favors type advantage, heals when an ally is low, and rotates attackers based on stamina thresholds.
3. **Player 3 (RL, Low Data):** about 5,000 episodes. Learns draft legality and basic attack selection.
4. **Player 4 (RL, Medium Data):** about 50,000 episodes. Learns counter-drafting, stamina rotation, and cooldown timing.
5. **Player 5 (RL, Large Data):** 500,000+ episodes. Learns meta-drafting, focus-fire vs. spread decisions, and long-term resource management.

---

## 3. Game Loop & Tournament Format

### Phase A: Snake Draft

* **Pool:** 14 unique Pokémon.
* **Order:** `P1 → P2 → P3 → P4 → P5 → P5 → P4 → P3 → P2 → P1` (10 picks).
* Each player drafts **2 Pokémon**; 4 remain unpicked.
* The snake order offsets seat advantage: P1 gets the first pick but the last pick, P5 the reverse.

### Phase B: Round-Robin Battles

* Every player battles every other player once (10 matches).
* **Scoring:** Win = 1 point, Draw = 0.5 each, Loss = 0.
* **Tournament winner:** Most points.
* **Tie-breakers (in order):**
  1. Head-to-head result (for two-way ties; for multi-way ties, points among tied players only).
  2. Sum of remaining team HP % across all matches.
  3. Random.

---

## 4. Battle Mechanics

### Format

* **2v2.** Both Pokémon on each side are on the field from the start. No swapping.
* A fainted Pokémon is out for the rest of the match. A player **loses when both of their Pokémon are fainted**.

### Turn Structure

Each round, both players choose **one action simultaneously** (neither sees the opponent's choice). An action is one of:

* **Attack / Heal:** choose **which of your Pokémon acts** (actor), **which move**, and **which target**.
  * Attack targets: an enemy slot (AoE ignores target).
  * Heal targets: an ally slot (including self).
* **Rest:** no actor; a pass that recovers stamina for the whole team.

**Only one Pokémon acts per player per round.** This restriction is permanent (not limited to early game).

**Resolution order:** actions resolve in order of the **Speed of the chosen actors** (ties broken randomly; Rest resolves last). If an actor faints before its action resolves, the action is lost.

### Stamina System

* Every Pokémon starts at **100 Stamina** (cap: 100).
* A move can only be used if `current_stamina >= stamina_cost` (otherwise it is masked/illegal).
* Using a move drains its `stamina_cost` from the actor.
* End-of-round regeneration (starting values, to be tuned):
  * **Acting Pokémon:** +5
  * **Idle Pokémon:** +20
  * **Rest:** +20 to both Pokémon (replaces the normal regen for that round)
* Stamina scales outgoing **attack damage only** (heals are unaffected):

$$
\text{stamina\_coef} = 0.5 + \frac{\text{current\_stamina}}{200}
$$

  Range: 0.5 (0 stamina) to 1.0 (100 stamina). Spamming one attacker lowers its output, so alternating attackers is the better plan.

### Cooldowns

* Powerful moves (AoE, strong heals, nukes) have a `cooldown` in rounds.
* Cooldowns tick down every round for **both** Pokémon, whether acting or idle.
* A move on cooldown cannot be selected.

### Damage Formula

$$
\text{Damage} = \text{attack\_base\_damage} \times \text{type\_modifier} \times \text{other\_modifiers} \times \left(0.5 + \frac{\text{current\_stamina}}{200}\right)
$$

* `type_modifier`: 1.5 (Super Effective), 1.0 (Neutral), 0.5 (Not Very Effective).
* `other_modifiers`: crits (e.g., 5% chance for ×1.5) and damage variance (e.g., uniform 0.9 to 1.1), defaulting to 1.0. Light randomness is included so matchups are not fully solvable.
* **Overkill:** reward and tie-break calculations use **actual HP removed**, not raw formula damage.

### Special Move Categories

* **Single-Target Attack:** Damages one chosen enemy.
* **AoE Attack (e.g., Poison Gas):** Damages **both** enemies. Balanced with a higher stamina cost and/or cooldown.
* **Heal:** Restores HP to a chosen ally (self or partner), capped at max HP.

### Match End & Turn Cap

* **Turn cap: 30 rounds.**
* If the cap is reached, the winner is the side with the higher **total team HP %** (current HP / max HP summed across the team's two Pokémon).
* **Draw:** equal total HP % at the cap, or both teams' last Pokémon faint in the same round. Draws score 0.5 each.

---

## 5. Roster (14 Pokémon)

Each Pokémon has a **Type**, **HP**, **Speed**, and **3 Moves** (1 low-cost basic, 1 signature/utility, 1 high-impact/cooldown). Values for the original 7 carry over from v1; **stats for the 7 new Pokémon are provisional** and should be tuned in the balance sim.

| # | Name | Type | HP | Speed | Signature Mechanics |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | **Charmander** | Fire | 100 | 85 | High burst (*Ember* / *Flamethrower*), burns stamina quickly |
| 2 | **Squirtle** | Water | 120 | 65 | Tanky, defensive/healing utility (*Aqua Ring*) |
| 3 | **Bulbasaur** | Grass | 110 | 70 | Sustain, lifesteal/heal (*Synthesis* / *Leech Seed*) |
| 4 | **Pikachu** | Electric | 90 | 100 | Fastest unit, low-cooldown chip damage (*Quick Attack* / *Thunderbolt*) |
| 5 | **Koffing** | Poison | 105 | 75 | AoE specialist (*Poison Gas* hits both foes) |
| 6 | **Geodude** | Ground | 130 | 50 | High-HP bruiser, heavy-cooldown slam (*Earthquake* / *Rock Throw*) |
| 7 | **Pidgey** | Flying | 95 | 95 | High speed, stamina-efficient (*Gust* / *Wing Attack*) |
| 8 | **Onix** | Rock | 125 | 45 | Slow wall, heavy hitter (*Rock Throw* / *Rock Slide*) |
| 9 | **Machop** | Fighting | 105 | 60 | Physical bruiser, strong low-cost attacks (*Karate Chop* / *Submission*) |
| 10 | **Gastly** | Ghost | 85 | 90 | Glass cannon, fast, hard to counter (*Lick* / *Shadow Ball*) |
| 11 | **Abra** | Psychic | 80 | 105 | Fastest, fragile, high-burst nuke (*Confusion* / *Psychic*) |
| 12 | **Snorlax** | Normal | 150 | 40 | Largest HP pool, slow, self-heal (*Body Slam* / *Rest*-style heal) |
| 13 | **Vulpix** | Fire | 90 | 88 | Fire support, lower burst than Charmander, utility focus (*Ember* / *Will-O-Wisp*-style debuff) |
| 14 | **Staryu** | Water | 85 | 97 | Fast Water attacker, mild heal (*Water Gun* / *Recover*) |

### Type Effectiveness Chart (Extended)

Super-effective (×1.5) matchups, attacker > defender:

* **Fire** > Grass
* **Water** > Fire, Ground, Rock
* **Grass** > Water, Ground, Rock
* **Electric** > Water, Flying
* **Ground** > Fire, Electric, Poison, Rock
* **Poison** > Grass
* **Flying** > Grass, Fighting
* **Rock** > Fire, Flying
* **Fighting** > Normal, Rock
* **Ghost** > Psychic, Ghost
* **Psychic** > Fighting, Poison
* **Normal** > (none; neutral generalist)

**Not very effective (×0.5):** applied when the defender type is super-effective against the attacker's type (reverse pairs), unless overridden in `data/pokemon.json`.

Design check: every type has at least one weakness, and every type except Normal has at least one target. Flying is now countered by Electric and Rock.

---

## 6. Technical & RL Architecture

### Core Engine (Python)

* **State Machine:** Decoupled `GameEngine` that runs headless for fast RL training and plugs into a CLI/UI for human play.
* **Data-Driven Config:** The 14 Pokémon, moves, type chart, and all tunable constants (regen values, turn cap, crit rate, etc.) live in `data/pokemon.json` and `data/config.json`.

### RL Environment (Unified Draft + Battle Gymnasium Env)

Each episode spans a full **Draft → Round-Robin** run so the agent learns how its picks affect tournament results.

* **Observation Space (normalized vector):**
  * **Phase flag:** `0` = Draft, `1` = Battle.
  * **Draft state:** availability mask (14), current pick index (1-10), picks already made by others, own picks.
  * **Battle state (all 4 Pokémon):** type ID, speed, HP %, stamina %, 3 move cooldowns, alive flag, plus round number / rounds remaining to the turn cap. Zeroed out during the draft.
* **Action Space:** `Discrete(27)` with **action masking**:
  * `0-13`: draft Pokémon 1-14.
  * `14-25`: battle action, index = `14 + actor×6 + move×2 + target` (actor ∈ {0,1}, move ∈ {0,1,2}, target ∈ {0,1}: enemy slot for attacks, ally slot for heals).
  * `26`: Rest.
* **Masking rules:**
  * Draft actions: valid only in the draft phase and only for unpicked Pokémon.
  * Battle actions and Rest: valid only in the battle phase.
  * Masked out: fainted actor, move on cooldown, fainted target, `stamina < stamina_cost`.
  * AoE moves ignore the target, so only `target = 0` is valid for them (avoids duplicate actions).
* **Reward Function:**
  * **Battle step shaping:** `+5 × (HP removed from enemies / enemy team max HP)` and `-5 × (HP lost / own team max HP)`. This is normalized by max HP so it scales consistently across rosters (tunable).
  * **Match outcome:** `+10` win, `-10` loss, `0` draw.
  * **Tournament outcome:** `+25` bonus for winning the tournament.
  * Draft decisions are reinforced through these downstream rewards. Optional: a small synergy bonus for type coverage (kept off by default and only enabled if credit assignment proves too weak).

### Training Strategy

* **Algorithm:** `MaskablePPO` (`sb3-contrib`).
* **Randomized draft seat:** The agent's seat (1st to 5th) is randomized each episode.
* **Curriculum:**
  1. **Stage 1:** Train on **single battles** with random teams to learn core battle skills quickly.
  2. **Stage 2:** Fine-tune on the full **draft → round-robin** loop.
* **Compute savings:** Matches not involving the agent are simulated with fixed policies (heuristic bot or frozen checkpoints), not learned.
* **Opponents:** Heuristic bot plus self-play against frozen earlier checkpoints.
* **Checkpointing:** Save models at Low / Medium / Large milestones to populate Players 3, 4, 5.

---

## 7. Development Milestones

* **Milestone 1: Core Engine & Data**
  * Implement `Pokemon`, `Move`, `DraftManager` (snake order), `Battle` (2v2, actor/move/target, speed resolution, stamina/cooldowns, turn cap, draws), and `Tournament`.
  * Build the 14-Pokémon JSON dataset with concrete move numbers (damage, stamina cost, cooldown, heal amount) and the extended type chart.
* **Milestone 1.5: Balance Simulation**
  * Run headless round-robins over all Pokémon pairs/teams with random and heuristic policies.
  * Targets: individual win rates roughly **35-65%**, no dominant pick, and verify the stamina design (see below).
  * Tune regen values, stamina costs, cooldowns, and AoE cost.
* **Milestone 2: Playable CLI & Heuristic Bot**
  * Terminal interface for Player 1 to draft and battle (choose actor, move, target).
  * Heuristic bot with draft and battle logic; verify full tournament execution.
* **Milestone 3: Unified RL Environment & Training**
  * Gymnasium env with phase-based masking, curriculum training, and exported Low / Medium / Large models.
* **Milestone 4: Integration & Evaluation**
  * Run full 5-player tournaments; log draft pick rates, seat-position win rates, and tier win rates to verify skill progression (Low < Medium < Large).

---

## 8. Tunable Parameters (starting values)

| Parameter | Start value | Validate by |
| :-- | :-- | :-- |
| Acting regen / Idle regen / Rest regen | +5 / +20 / +20 | Alternating attackers must beat spamming one |
| Stamina coefficient | `0.5 + s/200` | Same test; if the effect is too weak, raise stamina costs or set acting regen to 0 |
| Turn cap | 30 rounds | Match length distribution in the balance sim |
| Crit chance / variance | 5% ×1.5 / ±10% | Win-rate spread across matchups |
| AoE cost / cooldown | High cost + cooldown | AoE pick rate and win rate |
| Reward shaping weight | 5 (normalized) | Training stability | 