"""
watch_it_learn.py - Q-Learning and SARSA learn the game from scratch, live, side by side.

Opened from the sidebar of:  streamlit run app/live_game.py

Both agents start with an empty Q-table (all zeros) and learn only from playing. After every episode the page
shows each agent's CURRENT greedy path on the board and adds a point to the learning curves, so you can watch
the path shrink from wandering (or looping) to the BFS minimum. The training loop is the same as
src/tabular.py (same update rules, epsilon schedule, random seeds and tie-breaking): with the same board, seed
and number of episodes it produces exactly the same Q-table. Nothing is saved; results/ is never touched.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("app", "src"):
    sys.path.insert(0, str(ROOT / sub))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from board_view import board_svg  # noqa: E402
from env import BOARDS, SmartDiceEnv, bfs_min_rolls  # noqa: E402
from tabular import epsilon_greedy  # noqa: E402

ALGOS = {"qlearning": ("Q-Learning", "#2563eb"), "sarsa": ("SARSA", "#d97706")}
ALPHA, GAMMA, EPS_START, EPS_END, EPS_FRAC = 0.1, 0.99, 1.0, 0.05, 0.7      # the settings of src/tabular.py
DEFAULT_EPISODES = {"N30": 100, "N50": 150, "N100": 250}


# --------------------------------------------------------------------------- learning (mirrors src/tabular.py)
def new_agent(board: str, seed: int, episodes: int) -> dict:
    env = SmartDiceEnv(board)
    return {"env": env, "Q": np.zeros((env.n, 6)), "rng": np.random.default_rng(seed),
            "decay": (EPS_END / EPS_START) ** (1.0 / max(1, int(EPS_FRAC * episodes))), "eps": EPS_START,
            "greedy_rolls": [], "train_return": [], "first_optimal": None}


def train_one_episode(agent: dict, algo: str, ep: int, seed: int):
    env, Q, rng, eps = agent["env"], agent["Q"], agent["rng"], agent["eps"]
    obs, _ = env.reset(seed=seed if ep == 1 else None)
    a = epsilon_greedy(Q[obs], eps, rng)
    ret, done = 0.0, False
    while not done:
        nobs, r, term, trunc, _ = env.step(a)
        ret += r
        na = epsilon_greedy(Q[nobs], eps, rng)
        if term:
            target = r
        elif algo == "sarsa":
            target = r + GAMMA * Q[nobs, na]
        else:
            target = r + GAMMA * Q[nobs].max()
        Q[obs, a] += ALPHA * (target - Q[obs, a])
        obs, a = nobs, na
        done = term or trunc
    agent["eps"] = max(EPS_END, eps * agent["decay"])
    return ret


def greedy_route(board: str, Q: np.ndarray):
    """The path the agent would take right now (greedy, ties -> lowest roll). Returns (route, finished, rolls)."""
    env = SmartDiceEnv(board)
    obs, _ = env.reset()
    route, done, term = [1], False, False
    while not done:
        obs, _, term, trunc, _ = env.step(int(np.argmax(Q[obs])))
        route.append(env.square)
        done = term or trunc
    return route, bool(term), env.steps


# --------------------------------------------------------------------------- page
st.set_page_config(page_title="Smart Dice: watch it learn", page_icon="🧠", layout="wide")
st.title("🧠 Watch it learn: Q-Learning vs SARSA")
st.caption("Both agents start knowing nothing (every Q-value is 0) and learn only by playing. After each training "
           "episode the board shows the path each agent would take right now if it stopped exploring. "
           "Same algorithm and settings as src/tabular.py; nothing is saved.")

with st.sidebar:
    st.header("Training setup")
    board = st.selectbox("Board", list(DEFAULT_EPISODES))
    episodes = st.slider("Training episodes", 20, 2000, DEFAULT_EPISODES[board], 10,
                         help="Epsilon decays from 1.0 to 0.05 over the first 70% of these episodes, as in the report.")
    seed = st.number_input("Seed", 0, 10_000, 0)
    delay = st.slider("Seconds per episode", 0.0, 0.5, 0.05, 0.01)
    st.divider()
    st.markdown(f"**{board}**: BFS minimum **{bfs_min_rolls(BOARDS[board])} rolls**  \n"
                f"alpha {ALPHA}, gamma {GAMMA}, epsilon {EPS_START} → {EPS_END} over {int(EPS_FRAC * 100)}% of training")
    st.markdown("Dashed line = the agent's current greedy path. 🟦 Q-Learning, 🟧 SARSA.")

cfg = (board, int(episodes), int(seed))
if st.session_state.get("learn_cfg") != cfg or "learn" not in st.session_state:
    st.session_state.learn_cfg = cfg
    st.session_state.learn = {"episode": 0, "agents": {a: new_agent(board, int(seed), int(episodes)) for a in ALGOS}}

c1, c2, c3, _ = st.columns([1, 1, 1, 3])
train = c1.button("▶ Train", type="primary", use_container_width=True)
one = c2.button("⏭ One episode", use_container_width=True)
if c3.button("↺ Reset", use_container_width=True):
    st.session_state.learn = {"episode": 0, "agents": {a: new_agent(board, int(seed), int(episodes)) for a in ALGOS}}

bfs = bfs_min_rolls(BOARDS[board])
cols = st.columns(2)
boxes = {}
for col, algo in zip(cols, ALGOS):
    with col:
        st.subheader(ALGOS[algo][0])
        boxes[algo] = {"metrics": st.empty(), "board": st.empty()}
status = st.empty()
st.markdown("**Greedy path length during training** (rolls ÷ BFS minimum; 1.0 = optimal, 5 = did not finish or 5× too long)")
chart_rolls = st.empty()
st.markdown("**Reward per training episode** (includes the random exploratory rolls)")
chart_return = st.empty()


def step_episode():
    L = st.session_state.learn
    if L["episode"] >= episodes:
        return
    L["episode"] += 1
    for algo, agent in L["agents"].items():
        ret = train_one_episode(agent, algo, L["episode"], int(seed))
        _, finished, rolls = greedy_route(board, agent["Q"])
        agent["train_return"].append(ret)
        agent["greedy_rolls"].append(rolls if finished else None)
        optimal = finished and rolls == bfs
        if optimal and agent["first_optimal"] is None:
            agent["first_optimal"] = L["episode"]
        if not optimal:
            agent["first_optimal"] = None        # must stay optimal from then on


def render():
    L = st.session_state.learn
    ep = L["episode"]
    for algo, agent in L["agents"].items():
        name, color = ALGOS[algo]
        route, finished, rolls = greedy_route(board, agent["Q"])
        with boxes[algo]["metrics"].container():
            m1, m2, m3 = st.columns(3)
            m1.metric("Episode", f"{ep} / {episodes}")
            m2.metric("Epsilon (exploration)", f"{agent['eps'] if ep else EPS_START:.2f}")
            m3.metric("Greedy path now", f"{rolls} rolls" if finished else "does not finish",
                      help=f"BFS minimum = {bfs}")
        shown = route if len(route) <= 4 * BOARDS[board].n else route[: 4 * BOARDS[board].n]
        boxes[algo]["board"].markdown(board_svg(BOARDS[board], route[-1], [], route=shown, token_color=color, uid=algo),
                                      unsafe_allow_html=True)
    if ep:
        idx = pd.RangeIndex(1, ep + 1, name="episode")
        ratio = {ALGOS[a][0]: [min(5.0, r / bfs) if r is not None else 5.0 for r in ag["greedy_rolls"]]
                 for a, ag in L["agents"].items()}
        ratio["optimal (BFS)"] = [1.0] * ep
        chart_rolls.line_chart(pd.DataFrame(ratio, index=idx), height=240,
                               color=[ALGOS["qlearning"][1], ALGOS["sarsa"][1], "#9ca3af"])   # column order
        chart_return.line_chart(pd.DataFrame({ALGOS[a][0]: ag["train_return"] for a, ag in L["agents"].items()}, index=idx),
                                height=220, color=[ALGOS["qlearning"][1], ALGOS["sarsa"][1]])
        msgs = []
        for a, ag in L["agents"].items():
            fo = ag["first_optimal"]
            msgs.append(f"**{ALGOS[a][0]}**: " + (f"optimal ({bfs} rolls) since episode {fo}" if fo else "not optimal yet"))
        (status.success if all(ag["first_optimal"] for ag in L["agents"].values()) else status.info)(" · ".join(msgs))
    else:
        status.info("Press ▶ Train to start, or ⏭ One episode to learn one game at a time. "
                    "At episode 0 every Q-value is 0, so the greedy path just rolls 1 each time.")


if one:
    step_episode()
render()
if train:
    redraw_every = 1 if episodes <= 300 else 5
    while st.session_state.learn["episode"] < episodes:
        step_episode()
        if st.session_state.learn["episode"] % redraw_every == 0 or st.session_state.learn["episode"] == episodes:
            render()
            time.sleep(delay)
