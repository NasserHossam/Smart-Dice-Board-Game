# Smart Dice Board Game: RL Project: speaker notes

Notes for each slide of `Smart_Dice_Board_Game_Presentation.pdf` (same order).

## Slide 1: Smart Dice Board Game

Introduce the project: a snakes-and-ladders style board where the agent chooses the dice value each turn, so it is a controllable reinforcement learning problem. Five algorithms were compared on three boards, then six advanced challenges extended the study. The talk ends with a live demo of the agent learning and playing.

## Slide 2: The game as a Markov decision process

The next square and the reward depend only on the current square and the chosen roll, so the game is an MDP. The state space grows with the board (30, 50, 100 squares); the action space is always 6. Invalid moves are penalised and the agent stays, one consistent rule. An episode is cut after 5 times N rolls. Note that a random player already finishes every game, so the number of rolls and the return are the informative metrics, not success rate.

## Slide 3: Five algorithms from four families

Group B, the tabular methods, are written by hand in NumPy with alpha 0.1, gamma 0.99 and epsilon decaying from 1.0 to 0.05 over the first 70 percent of training. Group A uses Stable-Baselines3 with untuned default-style settings and a two-layer 64-unit network; rewards are scaled by 0.1 inside the networks only. The key difference to explain: Q-Learning bootstraps on the best next action (off-policy), SARSA on the next action it actually takes (on-policy).

## Slide 4: One evaluation rule for all five algorithms

The environment and the greedy policy are both deterministic, so one greedy game is the whole evaluation; success per run is 0 or 100 percent. The convergence rule is strict: the policy must stay good until the end of training, not just touch the optimum once. Hyperparameters were not tuned.

## Slide 5: Every algorithm learned the shortest path

This is the headline result. Total reward per training episode climbs to the best possible return on every board. The tabular methods got there with far fewer environment steps because the state space is tiny and the environment deterministic. Among the deep methods PPO was cheapest (3,500 to 8,500 steps), A2C the most variable.

## Slide 6: Same destination, different routes there

Q-Learning learns the value of the greedy policy no matter how it explores; SARSA learns the value of the exploring policy it actually follows. That is why they can end on different paths of the same length, for example at N30 seed 0 Q-Learning ended on 1, 13, 19, 26, 30 and SARSA on 1, 13, 15, 26, 30. The snake minus 100 result is the clearest difference; the cause being exploration risk is a hypothesis.

## Slide 7: Skipping exploration learns fast, then gets stuck

Six schedules, Q-Learning and SARSA, 10 seeds, on N50, N100 and N200. With epsilon zero the agent still explores a little because Q starts at zero and every step costs minus 1, so untried rolls look better; that is enough to learn fast but not enough to find the best path. With no random actions Q-Learning and SARSA become identical, as theory predicts. This is the exploration and exploitation trade-off, measured: random rolls cost reward now but protect against settling on a worse path.

## Slide 8: The agent optimises the reward, not the intention

Two lessons. First, reward hacking: if a loop pays, a reinforcement learning agent will find it; with ladder plus 100 both algorithms never finished, and a forward-progress bonus that does not charge for moving back did the same. Second, potential-based shaping, F equals gamma times Phi of the next state minus Phi of this state with Phi as progress along the board, is proven not to change the optimal policy, and here it made learning up to about four times faster. The red curve in the figure is the progress bonus: it looks fine early, then collapses into the loop after a few hundred episodes.

## Slide 9: Changing the rules of the game

Challenge 1 shows that with random dice the agent has nothing to choose, so the problem becomes value prediction; exact Markov chain values are the ground truth. Challenge 2 adds a decision back with a one-time shield, solved exactly by policy iteration. Challenge 3 changes the board every episode: the state design decides whether the agent can generalise. Challenge 4 shows the opponent's position only matters when players interact; the bump rule is my own addition. Challenges 5 and 6 come next and on the reward slide.

## Slide 10: DQN against a table on N200 and N400

Two generated boards keep the jump density of N100: N200 with 16 ladders and 16 snakes, N400 with 32 of each. A subtle point: on N200 the best discounted-return policy takes 18 rolls, one more than BFS, because the detour collects an extra ladder. DQN found it in all three seeds after about 197,500 steps; Q-Learning found it with 10,000 episodes after a median of 345 episodes. The network brought no benefit because a one-hot square gives it nothing to generalise from.

## Slide 11: Why use RL when BFS finds the shortest path?

This is the honest conclusion of the graduate extension. With a deterministic, known board BFS wins. With random dice, exact dynamic programming still works on the known model. With a changing board, RL worked without being told the layout but a hand-written rule was better. Say clearly that none of the experiments had an unknown or huge model, which is where reinforcement learning earns its cost.

## Slide 12: Watch it learn, then watch it play

Switch to the browser. First open Watch it learn on N30 and press Train: point out the looping path at episode 0, the path shrinking, and both agents optimal after about six episodes. Then open the live game, play the Random player as the before-training baseline, and a trained Q-Learning seed as the after-training policy: 4 rolls, return 139. The learning loop in the page is the same code as the report's results, so this is the real algorithm, not a recording.
