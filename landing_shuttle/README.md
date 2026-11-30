# Landing Shuttle

This example explores the `LunarLander-v3` environment.

## Lessons Learned

### Breaking ties is important in the action selection.

If everything gets initialized to zero, then the greedy picker will always choose the same action in the beginning. This makes exploration much harder when entering new states.

### The discount factor depends on episode length 

If the episode takes about 1000 steps to reach a high reward, then the discount should be closer to 1. Otherwise, only near-term rewards are prioritized, which are sparse.


## Learning Plan

1. **Manual baseline**
	- [x] Copy Gymnasium's `heuristic` into `ManualAgent` (mean ~264 over 20 seeds)
	- [x] Evaluation script: mean reward over N seeds, no rendering
	- [x] Write my own controller variant and compare
2. **Monte Carlo (tabular)**
	- [x] Discretize the observation into bins
	- [x] On-policy epsilon-greedy MC control with a Q-table (exploring starts impossible with `reset()`)
	- [x] Plot learning curve (mean reward per 100 episodes)
	- [x] Compare bin sizes and against the manual baseline
    - [ ] Try improving the method so it has a reasonable performance.
3. **TD methods (bridge)**
	- [ ] Q-learning / SARSA on the same bins
	- [ ] Tile coding instead of plain bins
4. **DQN**
	- [ ] Neural network Q(s, a) on the raw 8-float observation
	- [ ] Replay buffer and target network
	- [ ] Reach a mean reward of 200
5. **PPO**
	- [ ] Policy and value networks with the clipped objective
	- [ ] Compare against Stable-Baselines3 PPO as a reference
