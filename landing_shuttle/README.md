# Landing Shuttle

This example explores the `LunarLander-v3` environment.

## Learning Plan

1. **Manual baseline**
   - [x] Copy Gymnasium's `heuristic` into `ManualAgent` (mean ~264 over 20 seeds)
   - [ ] Evaluation script: mean reward over N seeds, no rendering
   - [ ] Write my own controller variant and compare
2. **Monte Carlo (tabular)**
   - [ ] Discretize the observation into bins
   - [ ] On-policy epsilon-greedy MC control with a Q-table (exploring starts impossible with `reset()`)
   - [ ] Plot learning curve (mean reward per 100 episodes)
   - [ ] Compare bin sizes and against the manual baseline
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
