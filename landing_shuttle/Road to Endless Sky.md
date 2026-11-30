# Road to Endless Sky

A learning roadmap toward an RL bot that plays [Endless Sky](https://github.com/endless-sky/endless-sky) well. It covers what to learn, how to model the agent, and smaller experiments to do first.

## First: what does "optimal" mean here?

Endless Sky isn't one problem. It's at least four, and they need different tools:

| Layer | What it is | Best tool |
|---|---|---|
| **Flight and combat** | Real-time control: turning, thrust, inertia, aiming, several enemies | **Deep RL** (PPO or SAC). This is where RL is clearly the right tool. |
| **Trading and route choice** | A graph of systems with prices, fuel and jump costs | Mostly **planning** (DP, graph search). RL is optional. |
| **Outfitting** | A packing problem over mass, space, energy and heat | Search or optimization, perhaps a learned value function |
| **Missions, reputation, story** | Long horizon, sparse reward, scripted events | Hierarchical RL plus hand-written rules, or ignore it |

An agent that is "optimal at everything" is a research project, not a hobby project. Pick a concrete objective. Good first ones are **"maximize credits per in-game day from a fixed start"** or **"win as many N-vs-M fights as possible."** Expand later.

One lesson to take from this table: if you know the prices, the trading layer is a shortest-path or knapsack problem. Learning when *not* to use RL is part of the roadmap.

---

## Learning roadmap

### Phase 1: Finish deep RL basics (the current LunarLander plan)

- DQN from scratch: replay buffer, target network, Double DQN. Aim for a mean of ≥200 on LunarLander.
- PPO from scratch: GAE, clipping, value loss, entropy bonus, vectorized envs.
- Compare against **CleanRL**'s single-file implementations. They're better references than SB3 because you can read every line.
- Reading: Sutton & Barto chapters 9–13 (function approximation, policy gradient), OpenAI *Spinning Up*, and the blog post *"The 37 Implementation Details of PPO"*.

### Phase 2: Continuous control and RL engineering

- `LunarLanderContinuous` with SAC and PPO, using continuous thrust like a ship.
- Learn the tools: TensorBoard or W&B logging, fixed seeds, running 3–5 seeds per config, observation and reward normalization, frame-skip.
- Learn why environment throughput matters. Combat agents need 10⁷–10⁹ steps, so step speed becomes your bottleneck.

### Phase 3: Build your own environments (the most important phase)

- Write Gymnasium environments yourself, including the physics. Most of the work on the Endless Sky bot will be environment design, not algorithms.
- Learn how to observe a variable number of entities: top-K nearest versus Deep Sets versus attention or transformer encoders.
- Reward shaping, curriculum learning, and spotting reward hacking.

### Phase 4: Structure and scale

- **Imitation learning**: behaviour cloning and DAgger. This matters because Endless Sky's built-in NPC AI (`AI.cpp`) is a free expert to clone, which gives you a warm start before RL.
- **Hierarchical RL**: options, or a high-level manager over low-level skills.
- **Self-play and multi-agent RL**: league training, beating past versions of yourself.
- **Planning**: MCTS, and AlphaZero on a small game. This is useful for the strategic layer.
- Optional: JAX-based environments (gymnax, PureJaxRL, Craftax) for 1000× faster training.

### Phase 5: Endless Sky integration

See the modelling section below.

---

## How to model the Endless Sky bot

### 1. Interface: build a bridge into the game, don't use pixels

Endless Sky is open source (C++, GPL), and all ships, outfits and systems are defined in plain-text `data/` files. Use that:

- **Fork the game** and add an RL mode. It should have a fixed timestep, run headless or without rendering, advance N frames per `step()`, read structured state out, and take actions in.
- Expose it to Python over a socket (ZeroMQ or gRPC) or with pybind11, and wrap it as a `gymnasium.Env`. You'll want many parallel instances.
- **Alternative / first step:** reimplement *only the flight and combat model* in Python or JAX, using stats parsed from the game's data files. Train fast there, then fine-tune in the real game. This is sim-to-real in miniature.
- Pixels are a trap. They cost far more compute and give you nothing, because the state is already available.

### 2. A hierarchical agent

```
Strategic layer  (every jump / landing)
  ├─ where to travel, what to buy/sell, which mission, outfit choices
  └─ planner (graph search / DP over known prices) + learned value fn later
        │ emits a goal
Tactical layer   (every ~0.5 s)
  └─ engage target X / flee / escort / land / jump  → small discrete policy
        │ emits a sub-goal
Control layer    (every frame or every 2–4 frames)
  └─ PPO policy: thrust, turn, fire primary/secondary, afterburner
```

Start by writing the upper layers as **scripts** and learn only the control layer. Replace scripted layers with learned ones one at a time, and only when a learned layer beats the script.

### 3. Combat policy design

- **Observation, ego-centric:** your velocity, heading, shields, hull, energy, heat and fuel. For each nearby entity: relative position, relative velocity, its heading, a type or faction embedding, and its hull/shield fraction. Encode the entity set with **attention** so the count can vary, and add a few projectile features.
- **Actions:** either discrete (turn L/R/none × thrust on/off × fire on/off) or continuous turn and thrust plus Bernoulli fire. Add a "target selection" pointer action over the entity list; attention makes that easy.
- **Reward:** damage dealt minus damage taken, plus a large kill bonus and a death penalty, with small shaping terms that you phase out. Watch for hacks such as kiting forever.
- **Training curriculum:** stationary target → moving target → 1v1 against the built-in AI → 1vN → fleet fights → **self-play league**. Warm-start with behaviour cloning on `AI.cpp`.
- **Algorithm:** PPO with an LSTM (or frame stacking) for partial observability. Lots of parallel envs.

### 4. Strategic layer

- Parse the galaxy, commodity prices and jump graph from the data files. Solve trade loops with DP or beam search over (system, cargo, credits, fuel).
- Later: an RL or MCTS policy over **options** (trade run X, take mission Y, upgrade ship), rewarded by Δcredits per day. Outfitting becomes a search over valid loadouts, scored by simulated combat win rate from the combat policy.

---

## Experiments before Endless Sky

Ordered roughly by difficulty. Each one practises a specific piece you'll need.

1. **LunarLanderContinuous with SAC vs PPO.** Practises continuous thrust control and comparing algorithms.
2. **"Docking" environment (write it yourself).** A 2D Newtonian ship that can only rotate and thrust forward, with a speed cap and drag. It must reach a moving point *and match its velocity*. This is the core of the Endless Sky flight model, and it's tricky because you have to turn around to brake.
3. **Asteroid field navigation.** Same ship, with N randomly placed obstacles. Compare top-K observations against attention over entities. Practises variable-size observations.
4. **1v1 dogfight vs a scripted bot.** Add weapons (projectile speed, cooldown, energy/heat), with the opponent using a "turn toward and fire" script. Practises leading targets and reward-shaping pitfalls.
5. **Dogfight with self-play.** Keep a league of past checkpoints. Practises non-stationary training and the cycling/forgetting problems that come with it.
6. **Toy trading galaxy.** About 10 systems on a graph, 3 commodities, fuel, and prices that drift. Solve it exactly with value iteration, *then* try Q-learning and PPO, and compare. Practises recognizing when planning beats RL.
7. **Hierarchical combo.** Join #6 and #4: travel between systems with pirates that sometimes ambush you, a high-level "route/flee/fight" policy, and low-level controllers. Practises options and credit assignment over long horizons.
8. **Behaviour cloning.** Record your own play (or the scripted bot) in #4, train a policy on it, then fine-tune with PPO. Practises warm-starting.
9. **Benchmark detours (optional):** MiniGrid (exploration), Procgen (generalization), Craftax (long-horizon open-ended play, fast in JAX), and Petting Zoo / MPE (multi-agent).
10. **Endless Sky mini-target.** In the forked game, a single scenario: your starting ship vs one pirate in one system. When that's solid, widen the scope.

Experiments 2–7 together are basically a mini Endless Sky that you fully control and can train 100× faster. If you build them as one shared codebase (a `spacesim/` package with the physics, entities and weapons), much of it carries straight into the real bot.

---

## Next step

Finish DQN and PPO on LunarLander (Phase 1, tracked in `landing_shuttle/README.md`). Then start `spacesim/` with experiment #2.

> The Endless Sky details here (C++/GPL, plain-text `data/` files, `AI.cpp` NPC logic) come from general knowledge of the project and haven't been checked against its current source.
