# 🕷️ Crawler — Reinforcement Learning Locomotion Agent

A physics-based quadruped creature that learns to walk toward dynamic targets using deep reinforcement learning.

---

## Overview

The Crawler is a ragdoll-style agent with **4 upper limbs** and **4 lower limbs** (forearms), connected via configurable joints. Through training, the agent learns coordinated multi-joint locomotion — producing a smooth, insect-like gait that propels it toward a goal direction without falling over.

---

## Environment Details

| Property | Value |
|---|---|
| **Scene** | `Scenes/Crawler.unity` |
| **Agent Script** | `Scripts/CrawlerAgent.cs` |
| **Agents per Scene** | 10 (same Behavior Parameters) |
| **Observation Space** | 172-dimensional vector |
| **Action Space** | 20 continuous actions |
| **Max Walking Speed** | 15 units/s |
| **Benchmark Mean Reward** | 3,000 |

---

## How It Works

### Body Structure

The crawler's body hierarchy:

```
Body (torso)
├── Leg 0 Upper → Leg 0 Lower (foot)
├── Leg 1 Upper → Leg 1 Lower (foot)
├── Leg 2 Upper → Leg 2 Lower (foot)
└── Leg 3 Upper → Leg 3 Lower (foot)
```

Each joint is driven by a `JointDriveController` that allows the RL policy to set **target rotations** and **joint strengths** for every limb.

### Observations (172 variables)

The agent observes:

- **Velocity matching** — distance between current velocity and goal velocity
- **Body-relative velocities** — average velocity and goal velocity in the orientation cube's local frame
- **Rotation delta** — quaternion from body forward to target direction
- **Target position** — relative to the stabilized orientation cube
- **Ground distance** — raycast downward (max 10 units)
- **Per-limb data** — ground contact state and current joint strength (for each of the 9 body parts)

A stabilized **Orientation Cube** serves as a reference frame, preventing noisy observations from erratic ragdoll motion during training.

### Actions (20 continuous)

| Actions | Count | Description |
|---|---|---|
| Upper leg rotations | 8 | X and Y target rotation per upper leg (4 × 2) |
| Lower leg rotations | 4 | X target rotation per lower leg (4 × 1) |
| Upper leg strengths | 4 | Joint force multiplier per upper leg |
| Lower leg strengths | 4 | Joint force multiplier per lower leg |

### Reward Function

The reward is **geometric** (multiplicative), encouraging the agent to maximize *all* objectives simultaneously rather than exploiting the easiest one:

```
reward = matchSpeedReward × lookAtTargetReward
```

- **`matchSpeedReward`** — Approaches 1.0 when the agent's average velocity matches the goal velocity, decays via a sigmoid-shaped curve: `(1 - (Δv / target_speed)²)²`
- **`lookAtTargetReward`** — Approaches 1.0 when the body faces the target direction: `(dot(cubeForward, bodyForward) + 1) × 0.5`
- **`+1.0` bonus** when the agent physically touches the target

### Episode Reset

At the start of each episode:
1. All body parts reset to initial positions and rotations
2. The body is given a **random Y-rotation** (0°–360°) for generalization
3. A **random target walking speed** is sampled between 0.1 and 15 units/s

---

## Training Configurations

Pre-built configs are provided for three training paradigms:

### PPO (Proximal Policy Optimization)

📄 `config/ppo/Crawler.yaml`

```yaml
trainer_type: ppo
batch_size: 2048
buffer_size: 20480
learning_rate: 0.0003
hidden_units: 512
num_layers: 3
max_steps: 10,000,000
gamma: 0.995
time_horizon: 1000
```

### SAC (Soft Actor-Critic)

📄 `config/sac/Crawler.yaml`

```yaml
trainer_type: sac
batch_size: 256
buffer_size: 500000
learning_rate: 0.0003
hidden_units: 512
num_layers: 3
max_steps: 5,000,000
tau: 0.005
```

### Imitation Learning (GAIL + Behavioral Cloning)

📄 `config/imitation/Crawler.yaml`

Uses a combination of **GAIL** (Generative Adversarial Imitation Learning) and **Behavioral Cloning** from the expert demo at `Demos/ExpertCrawler.demo`.

---

## Quick Start

### Run with Pre-Trained Model

1. Open `Scenes/Crawler.unity` in Unity
2. The pre-trained ONNX model (`TFModels/Crawler.onnx`) is already assigned to the agents
3. Press **Play** — the crawlers will walk toward their targets immediately

### Train from Scratch

```bash
# PPO (recommended)
mlagents-learn config/ppo/Crawler.yaml --run-id=Crawler_PPO

# SAC
mlagents-learn config/sac/Crawler.yaml --run-id=Crawler_SAC

# Imitation Learning
mlagents-learn config/imitation/Crawler.yaml --run-id=Crawler_IL
```

Then press **Play** in the Unity Editor to begin training.

> **Note:** PPO training takes approximately **10M steps** to converge. Monitor progress via TensorBoard:
> ```bash
> tensorboard --logdir results
> ```

---

## Project Structure

```
Crawler/
├── Demos/
│   └── ExpertCrawler.demo          # Expert demonstration for imitation learning
├── Prefabs/
│   ├── Crawler.prefab              # The crawler agent prefab
│   └── Platform.prefab             # Training platform with target spawning
├── Scenes/
│   └── Crawler.unity               # Main training/inference scene
├── Scripts/
│   └── CrawlerAgent.cs             # Agent logic (observations, actions, rewards)
├── TFModels/
│   └── Crawler.onnx                # Pre-trained neural network model
└── README.md
```

---


## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Average velocity** over body-only velocity | Prevents erratic limb movement; smoother learned gaits |
| **Orientation Cube** as observation frame | Stabilizes observations despite ragdoll physics chaos |
| **Geometric reward** (product, not sum) | Forces agent to satisfy *all* objectives — can't ignore alignment or speed |
| **Random start rotation** | Generalizes to approaching target from any direction |
| **Variable walking speed** | Produces a single policy that handles slow and fast locomotion |

---

## Built By

**Maniteja Yarlagadda**

---
