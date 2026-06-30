# Lunar Lander Agent using Genetic Algorithm

## Overview

This project trains an autonomous agent to solve the **LunarLander-v3** environment from Gymnasium using a **Genetic Algorithm (GA)** instead of gradient-based Reinforcement Learning.

A population of neural network policies evolves over multiple generations through **selection, crossover, and mutation** until a high-performing landing policy is obtained.

---

## Features

- Genetic Algorithm based optimization
- Two-layer neural network policy
- Elite selection
- Single-point crossover
- Gaussian mutation with decaying mutation rate
- Resume training from previously saved policy
- Evaluate policy over multiple episodes for stable fitness
- Save the best policy automatically

---

## Technologies Used

- Python 3
- Gymnasium
- NumPy

---

## Project Structure

```
proj/
│── train_agent.py          # Train using Genetic Algorithm
│── evaluate_agent.py       # Evaluate saved policy
│── play_lunar_lander.py    # Watch trained agent play
│── my_policy.py            # Neural network policy
│── auto_train.py           # Automated training script
│── evaluate.bat            # Windows helper script
│── best_policy2.npy        # Trained policy weights
│── README.md
```

---

## Neural Network Architecture

The policy is represented by a fully connected neural network.

```
Input (8 observations)
        │
        ▼
Hidden Layer (16 neurons)
        │
      tanh
        │
        ▼
Output Layer (4 actions)
        │
     argmax
        ▼
Selected Action
```

---

## Genetic Algorithm Workflow

1. Initialize a population of neural network weights.
2. Evaluate every individual by running multiple Lunar Lander episodes.
3. Compute fitness using:

```
Fitness = Mean Reward − 0.5 × Reward Standard Deviation
```

4. Select the top-performing individuals (elite selection).
5. Generate offspring using:
   - Single-point crossover
   - Gaussian mutation
6. Reduce mutation strength gradually over generations.
7. Save the best-performing policy.
8. Repeat until training is complete.

---

##  Training Configuration

| Parameter | Value |
|-----------|------:|
| Population Size | 100 |
| Generations | 500 |
| Elite Size | 20 |
| Hidden Neurons | 16 |
| Mutation Std | 0.1 |
| Evaluation Episodes | 20 |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Lunar-Lander-GA.git
cd Lunar-Lander-GA
```

Install dependencies:

```bash
pip install gymnasium numpy
```

---

## Usage

### Train the agent

```bash
python train_agent.py
```

### Evaluate a trained policy

```bash
python evaluate_agent.py
```

### Watch the trained agent

```bash
python play_lunar_lander.py
```

---

##  Saved Policy

The best-performing neural network weights are stored as:

```
best_policy.npy
```

Training automatically resumes from this file if it exists.

---

##  Results

The project evolves a neural network capable of successfully landing the spacecraft by maximizing cumulative reward across multiple evaluation episodes.

---

##  Future Improvements

- Parallel fitness evaluation
- Multi-point crossover
- Adaptive mutation strategies
- Larger neural network architectures
- CMA-ES optimization
- Visualization of training statistics
- Comparison with Deep Q-Network (DQN) and PPO

---

##  Environment

- Gymnasium `LunarLander-v3`

Observation Space:
- 8 continuous state variables

Action Space:
- 0 → Do nothing
- 1 → Fire left engine
- 2 → Fire main engine
- 3 → Fire right engine

---

## Author

**Sonal Pal**

B.Tech Computer Science and Engineering
