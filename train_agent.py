import gymnasium as gym
import numpy as np

# =============================
# CONFIG
# =============================
env = gym.make("LunarLander-v3")

OBS_SIZE = 8
HIDDEN_SIZE = 16
NUM_ACTIONS = 4

PARAM_SIZE = (
    OBS_SIZE * HIDDEN_SIZE
    + HIDDEN_SIZE
    + HIDDEN_SIZE * NUM_ACTIONS
    + NUM_ACTIONS
)

POP_SIZE = 100
GENERATIONS = 500
ELITE_SIZE = 20
MUTATION_STD = 0.1
EPISODES_PER_EVAL = 20


# =============================
# POLICY
# =============================
def get_action(obs, weights):
    idx = 0

    W1 = weights[idx:idx + OBS_SIZE * HIDDEN_SIZE].reshape(
        OBS_SIZE, HIDDEN_SIZE
    )
    idx += OBS_SIZE * HIDDEN_SIZE

    b1 = weights[idx:idx + HIDDEN_SIZE]
    idx += HIDDEN_SIZE

    W2 = weights[idx:idx + HIDDEN_SIZE * NUM_ACTIONS].reshape(
        HIDDEN_SIZE, NUM_ACTIONS
    )
    idx += HIDDEN_SIZE * NUM_ACTIONS

    b2 = weights[idx:idx + NUM_ACTIONS]

    hidden = np.tanh(np.dot(obs, W1) + b1)
    logits = np.dot(hidden, W2) + b2

    return int(np.argmax(logits))


# =============================
# FITNESS FUNCTION
# =============================
def evaluate(weights, episodes=EPISODES_PER_EVAL):
    rewards = []

    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = get_action(obs, weights)

            obs, reward, terminated, truncated, _ = env.step(action)

            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)

    rewards = np.array(rewards)

    return np.mean(rewards) - 0.5 * np.std(rewards)


# =============================
# GA OPERATORS
# =============================
def crossover(parent1, parent2):
    point = np.random.randint(1, PARAM_SIZE - 1)

    child = np.concatenate([
        parent1[:point],
        parent2[point:]
    ])

    return child


def mutate(weights, std):
    noise = np.random.randn(PARAM_SIZE) * std
    return weights + noise


# =============================
# GENETIC ALGORITHM
# =============================
def genetic_algorithm():
    try:
        seed_weights = np.load("best_policy.npy")

        population = []

# 60% around best policy
        for _ in range(int(POP_SIZE * 0.6)):
            population.append(
                mutate(seed_weights, MUTATION_STD)
            )

# 40% random fresh individuals
        for _ in range(POP_SIZE - len(population)):
            population.append(
                np.random.randn(PARAM_SIZE)
            )

# keep exact best also
        population[0] = seed_weights.copy()

        print("Loaded previous best policy. Continuing training...")

    except FileNotFoundError:
        population = [
            np.random.randn(PARAM_SIZE)
            for _ in range(POP_SIZE)
        ]

        print("Starting fresh...")

    best_global_reward = -float("inf")
    best_global_weights = None

    for generation in range(GENERATIONS):
        scores = []

        for individual in population:
            reward = evaluate(individual)
            scores.append((reward, individual))

        scores.sort(key=lambda x: x[0], reverse=True)

        best_reward = scores[0][0]
        avg_reward = np.mean([x[0] for x in scores])

        print(
            f"Generation {generation + 1}/{GENERATIONS} | "
            f"Best = {best_reward:.2f} | "
            f"Avg = {avg_reward:.2f}"
        )

        if best_reward > best_global_reward:
            best_global_reward = best_reward
            best_global_weights = scores[0][1].copy()

            np.save("best_policy.npy", best_global_weights)

        elites = [x[1] for x in scores[:ELITE_SIZE]]

        new_population = elites.copy()

        mutation_std = max(
            0.02,
            MUTATION_STD * (0.995 ** generation)
        )

        while len(new_population) < POP_SIZE:
            p1, p2 = np.random.choice(
                ELITE_SIZE,
                2,
                replace=False
            )

            child = crossover(
                elites[p1],
                elites[p2]
            )

            child = mutate(child, mutation_std)

            new_population.append(child)

        population = new_population

    return best_global_weights, best_global_reward

# =============================
# TRAIN
# =============================
if __name__ == "__main__":
    best_weights, best_reward = genetic_algorithm()

    np.save("best_policy.npy", best_weights)

    print("\nTraining complete!")
    print(f"Best reward = {best_reward:.2f}")

    env.close()