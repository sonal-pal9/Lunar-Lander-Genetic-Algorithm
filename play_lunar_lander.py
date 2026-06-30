import gymnasium as gym
import numpy as np

weights = np.load("best_policy.npy")

OBS_SIZE = 8
HIDDEN_SIZE = 16
NUM_ACTIONS = 4


def predict_action(obs):
    idx = 0

    W1 = weights[idx:idx + OBS_SIZE * HIDDEN_SIZE].reshape(8, 16)
    idx += OBS_SIZE * HIDDEN_SIZE

    b1 = weights[idx:idx + HIDDEN_SIZE]
    idx += HIDDEN_SIZE

    W2 = weights[idx:idx + HIDDEN_SIZE * NUM_ACTIONS].reshape(16, 4)
    idx += HIDDEN_SIZE * NUM_ACTIONS

    b2 = weights[idx:idx + NUM_ACTIONS]

    hidden = np.tanh(np.dot(obs, W1) + b1)
    logits = np.dot(hidden, W2) + b2

    return int(np.argmax(logits))


def test_model():
    env = gym.make("LunarLander-v3", render_mode="human")

    for episode in range(5):
        obs, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = predict_action(obs)

            obs, reward, terminated, truncated, _ = env.step(action)

            total_reward += reward
            done = terminated or truncated

        print(f"Episode {episode + 1}: Reward = {total_reward:.2f}")

    env.close()


if __name__ == "__main__":
    test_model()