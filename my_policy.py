import numpy as np

OBS_SIZE = 8
HIDDEN_SIZE = 16
NUM_ACTIONS = 4


def policy_action(params, observation):
    idx = 0

    W1 = params[idx:idx + OBS_SIZE * HIDDEN_SIZE].reshape(8, 16)
    idx += OBS_SIZE * HIDDEN_SIZE

    b1 = params[idx:idx + HIDDEN_SIZE]
    idx += HIDDEN_SIZE

    W2 = params[idx:idx + HIDDEN_SIZE * NUM_ACTIONS].reshape(16, 4)
    idx += HIDDEN_SIZE * NUM_ACTIONS

    b2 = params[idx:idx + NUM_ACTIONS]

    hidden = np.tanh(np.dot(observation, W1) + b1)
    logits = np.dot(hidden, W2) + b2

    return int(np.argmax(logits))