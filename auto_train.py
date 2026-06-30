import subprocess
import time
import os

NUM_RUNS = 5

# current folder where auto_train.py exists
current_dir = os.path.dirname(os.path.abspath(__file__))

train_file = os.path.join(current_dir, "train_agent.py")

for run in range(NUM_RUNS):
    print(f"\n========== TRAINING RUN {run + 1}/{NUM_RUNS} ==========")

    subprocess.run(["python", train_file])

    print(f"Run {run + 1} completed.")
    time.sleep(2)

print("\nAll training runs completed!")