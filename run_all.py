import subprocess

def run_script(script_name):
    print(f"\n------------------------------")
    print(f"Running: {script_name}")
    print(f"------------------------------\n")
    subprocess.run(["python", script_name])

if __name__ == "__main__":
    # 1. Generate label sheet
    run_script("label_routine.py")

    # 2. Extract features (main.py)
    run_script("feature_extraction.py")

    # 3. Train models + save accuracies
    run_script("training_prediction.py")

    # 4. Generate visualizations
    run_script("visualization.py")

    print("\n===================================")
    print("ALL TASKS COMPLETED SUCCESSFULLY!")
    print("===================================\n")