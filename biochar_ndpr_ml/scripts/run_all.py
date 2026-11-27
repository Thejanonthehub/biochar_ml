"""Run the whole pipeline in order.

    python scripts/run_all.py           # with your real data in data/lab/lab_data.csv
    python scripts/run_all.py --demo    # with the SYNTHETIC test data
"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
demo = "--demo" in sys.argv
real = (here.parent / "data" / "lab" / "lab_data.csv").exists()
steps = [["01_build_dataset.py"], ["02_train_base.py"], ["04_explain.py", "--model", "base"]]
if demo:
    steps += [["03_finetune.py", "--demo"], ["04_explain.py", "--model", "ndpr_DEMO"]]
elif real:
    steps += [["03_finetune.py"], ["04_explain.py", "--model", "ndpr"]]
else:
    print("No data/lab/lab_data.csv yet - running literature steps only (use --demo to test fine-tuning).")
for step in steps:
    print(f"\n=== {' '.join(step)} ===", flush=True)
    subprocess.run([sys.executable, str(here / step[0]), *step[1:]], check=True)
print("\nDone. Start the app with:  streamlit run app/streamlit_app.py")
