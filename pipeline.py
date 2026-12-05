import argparse, subprocess, sys
from datetime import datetime
from pathlib import Path

BLENDER = r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"

def run_script(*cmd):
    """
    Runs the script as a subprocess, with terminal arguments
    """
    subprocess.run([str(c) for c in cmd], check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=["unet", "yolo"], required=True)
    parser.add_argument("--data", type=str, choices=["real", "blender"], required=True)
    parser.add_argument("--amount", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imagesize", type=int, default=1024)
    args = parser.parse_args()

    run = Path("auto_runs") / datetime.now().strftime(f"%Y%m%d%H%M%S-{args.model}-{args.data}-{args.amount}-{args.epochs}-{args.imagesize}")
    run.mkdir(parents=True)
    data = run / f"{args.data}_dataset"
    model = run / ("model.pth" if args.model == "unet" else "model.pt") 
    results = run / "results.csv"

    if args.data == "blender":
        run_script(
            BLENDER, "-b", "seed.blend", "--python-exit-code", "1", 
            "-P", "generate.py", "--", "--out", data.resolve(), "--amount", args.amount)

    
    run_script(sys.executable, f"{args.model}_train.py", "--data", data, "--out", model, "--epochs", args.epochs, "--batch", args.batch, "--imagesize", args.imagesize)
    
    run_script(sys.executable, f"{args.model}_test.py", "--model", model, "--out", results)
    
if __name__ == "__main__":
    main()