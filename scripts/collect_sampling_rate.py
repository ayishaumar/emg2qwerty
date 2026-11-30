"""Collects val/test CER from the sampling rate run logs, writes a csv
and a plot of CER against sampling rate."""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FULL_RATE_HZ = 2000


def last_value(text, key):
    # The final results block is printed once training is done, so the last
    # match is the one from the best checkpoint.
    matches = re.findall(rf"'{key}':\s*([0-9.]+)", text)
    return float(matches[-1])


def downsample_factor(path):
    if path.name == "baseline_run.log":
        return 1
    match = re.fullmatch(r"srate_(\d+)\.log", path.name)
    return int(match.group(1)) if match else None


def main(log_dir):
    rows = []
    for path in Path(log_dir).glob("*.log"):
        factor = downsample_factor(path)
        if factor is None:
            continue
        text = path.read_text()
        rows.append(
            (
                FULL_RATE_HZ // factor,
                last_value(text, "val/CER"),
                last_value(text, "test/CER"),
            )
        )
    rows.sort(reverse=True)

    with open("sampling_rate_results.csv", "w") as f:
        f.write("rate_hz,val_cer,test_cer\n")
        for rate, val, test in rows:
            f.write(f"{rate},{val:.2f},{test:.2f}\n")

    rates = [r[0] for r in rows]
    plt.plot(rates, [r[1] for r in rows], marker="o", label="val")
    plt.plot(rates, [r[2] for r in rows], marker="s", label="test")
    plt.xscale("log", base=2)
    plt.xticks(rates, [str(r) for r in rates])
    plt.xlabel("Sampling rate (Hz)")
    plt.ylabel("CER (%)")
    plt.legend()
    plt.savefig("sampling_rate_cer.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
