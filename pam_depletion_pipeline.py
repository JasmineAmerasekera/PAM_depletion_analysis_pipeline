import os
import gzip
import argparse
import subprocess
import logging
from datetime import datetime
from collections import Counter
from Bio import SeqIO
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logomaker

# === CONFIG ===
#anchor_seq = "ctgtttctccattcttgagaccgaaagtgaaacgtgatttcatgcgtcattttgaacattttgtaaatcttatttaataatgtgtgcggcaattcacatttaatttatgaatgttttcttaacatcgcggcaactcaagaaacggcaggttc".lower()
anchor_seq = "cttaacatcgcggcaactcaagaaacggcaggttc".lower()
pam_length = 8
min_overlap = 20
max_mismatches = 2

def setup_logging(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logfile = os.path.join(out_dir, f"pam_pipeline_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(logfile),
            logging.StreamHandler()
        ]
    )
    logging.info(f"Logging initialized. Log file: {logfile}")

def run_trim_and_merge(r1, r2, out_prefix, temp_dir):
    os.makedirs(temp_dir, exist_ok=True)

    # Trim Galore
    logging.info(f"Trimming: {r1}, {r2}")
    subprocess.run([
        "trim_galore", "--paired", "--length", "75", "--quality", "20",
        "--basename", out_prefix, "--output_dir", temp_dir, r1, r2
    ], check=True)

    trimmed_r1 = os.path.join(temp_dir, f"{out_prefix}_val_1.fq.gz")
    trimmed_r2 = os.path.join(temp_dir, f"{out_prefix}_val_2.fq.gz")

    # PEAR merge
    logging.info(f"Merging paired reads for: {out_prefix}")
    subprocess.run([
        "pear", "-f", trimmed_r1, "-r", trimmed_r2,
        "-o", os.path.join(temp_dir, out_prefix)
    ], check=True)

    merged_file = os.path.join(temp_dir, f"{out_prefix}.assembled.fastq")
    logging.info(f"Merged reads saved to: {merged_file}")
    return merged_file

def extract_pams_from_fastq(fastq_file):
    pam_counts = Counter()
    total_reads = 0
    with open(fastq_file, "r") as handle:
        for record in SeqIO.parse(handle, "fastq"):
            total_reads += 1
            seq = str(record.seq).lower()
            idx = seq.find(anchor_seq)
            if idx != -1:
                pam_seq = seq[idx + len(anchor_seq):idx + len(anchor_seq) + pam_length]
                if len(pam_seq) == pam_length and set(pam_seq) <= set("acgt"):
                    pam_counts[pam_seq.upper()] += 1
    logging.info(f"{os.path.basename(fastq_file)}: {total_reads} reads processed, {sum(pam_counts.values())} PAMs extracted.")
    return pam_counts

def compute_log2_depletion(pam_counts, control_counts):
    all_pams = set(control_counts) | set(pam_counts)
    data = []
    for pam in sorted(all_pams):
        c1 = pam_counts.get(pam, 0)
        c0 = control_counts.get(pam, 0)
        log2_fc = np.log2((c1 + 1) / (c0 + 1))
        data.append((pam, log2_fc))
    df = pd.DataFrame(data, columns=["PAM", "log2FC"])
    return df.set_index("PAM")

def plot_motif(df_log2fc, output_file):
    matrix = []
    for pos in range(pam_length):
        col = {nt: [] for nt in "ACGT"}
        for pam, val in df_log2fc["log2FC"].items():
            for nt in "ACGT":
                col[nt].append((pam[pos] == nt) * val)
        matrix.append({nt: np.mean(vals) for nt, vals in col.items()})
    pwm = pd.DataFrame(matrix)
    pwm.index.name = "Position"
    logomaker.Logo(pwm, center_values=False)
    plt.title("PAM Depletion Motif (log2 Fold Change)")
    plt.ylabel("log2FC")
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()
    logging.info(f"Saved motif plot to: {output_file}")

def main(control_r1, control_r2, sample_fastq_pairs, out_dir, temp_dir):
    setup_logging(out_dir)

    logging.info("Processing control sample...")
    merged_control = run_trim_and_merge(control_r1, control_r2, "control", temp_dir)
    control_counts = extract_pams_from_fastq(merged_control)

    for r1, r2 in sample_fastq_pairs:
        sample_name = os.path.commonprefix([os.path.basename(r1), os.path.basename(r2)]).rstrip("_R12.")
        logging.info(f"Processing sample: {sample_name}")

        merged_sample = run_trim_and_merge(r1, r2, sample_name, temp_dir)
        sample_counts = extract_pams_from_fastq(merged_sample)
        df_log2fc = compute_log2_depletion(sample_counts, control_counts)

        csv_out = os.path.join(out_dir, f"{sample_name}_log2fc.csv")
        top_out = os.path.join(out_dir, f"{sample_name}_top_depleted.csv")
        motif_out = os.path.join(out_dir, f"{sample_name}_pam_motif.png")

        df_log2fc.to_csv(csv_out)
        df_log2fc.sort_values("log2FC").head(20).to_csv(top_out)
        plot_motif(df_log2fc, motif_out)

        logging.info(f"[✓] {sample_name}: saved results to {out_dir}")

# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trim, merge, and analyze PAM depletion with logging.")
    parser.add_argument("--control", nargs=2, required=True, help="Control R1 R2 FASTQs")
    parser.add_argument("--samples", nargs="+", required=True, help="Sample R1/R2 FASTQ pairs")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--temp", default="temp_pam_pipeline", help="Temporary working directory")
    args = parser.parse_args()

    sample_fastq_pairs = [args.samples[i:i+2] for i in range(0, len(args.samples), 2)]
    main(args.control[0], args.control[1], sample_fastq_pairs, args.out, args.temp)