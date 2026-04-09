import os
import gzip
import argparse
import subprocess
import logging
from datetime import datetime
from collections import Counter
from Bio import SeqIO
from Bio.Seq import Seq
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logomaker

anchor_seq = "ctctttctctagtagctaagatcc".lower()
#pam_length = 8
#pl, pam_len, p_len are all pam length variables within different scope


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


def run_trim_single_end(fq_path, out_prefix, temp_dir):
	os.makedirs(temp_dir, exist_ok=True)
	logging.info(f"Trimming: {fq_path}")
	subprocess.run([
		"trim_galore", "--length", "75", "--quality", "20",
		"--basename", out_prefix, "--output_dir", temp_dir, fq_path
	], check=True)
	trimmed_fq = os.path.join(temp_dir, f"{out_prefix}_trimmed.fq.gz")
	return trimmed_fq

def extract_pams_from_fastq(fastq_file, p_len):
	pam_counts = Counter()
	total_reads = 0
	opener = gzip.open if fastq_file.endswith(".gz") else open
	with opener(fastq_file, "rt") as handle:
		for record in SeqIO.parse(handle, "fastq"):
			total_reads += 1
			seq = str(record.seq).lower()
			idx = seq.find(anchor_seq)
			if idx != -1 and idx >= p_len:
				pam_raw = seq[idx + len(anchor_seq):idx + len(anchor_seq) + p_len]	 # downstream of anchor	 # upstream of anchor
				pam_seq = str(pam_raw)	# remove reverse complement
				if len(pam_seq) == p_len and set(pam_seq) <= set("acgt"):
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


def plot_motif(pwm, title, out_file):
	pwm = pwm.loc[pwm.sum(axis=1) > 0]	# drop rows that would be all-zero
	if pwm.empty:
		logging.warning(f"{title}: PWM matrix is empty after filtering.")
		return

	prob_matrix = pwm.div(pwm.sum(axis=1), axis=0).fillna(0)
	info_matrix = logomaker.transform_matrix(prob_matrix, from_type='probability', to_type='information')

	# Plot
	plt.figure(figsize=(max(6, len(info_matrix)), 3))
	logomaker.Logo(info_matrix)
	plt.title(title)
	plt.ylabel("Bits")
	plt.tight_layout()
	plt.savefig(out_file)
	plt.close()
	logging.info(f"Saved motif plot: {out_file}")


def create_weighted_pwm(df_log2fc, top_n, positions, invert=True):
	df_top = df_log2fc.sort_values("log2FC").head(top_n)
	nt_list = ["A", "C", "G", "T"]
	matrix = []
	for pos in positions:
		pos_weights = {nt: 0.0 for nt in nt_list}
		for pam, row in df_top.iterrows():
			nt = pam[pos]
			val = abs(row["log2FC"]) if invert else row["log2FC"]
			pos_weights[nt] += val
		matrix.append(pos_weights)
	return pd.DataFrame(matrix)


def main(control, sample_fastq_files, out_dir, temp_dir, pl):
	setup_logging(out_dir)

	logging.info("Processing control sample...")
	trimmed_control = run_trim_single_end(control, "control", temp_dir)
	control_counts = extract_pams_from_fastq(trimmed_control, pl)

	for fq in sample_fastq_files:
		sample_name = os.path.basename(fq).split(".")[0]
		logging.info(f"Processing sample: {sample_name}")

		trimmed_sample = run_trim_single_end(fq, sample_name, temp_dir)
		sample_counts = extract_pams_from_fastq(trimmed_sample, pl)
		df_log2fc = compute_log2_depletion(sample_counts, control_counts)
	


		# Save outputs
		df_log2fc.to_csv(os.path.join(out_dir, f"{sample_name}_log2fc.csv"))
		df_log2fc.sort_values("log2FC").head(20).to_csv(os.path.join(out_dir, f"{sample_name}_top_depleted.csv"))

		# Generate prefix/suffix motifs from 20 most depleted
	
		#prefix_pwm = create_weighted_pwm(df_log2fc, 20, positions=range(5))
		#suffix_pwm = create_weighted_pwm(df_log2fc, 20, positions=range(5, 8))
		full_pwm = create_weighted_pwm(df_log2fc, 20, positions=range(pl))

	
		base_name = sample_name
		#plot_motif(prefix_pwm, f"{base_name} Prefix Motif (1–5)", os.path.join(out_dir, f"{base_name}_prefix_motif.png"))
		#plot_motif(suffix_pwm, f"{base_name} Suffix Motif (6–8)", os.path.join(out_dir, f"{base_name}_suffix_motif.png"))
		plot_motif(full_pwm, f"{base_name} Full Motif", os.path.join(out_dir, f"{base_name}_full_motif.png"))

		logging.info(f"[✓] {sample_name} analysis complete.")


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Trim and analyze PAM depletion with weighted motif output.")
	parser.add_argument("--control", required=True, help="Control FASTQ file")
	parser.add_argument("--samples", nargs="+", required=True, help="Sample FASTQ files")
	parser.add_argument("--out", required=True, help="Output directory")
	parser.add_argument("--temp", default="temp_pam_pipeline", help="Temporary working directory")
	parser.add_argument("--pam_len", default=8, type=int, help="length of PAM")
	args = parser.parse_args()

	main(args.control, args.samples, args.out, args.temp, args.pam_len)
