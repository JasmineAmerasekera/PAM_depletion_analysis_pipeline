import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logomaker


def create_normalized_pwm(df_log2fc, top_n, positions):
	df_top = df_log2fc.sort_values("log2FC").head(top_n)
	nt_list = ["A", "C", "G", "T"]
	matrix = []
	for pos in positions:
		pos_weights = {nt: 0.0 for nt in nt_list}
		for pam, row in df_top.iterrows():
			log2fc = -row["log2FC"]	 # invert to make depletion go up
			val = log2fc
			pos_weights[pam[pos]] += val
		matrix.append(pos_weights)
	return pd.DataFrame(matrix)


def plot_pwm(pwm, title, out_file):
	# Drop rows that sum to 0 to avoid divide-by-zero errors
	pwm = pwm.loc[pwm.sum(axis=1) > 0]

	if pwm.empty:
		print(f"⚠️ PWM for {title} is empty. Skipping plot.")
		return

	# Normalize to probability matrix
	prob_matrix = pwm.div(pwm.sum(axis=1), axis=0)

	# Fill any remaining NaNs with 0 (from rows with single dominant bases)
	prob_matrix = prob_matrix.fillna(0)
	prob_matrix = prob_matrix.clip(lower=0)	 # Ensures no negatives

	# Convert to bits
	info_matrix = logomaker.transform_matrix(prob_matrix, from_type='probability', to_type='information')

	# Plot
	plt.figure(figsize=(max(6, len(info_matrix)), 3))
	logomaker.Logo(info_matrix)
	plt.title(title)
	plt.ylabel("Bits")
	plt.tight_layout()
	plt.savefig(out_file)
	plt.close()


def main(log2fc_file, top_n, percentile, out_dir):
	os.makedirs(out_dir, exist_ok=True)
	df_log2fc = pd.read_csv(log2fc_file, index_col=0)
	base_name = os.path.splitext(os.path.basename(log2fc_file))[0]

	# Histogram
	plt.figure(figsize=(6, 4))
	df_log2fc["log2FC"].hist(bins=100, color="skyblue", edgecolor="black")
	plt.title(f"log₂FC Distribution for {base_name}")
	plt.xlabel("log₂FC")
	plt.ylabel("Number of PAMs")
	plt.tight_layout()
	plt.savefig(os.path.join(out_dir, f"{base_name}_log2fc_histogram.png"))
	plt.close()

	# Top-N PWM
	pam_length = len(df_log2fc.index[0])  # infer length from first PAM
	full_pwm = create_normalized_pwm(df_log2fc, top_n, range(pam_length))	
	full_pwm.to_csv(os.path.join(out_dir, f"{base_name}_full_pwm_top{top_n}.csv"))
	plot_pwm(full_pwm, f"{base_name} Full Motif (Top {top_n})", os.path.join(out_dir, f"{base_name}_full_motif_top{top_n}.png"))

	# Percentile PWM
	depleted = df_log2fc[df_log2fc["log2FC"] < 0]
	threshold = depleted["log2FC"].quantile(percentile / 100.0)
	df_percentile = df_log2fc[df_log2fc["log2FC"] <= threshold]
	df_percentile.to_csv(os.path.join(out_dir, f"{base_name}_bottom{percentile}percent_log2fc.csv"))
	
	if df_percentile.empty:
		print(f"No PAMs in bottom {percentile}% for {base_name}. Skipping percentile motif.")
	else:
		pam_length = len(df_percentile.index[0])
		full_pwm_pct = create_normalized_pwm(df_percentile, len(df_percentile), range(pam_length))
		full_pwm_pct.to_csv(os.path.join(out_dir, f"{base_name}_full_pwm_bottom{percentile}pct.csv"))
		plot_pwm(full_pwm_pct, f"{base_name} Full Motif (Bottom {percentile}%)", os.path.join(out_dir, f"{base_name}_full_motif_bottom{percentile}pct.png"))

if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Generate motif plots from existing log2FC files.")
	parser.add_argument("--log2fc", nargs='+', required=True, help="One or more log2fc.csv files")
	parser.add_argument("--top_n", type=int, default=30, help="Number of top depleted PAMs to use")
	parser.add_argument("--percentile", type=float, default=10.0, help="Bottom X percentile for motif filtering")
	parser.add_argument("--out", required=True, help="Output directory")
	args = parser.parse_args()

	for log2fc_file in args.log2fc:
		main(log2fc_file, args.top_n, args.percentile, args.out)
