# PAM_depletion_analysis_pipeline

Here are the python files to analyze .fastq.gz files from targeted amplicon sequencing of a PAM depletion assay in bacteria. The code in pam_depletion_pipeline.py merges paired-end sequences, while pam_depletion_pipeline_SE.py will analyze single-end read without attempting to merge. Plots for histograms and logos for specific thresholds of significance of PAM depletion can be generated using the plots_from_log2fc.py, after the log2fc files are created using the analysis pipelines. 
