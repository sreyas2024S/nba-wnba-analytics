# Large-Scale NBA and WNBA Analytics Using PySpark

**Author:** Sreyas Kode  
**Course:** CS 5644 — Machine Learning with Big Data, Virginia Tech  
**Date:** December 3, 2026

## 1. Project overview

This project uses NBA and WNBA play-by-play data and implements the algorithms using PySpark MLlib. This project involves four tasks: Feature Engineering & Exploratory Data Analysis, Regression of Points Scored in the next 120 seconds, Classification of Made and Missed Field Goals, and Spatial Shot Clustering. The report discusses the methods, results, figures, limitations, and code involved.

## 2. Dataset

Source: https://huggingface.co/datasets/Vladislav/nba_dataset

The four source files used are:

| File | Rows |
|---|---:|
| nbastatsv3.parquet | 16,485,358 |
| nbastatsv3_po.parquet | 1,127,458 |
| wnba_nbastatsv3.parquet | 2,567,061 |
| wnba_nbastatsv3_po.parquet | 189,830 |
| Total | 20,369,707 |

Size (Combined): 481.85 MB compressed and approximately 1.0265 GB uncompressed (decimal units, computed using Parquet metadata). The files were kept in ARC under `/home/sreyas/cs5644/term_project/nba_wnba/`. Download the four Parquet files listed above and put them in the above-mentioned folder to use for analysis. Other representations present in the dataset repository need not be downloaded.

## 3. Computing environment and directory structure

This project was run on Virginia Tech ARC (TinkerCliffs) using Slurm and Spark 4.0.1 with Java 21. The analytical jobs request one node, one task, eight CPUs, 64 GB of memory, and 48 GB of Spark driver memory. Spark runs in local parallel mode on the allocated node, and not distributed across multiple nodes. The NumPy library is used for small matrix computations. Plotting is done locally using Python and the NumPy and Matplotlib libraries.

Original directory structure:

```text
/home/sreyas/cs5644/term_project/
    nba_wnba/       # Four raw Parquet files
    final/
        scripts/   # Python analysis scripts and helper module
        jobs/      # Slurm submission scripts
        processed/ # Intermediate Parquet datasets and saved models
        results/   # JSON, CSV, text results and job history
        logs/      # Slurm stdout and stderr
        figures/   # Generated plots (copied from local machine if desired)
```

The provided Python files are the definitive executable code. The Appendix gathers the duplicated initialization and import statements for clarity and is not intended to be executed as one program.

## 4. Performing the analysis on ARC

Begin from a fresh ARC login shell. Unzip the provided code archive into the original project directory (alternatively, copy the `scripts/` and `jobs/` directories into `final/`). Create the output directories prior to running any jobs since Slurm opens log files prior to running the job script.

```bash
cd ~/cs5644/term_project/final
mkdir -p processed results logs figures
module reset
module load Spark/4.0.1-foss-2024a-Java-21
python -c 'import numpy; print(numpy.__version__)'
```

The job scripts repeat the module initializations and call `spark-submit`. If working with another ARC account, substitute the `/home/sreyas/cs5644/term_project/` absolute paths in both the source and job scripts and specify a Slurm account and partition available to that account. Some of the relative paths are based on `final/`; launch the jobs from there. Place `classification_utils.py` next to the classification scripts. Make sure to have enough storage for the intermediate datasets and models. Existing outputs may be overwritten by reruns.

Run the following jobs sequentially. `--wait` ensures that each job completes before running the next command. Stop and analyze any errors in the job if it fails. The original runs did not have the `--wait` flag; the use of `--wait` here is only for reproducibility purposes.

### Phase I — Feature engineering and exploratory data analysis

```bash
sbatch --wait jobs/submit_phase1.sh
sbatch --wait jobs/submit_clean.sh
sbatch --wait jobs/submit_regression_check.sh
sbatch --wait jobs/submit_score_check.sh
sbatch --wait jobs/submit_regression_data.sh
sbatch --wait jobs/submit_features.sh
sbatch --wait jobs/submit_dimensionality.sh
sbatch --wait jobs/submit_selection.sh
sbatch --wait jobs/submit_importance.sh
sbatch --wait jobs/submit_outliers.sh
sbatch --wait jobs/submit_final_checks.sh
```

The diagnostic jobs analyze the original raw data and perform score consistency tests. The cleaning process produces the classification and event datasets. The regression feature engineering stage constructs the 120-second windows. The feature engineering stage also handles the game-level splitting, encoding, and scaling of the data. The remaining jobs perform principal component analysis and calculate covariance, correlation, variance inflation factors, feature importance, outliers, and the final validation checks. The final checks were originally run after the clustering jobs but only require Phase I outputs.

### Phase II — Regression

```bash
sbatch --wait jobs/submit_linear_regression.sh
sbatch --wait jobs/submit_lasso.sh
```

This set of jobs performs multiple linear regression modeling, model prediction evaluation, calculation of coefficients and confidence intervals, and Lasso regularization and cross-validation.

### Phase III — Classification

```bash
sbatch --wait jobs/submit_classification.sh
sbatch --wait jobs/submit_advanced.sh
sbatch --wait jobs/submit_tuning_basic.sh
sbatch --wait jobs/submit_tuning_ensemble.sh
sbatch --wait jobs/submit_tuning_mlp.sh
```

The next set of jobs trains and optimizes logistic regression, decision trees, random forests, gradient-boosted tree classifiers, and multilayer perceptrons. The helper Python script `classification_utils.py` calculates classification metrics and ROC data.

### Phase IV — Clustering

```bash
sbatch --wait jobs/submit_kmeans.sh
sbatch --wait jobs/submit_gmm.sh
```

The K-means method generates the standardized clustering dataset and tests values of k from 2 to 10. In the GMM method, unique feature vectors with frequency weights are used for training, and assignments are evaluated on the entire classification dataset. Run K-means before running GMM.

Obtain the EM log-likelihood history from the successful GMM job's stderr output for the Phase IV visualization process. For the original run:

```bash
grep 'logLikelihood@iter' logs/gmm_9189483.err > results/gmm_em_history.txt
```

For a new run, substitute `9189483` with the new ID number of the successful GMM job. The log-likelihood history is also available in the results archive.

## 5. Initial successful Slurm jobs

All the jobs mentioned below have the COMPLETED state and exit code 0:0 in the saved `results/slurm_job_history.txt`. The elapsed time mentioned below is the Slurm wall-clock time, which is not necessarily the same as the model fitting time mentioned in the paper.

| Phase | Job ID | Submission script | Elapsed |
|---|---:|---|---|
| I | 9130930 | submit_phase1.sh | 00:01:23 |
| I | 9131245 | submit_clean.sh | 00:03:17 |
| I | 9131382 | submit_regression_check.sh | 00:00:52 |
| I | 9131446 | submit_score_check.sh | 00:00:40 |
| I | 9131493 | submit_regression_data.sh | 00:01:21 |
| I | 9131550 | submit_features.sh | 00:01:41 |
| I | 9131614 | submit_dimensionality.sh | 00:09:52 |
| I | 9131866 | submit_selection.sh | 00:10:15 |
| I | 9132105 | submit_importance.sh | 00:01:18 |
| I | 9132271 | submit_outliers.sh | 00:04:02 |
| I | 9196547 | submit_final_checks.sh | 00:02:17 |
| II | 9132835 | submit_linear_regression.sh | 00:00:45 |
| II | 9132935 | submit_lasso.sh | 00:03:05 |
| III | 9133077 | submit_classification.sh | 00:01:13 |
| III | 9133206 | submit_advanced.sh | 00:16:20 |
| III | 9133373 | submit_tuning_basic.sh | 00:13:20 |
| III | 9134559 | submit_tuning_ensemble.sh | 00:54:42 |
| III | 9135497 | submit_tuning_mlp.sh | 00:55:21 |
| IV | 9187803 | submit_kmeans.sh | 00:06:51 |
| IV | 9189483 | submit_gmm.sh | 00:01:13 |

The job history could be examined using the command `sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode`. Substitute `JOB_ID` with the appropriate one. The logs are stored in the `logs/` directory with the name containing the Slurm job ID.

The past diagnostic job (9130786), aborted attempts, and the unsuccessful ARC visualizations are described in the stored job history. The previous unweighted GMM attempt (9188121) was canceled; the results of the GMM analysis are provided by the successful weighted one (9189483). The unsuccessful visualization jobs were replaced with local plotting.

## 6. Generating figures locally

Download the ARC `results/` directory via ARC Open OnDemand, or unpack `project_results.zip`. Put the four visualization scripts from `visualization_scripts.zip` into the same parent directory as `results/`. For example, on macOS:

```bash
cd ~/Downloads/basketball_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib
python phase1_visualizations.py
python phase2_visualizations.py
python phase3_visualizations.py
python phase4_visualizations.py
```

The scripts read the results stored in the files and create PNG files in `figures/`. Spark is not necessary at this stage. Samples used in the figures are for visualization purposes only, and the analysis work is done with the full relevant datasets. The local plot scripts produce extra exploratory plots that are not included in the report.

## 7. Main outputs

- Phase I: `cleaning_results.json`, `regression_data_results.json`, `feature_results.json`, `dimensionality_results.json`, `feature_selection_results.json`, `importance_results.json`, `outlier_results.json`, `phase1_final_checks.json`, and associated CSV tables.
- Phase II: `linear_regression_results.json`, `linear_regression_coefficients.csv`, `regression_equation.txt`, `linear_regression_predictions.csv`, `lasso_results.json`, `lasso_coefficient_paths.csv`, `lasso_cv_metrics.csv`, and `lasso_path_metrics.csv`.
- Phase III: `classification_baselines.json`, `advanced_baselines.json`, `basic_tuning_results.json`, `ensemble_tuning_results.json`, `mlp_tuning_results.json`, and associated tuning and ROC CSV files.
- Phase IV: `kmeans_results.json`, `kmeans_search.csv`, `kmeans_cluster_profiles.csv`, `gmm_results.json`, `gmm_cluster_profiles.csv`, `gmm_confidence_histogram.csv`, `cluster_contingency.csv`, plotting samples, and `gmm_em_history.txt`.

Expected major results of the original runs: 6,911,601 field goal attempts and 13,097,907 observations for regression after processing; linear regression test R² approximately equal to 0.0337; tuned gradient-boosted trees test accuracy approximately 64.03% and AUC 0.6675; four selected clusters for K-means with silhouette score 0.6479. Small numerical discrepancies are possible due to different runs.

## 8. Submission notes

The appropriate submission files are the full analytical Python scripts, successful job submission scripts, local visualization scripts, report file in PDF format, and the README file. Backup code (`phase1_cdn_backup.py`, `phase4_gmm_backup.py`), the duplicate diagnostic script (`phase1_diagnostics.py`), and the failed visualization job submission script (`submit_visualizations.sh`) are not necessary for reproducing the results described in this report. The raw data is available from the above source for the dataset; the intermediate datasets are generated by the analysis jobs. The saved results archive provides the original output tables and job history for comparison.

See the report's References section for the dataset, methodology, and documentation citations.
