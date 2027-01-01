# Auditing video-rating joins with RFPerm

[Read the note](results/note.pdf) · [Alerts](results/alerts.csv) · [Repair counts](results/summary.csv) · [Paired comparisons](results/paired.csv) · [Counterexamples](results/examples.csv)

This branch tests a specific data engineering failure. A cyclic join on one human rating column preserves its frequency table while attaching it to the wrong public video IDs. The experiment uses the human rating table alone. It makes no judgment about authentic annotation errors or a generative model.

## Reproduce

Check out this branch from the repository root. On a disposable Ubuntu 24.04 runner with sudo and network access, run

```bash
bash clean-audit/run.sh
cd clean-audit/results
sha256sum -c SHA256SUMS
```

The script installs Ubuntu dependencies, creates a Python environment, installs the local unmodified R package, verifies the public parquet digest and runs the entire audit. To typeset separately, copy note.tex, flow.tex, values.tex and examples.tex from results into the same directory and run pdflatex twice. The online workflow only runs on this experiment branch when its own workflow or run.sh changes. The build has read-only permissions. A separate job writes the listed derived outputs to the same branch.

## Provenance

- [VideoFeedback annotated test split](https://huggingface.co/datasets/TIGER-Lab/VideoFeedback/tree/4557cb71595098e68790bb35253225c2fe797dcf/annotated). The workflow fetches no media. SHA-256 is 028fccd2aa6aa02f3938ff547d617eb23de01d8c9cb734a8bf1b79d4dc2959bb.
- [RFPerm R source](https://github.com/ruanhq-StatsML/RFPerm/tree/f6ad4b8e11068354a0eeafb8e334dae39ac832ca/R). Package version 0.1.0. The observed contrast and simulated contrasts in permTest_ have opposite signs. The local wrapper takes the upper tail of the negated simulated values, includes ties and adds one to the numerator and denominator. The full permrf API is smoke-tested only.
- prepare.py checks source identifiers, prompts and five human scores. Each retained row has a distinct normalized prompt. Sorted row indices are one-based. The keys in ledger.csv.gz refer to the sorted input/ratings.csv created on the runner.
- study.R creates paired seed splits 2451 through 2650. The 100 reference rows, 200 candidates, 100 held-out rows and remaining fitting rows are disjoint in every split. The fitted ranking function never sees corrupted values during training. Only reviewed labels are restored before the second fit.
- check.R reconstructs counts for all five selectors from the candidate-level log and compares examples in which extra repairs help or hurt prediction.

## Reading the files

The candidate ledger records the receiving row, donor row, whether the numerical value differs and five binary review decisions. The compressed file contains 160,000 candidate appearances. These reuse the same 670 public records. The queues file additionally lists chosen indices in selection order and the subset with changed values. The trials file has one row per split, rotation and policy. In paired.csv a positive net or MSE benefit favors the RFPerm rule. In moves.csv a move is any change in the 20/20 assignment. Read diagnostics.csv for the cost of shifts and changes in held-out risk.

The 5% reference applies to at least one alert across the two clean batches. There were 13 alerts at the pair level in 200 unaltered replays. This empirical rate exceeds the target. There is no claim of controlled online false alarms or measured cash returns.
