# RFPerm and the next post-training update

This is an audit of a local decision after k supervised examples. The panel contains **109 distinct community datasets within one Stack Exchange release**. Each community has separate source data, training and evaluation. We also used six human-feedback releases and one OpenAI summary-comparison release. Versions, forks, seeds, prefix lengths and file shards never count as new datasets.

## Read the results

* [Research note](report/Panel.pdf) and [LaTeX source](report/Panel.tex).
* [109 source files](report/sources109.csv), [first split](report/checkpoint.csv), [new prompt coverage](report/coverage.csv), [reproduction differences](report/identity.csv).
* [New paired comparisons](report/replication.csv), [first action](report/first_action.csv), [community records](report/by_site.csv), [increment from adding the RFPerm signal](report/policy_gap.csv).
* [Review budget](report/review_budget.csv), [site breakdown](report/review_sites.csv), [sample size illustration](report/planning.csv), [community sensitivity](report/sensitivity.csv).
* [Six sources](human/sources.csv), [initial results](report/human_first.csv), [follow-up](report/human_followup.csv), [pair contrasts](report/followup_contrasts.csv) and [refit differences](trace/trace.csv).
* [Length comparisons](report/lengths.csv), [timers](../long/duration.csv), [summary audit](report/audit.json) and [checksums](report/SHA256SUMS).

## Interpretation

Each k/M of 1, 2, 4 or 8 denotes a fork of the *same* SFT path within its task. Only the next block changes. Evaluations at different checkpoints reuse questions. Do not add them to count distinct labels or project a long-run training return. Choice operates over two supplied answer prefixes. Generation samples real continuations to train a token policy. Evaluation compares the likelihood of supplied prefixes. No human scored the new generations. The comparison equalizes prompts, with unequal compute and different uses of labels.

RFPerm 0.1.0 supplies the permutation draws in [monitor.R](../monitor.R). We test for higher mean loss in the incoming labeled block, aligning the permutation sign with the observed difference. The branch-specific learner, validation rule and prediction of incremental gains are study code. The 1 pp margin is a design choice. Only the exploratory alert baseline switches solely on a permutation p-value. A lack of selected switches does not establish equivalence.

The first analysis found the largest mean choice gain at k=2M. We then froze [the fresh prompt comparison](https://github.com/ruanhq-StatsML/RFPerm/commit/78c86677c6d2fbdc3b59ba8faf4f3f8c192f2d16) before running it. We fixed a loop bound in the four-row R check and kept nonidentical refits in a sensitivity table. Ten communities had too few unused pairs. On the 63 strict matches, the one-sided lower bounds must be above 1 pp over continuing SFT, zero over freezing and zero over direct reward ranking together. Refit differences are measured on the old validation and test records only. The exact mechanism producing the differences was not established.

In replication.csv, step 0 means all strict matches. Steps 32, 64 and 128 stratify that subset by block size. Step -1 includes all 99 refits and step -2 includes the 86 matching original paired hits and gates. Position 2 and step 0 give the primary contrast. All other rows are sensitivity checks. Uncertainty treats sites as independent and is descriptive under cross-site dependence or selection. The interval on a policy gap is conditional on the fitted decisions.

The rules table covers four opportunities per community. Its gross and displaced columns decompose aggregate net scores within each opportunity. The first-action table instead stops at the first proposed switch and its plus/minus columns count individual changes. A skipped action gives zero incremental gain relative to SFT. Comparisons of different first actions describe local increments against their own SFT baselines. They are not comparisons of end-of-training performance.

For a fixed binary choice, identical decisions have zero paired accuracy difference for either possible label. The disagreement budget recovers differences with the entire pool as denominator. Keep agreement audits for absolute error, calibration and shared failure modes. The planning table assumes independent questions in a new evaluation, no repeated testing and one-sided normal power. The community data do not measure deployed savings.

## Replay on Linux

Use a fresh working copy. The full-run log links are [sites](https://github.com/ruanhq-StatsML/RFPerm/actions/runs/53175720069), [human](https://github.com/ruanhq-StatsML/RFPerm/actions/runs/53175505913), [follow-up](https://github.com/ruanhq-StatsML/RFPerm/actions/runs/53176516800), [two refits](https://github.com/ruanhq-StatsML/RFPerm/actions/runs/53178286092), [new questions](https://github.com/ruanhq-StatsML/RFPerm/actions/runs/53186749311) and [length sweep](https://github.com/ruanhq-StatsML/RFPerm/actions/runs/53174939671). The matching workflow files pin the setup and flags. Use a fresh output directory for each shard. The workflows install the package under R/ and verify its permutation code, model hash and input revisions. The confirmation job keeps the published rankings fixed.

To check the archived paired tables without downloading text or retraining, use Python 3.11 or later from this directory.

```sh
(cd report && sha256sum -c SHA256SUMS)
python3 validate.py
python3 decision_audit.py
python3 label_cost.py
```

To refit only the exploratory forests, run `Rscript transfer.R` with ranger installed before the three Python commands. The [forecast code](https://github.com/ruanhq-StatsML/RFPerm/commit/428e72836a791875b199e46d8db68ff18956e8ba) writes grouped predictions before reading the held-out scores. To typeset the paper, run pdflatex twice on Panel.tex from report/. The note summarizes the archived results and does not regenerate its prose automatically.

## Sources and privacy

[H4 Stack Exchange](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences) supplies accepted and alternative answers. We use the first shard per eligible non-meta host, choose one distractor by a text hash, randomize answer sides by prompt hash and remove repeated prompts and unordered token-prefix pairs within each host. Acceptance can reflect visibility, timing or style. The data are hash ordered, with no natural shift time. There is no cross-community deduplication guarantee.

The other inputs are [HelpSteer 2](https://huggingface.co/datasets/nvidia/HelpSteer2), [HelpSteer 3](https://huggingface.co/datasets/nvidia/HelpSteer3), [MultiPref](https://huggingface.co/datasets/allenai/multipref), [OpenAssistant 2](https://huggingface.co/datasets/OpenAssistant/oasst2), [CARE](https://huggingface.co/datasets/geyang627/CARE_multilingual_preferences), [WebGPT](https://huggingface.co/datasets/openai/webgpt_comparisons), [OpenAI summary comparisons](https://huggingface.co/datasets/openai/summarize_from_feedback), and [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m). The repository retains public metadata and numerical scores. Raw prompts, user handles, labels linked to authors and generated text are excluded.
