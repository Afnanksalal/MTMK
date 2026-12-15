# Manuscript review and submission checklist

This first draft uses IEEEtran conference mode. Choose the venue before applying its page limit, review anonymity rules, and submission portal requirements. [IEEE conference template](https://cai.ieee.org/2025/manuscript-templates-for-conference-proceedings/) · [IEEE submission and AI disclosure policies](https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/)

## Scientific and editorial checks

| Check | Status and evidence |
|---|---|
| Research question and scope | Stated in the abstract and introduction. The claims concern benchmark performance under sensor faults and missing data. |
| Literature and dataset attribution | The bibliography gives publisher records, DOIs, or provider links. Manuscript prose was drafted from the project evidence and cited sources. |
| Data, sample units, and split rules | Table I specifies dataset roles. Methods name the split rules and the grouping unit. Table II gives the number of test units per task. |
| Strong comparison and ablation | The frozen mask-aware model, the undistilled v2 base, and the distilled v2 student are compared on paired test windows. Individual effects of the complete v2 recipe need further ablations for component-specific claims. |
| Uncertainty and multiplicity | The manuscript identifies the resampling unit, paired intervals, and exploratory comparisons. The earlier preregistered studies retain their Holm-adjusted tests and decision rules. |
| Failed hypotheses and out-of-cohort results | The manuscript reports both failed all-tests criteria, the weak real-fault cases, the simple missing-fraction baseline, and the decline on Sleep-EDF telemetry. |
| Efficiency and runtime | Reports parameter count, size, measured one-thread model latency, export parity, and what the timing covers. Add exact CPU model, memory, operating system, and package versions from the original run record if the target venue requires them. |
| Reproducibility and availability | The manuscript links the merged implementation and aggregate results at commit `66289ac`. The data table cites the providers. Consult the [reproduction guide](../docs/REPRODUCE.md) for the commands and the [manifest](../datasets/MANIFEST.md) for access terms. A fresh independent rerun is pending. |
| Human data and access | Secondary analyses use existing datasets. DREAMT has credentialed access. The manuscript states the secondary-analysis design and the credentialed access terms for DREAMT. Check any venue-specific ethics declaration before submission. |
| Author and declarations | The author block lists Afnan K. Salal as an independent researcher and includes the supplied contact. The manuscript declares no funding. Competing interests are pending author confirmation. |
| Originality and overlap | Source claims have citations. The draft uses original wording and figures generated from project aggregates. An external similarity report has not been run. Before submission, check overlapping papers and preprints, citation coverage, and any permissions required for third-party material. |
| AI assistance | The acknowledgment covers concept research, assisted benchmark implementation, manuscript drafting and editing, and figure and table code. The author should review the disclosure for the final manuscript and chosen venue. |
| Venue and PDF requirements | IEEEtran two-column conference draft with numbered citations, editable figures, and table captions. Final page limit, anonymity, copyright block, PDF eXpress validation, and submission forms depend on the venue. |

For a second review of claims, limitations, and replicability, use the [NeurIPS research reporting checklist](https://neurips.cc/public/guides/PaperChecklist) as an independent reference. It is supplementary guidance for this IEEE-format draft.

## arXiv submission

- Use `mtmk-arxiv-source.zip` for the LaTeX upload and review the PDF arXiv generates.
- Select [CC BY 4.0](https://info.arxiv.org/help/license/index.html) for the preprint. The code and datasets retain their own terms.
- Complete [arXiv endorsement](https://info.arxiv.org/help/endorsement.html) from your account if prompted. Dataset acknowledgments and arXiv account endorsement serve separate purposes.

## Build the PDF

Run the figure and table generator from the repository root with Matplotlib and NumPy installed. Build with pdfLaTeX, BibTeX, and the IEEEtran class and bibliography style.

```sh
.venv/bin/python paper/generate_figures.py
cd paper
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

The figure and table generator reads the aggregate JSON under `results/v2`. It does not read datasets or prediction files.
