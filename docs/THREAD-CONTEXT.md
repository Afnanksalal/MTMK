# Study guide

- [Design](DESIGN.md) and [methods](METHODS.md) define the task contracts, preprocessing, splits, and model families.
- [Reproduction](REPRODUCE.md) covers the environment, dataset acquisition, commands, and local artifacts.
- [MTMK v1 results](RESULTS.md) include the original nine-task comparison and three added tasks. [MTMK v2 results](RESULTS_V2.md) compare teachers, edge students, and frozen v1 predictions.
- The CCD v2 deferral studies have separate protocols and results for [simulated faults](PREREGISTRATION_CCD2.md) and [graded faults](PREREGISTRATION_CCD2_REAL.md). See the [simulated-fault results](RESULTS_CCD2.md) and [graded-fault results](RESULTS_CCD2_REAL.md).
- [Dataset inventory](../datasets/MANIFEST.md) and [audit](../datasets/AUDIT.md) cover access, acquired files, and usage. [Decisions](DECISIONS.md) record changes to scope and study design.

Treat the CCD protocols, score hashes, and published comparisons as study records. An evaluation of a new method on previously inspected cohorts is retrospective. Keep DREAMT-derived models and row-level artifacts local. See [D28](DECISIONS.md#d28-dreamt-licence) and [D34](DECISIONS.md#d34-all-models-exported-e1multi-stays-local).
