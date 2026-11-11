# Experiment Overview

## routerbench_dynamic

Tests whether a router can trade answer quality against model-call cost when the candidate models it must choose between were not available while the router was built. It learns about each of them only from a small labelled validation sample. The experiment runs 400 paired trials, each with its own disjoint training and test model pools and its own validation sample. Routing quality is measured on hidden prompts that no method can inspect labels for. Every metric summarises the resulting cost-quality deferral curve:
- the areas over the full, cheaper-half and cheapest-quarter cost ranges (benefit);
- the quality at two fixed budgets (benefit);
- the cost needed to match the best single test model (constraint).
