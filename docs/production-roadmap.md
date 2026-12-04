# Production roadmap

The library is usable today for research and prototyping: it prices the
documented barrier and vanilla contracts and structured Phoenix and rainbow
products, with Monte Carlo standard errors, shared-path comparisons, and paired finite-bump spot delta under GBM. Dated fixings use ACT/365F and already adjusted observation and payment dates; seasoned Phoenix replay separates settled and unpaid legs. The
structured API and its conventions are described in [structured product
pricing](structured_products.md); measured performance and limitations are in
[structured benchmarks](explanation/structured-benchmarks.md).

The following capabilities remain before a desk deployment. Priority is a
suggested order, not a delivery commitment.

| Priority | Missing capability | Deployment impact | Acceptance criteria |
|:--|:--|:--|:--|
| 1 | Model validation and independent pricing benchmarks | Unvalidated prices and model assumptions can lead to incorrect valuations. | Independent review documents assumptions and limitations; representative prices and errors reconcile with approved reference models within agreed tolerances. |
| 1 | Dated fixings, calendars, lifecycle and settlement | Holiday calendars, operational settlement reconciliation, data sourcing and external lifecycle validation remain outstanding. | Business-day adjustments, events and settlement reconcile against approved trade examples, including in-flight and matured trades. |
| 1 | Controls, auditability and governance | Results cannot be reproduced or approved consistently. | Inputs, model version, seeds, configuration and results are recorded and replayable; releases and exceptions have documented approvals. |
| 2 | Market data integration and calibration | Manual inputs can be stale or inconsistent with the desk's market. | Versioned market data and calibration outputs are validated, traceable and reproducible against approved data sets. |
| 2 | Broader risk and scenario measures | The available spot delta alone does not support a complete hedging or scenario analysis. | Agreed sensitivities and scenarios are implemented and checked against independent calculations with documented numerical tolerances. |
