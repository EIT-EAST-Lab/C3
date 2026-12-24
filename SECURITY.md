# Security Policy

## Reporting a vulnerability

Please do **not** report security vulnerabilities through public GitHub issues.

Instead, report privately to the maintainers with:

- affected component/file,
- reproduction steps or proof-of-concept,
- potential impact,
- suggested mitigation (if available).

Email the corresponding author at the address given in `CITATION.cff`.

## Response targets

Best-effort targets for maintainers:

- initial acknowledgment: within 7 days,
- triage decision: within 14 days,
- fix timeline: depends on severity and reproducibility.

## Scope notes

This is a research repository. Main risk areas include:

- accidental credential leaks in scripts/configs,
- unsafe execution paths in code evaluation tooling,
- dependency vulnerabilities in pinned environments.

The code evaluator runs the programs a model writes. It limits their time and
memory and restricts their imports, but it is not a security boundary: run the
code task inside a container or a virtual machine that holds nothing you care
about ([docs/30_data_sources.md](docs/30_data_sources.md)). A program that gets
past those limits is a known property of the design, not a vulnerability report.

Please include exact environment information (OS, Python, dependency versions, GPU/runtime stack) in your report.
