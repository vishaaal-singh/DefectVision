# DefectVision working rules

Read PROJECT_LOG.md and PROJECT_PLAN.md before significant changes. Stop at the assigned phase. Prioritize a reproducible Bottle defect detector and localizer. Use Anomalib implementations, inspect installed APIs first and test changes. Keep Python simple, modular and configuration driven with portable paths. Assert shapes and image-mask pairing.

Fit only official good training images. Save deterministic disjoint manifests (seed 42). Stratify original test by type including good, targeting 25% validation and 75% held out. Audit automatic splits, transforms, normalization and postprocessing. Use validation for tuning and separate image and pixel thresholds. Never derive statistics from held-out data. Freeze settings before final testing. Explain changes before proceeding. Report measured results only.

Keep data, weights, secrets and private cluster details out of Git. Ask before large dataset downloads, destructive actions or publication. Inspect PreferenceRank only at an explicitly supplied location, read-only. Verify PADUM resources and pass local smoke tests before expensive jobs. Check artifact reload on CPU.

After each phase refresh Current Project State and append dated history with phase, objective, status, files, commands, evidence, decisions and rationale, configuration changes, errors and remedies, blockers, next task, open questions and commit if any. For HPC include job ID, sanitized scheduler settings, resource request, actual GPU, versions, status, duration and outputs. Maintain plan, README and experiment registry as work evolves.
