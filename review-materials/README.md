# Review materials

Supplementary materials for peer review.

- `annotation_guidelines.md`: guidelines given to human annotators. They cover the salience filter, the four-dimensional distance vector [Temporal, Spatial, Social, Hypothetical], the near/far/N/A boundaries for each dimension, the split rules for borderline cases, example sentences, and the annotation workflow.
- `annotation_prompts.md`: the two GPT-5-nano annotation-assist prompts, reproduced verbatim. The Round 1 prompt was used for annotations 1–80, and the revised Round 2 prompt from annotation 81 onward.
- `llama_configs/`: configuration files (`llama_stage1.yaml`, `llama_stage2.yaml`) for the prompted LLaMA-3.2-3B-Instruct baseline. They contain the system and user prompts. These are copies of the files in `configs/`.
- `extended_tables.md`: four tables with full detail. They cover corpus construction (sequential filters), realised controls per matching stratum, descriptive statistics of the control variables, and initial variance inflation factors.
