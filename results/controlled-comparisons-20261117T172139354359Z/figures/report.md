# Local results review

Figures show saved evaluation logs, not inferred or fabricated outcomes. Local smoke checks do not establish learned stacking or VSC performance.

## Saved policy evaluations

![Learning curves](learning_curves.png)

| Experiment | Task | Mode | Location | Seeds | Timestep | Success |
| --- | --- | --- | --- | ---: | ---: | ---: |
| stack4cm_entropy_comparison_control | stack | transfer | vsc | 2 | 1024000 | 82.0% |
| stack4cm_entropy_comparison_entropy0 | stack | transfer | vsc | 2 | 1024000 | 64.0% |
| stack4cm_precision_comparison_halfstep | stack | transfer | vsc | 2 | 1024000 | 61.0% |
| stack4cm_precision_comparison_control | stack | transfer | vsc | 2 | 1024000 | 82.0% |

Bands show ±1 sample standard deviation across independent seeds. A single seed gets no uncertainty band. The latest run of a repeated seed is retained, and interpolation stays inside shared measured support. Returns are task-specific; compare matching task/reward protocols. Curriculum pretraining must be counted separately for total-budget comparisons.
