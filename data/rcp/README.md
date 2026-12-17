# RCP-nDCG on the gym's pools: cost

`cost.csv`: one row per task for RCP-nDCG run with its own recipe (gpt-oss-120b) on the 28 tasks, with the tasks' own
queries and the union of the 28 models' top 10 as candidates. Every number is counted from the run's judgement records
(one record per judge call, with its token counts and the time it was answered).

- `calls`, `input_tokens`, `output_tokens`: over the tournament and rubric steps.
- `judge_seconds`: active judging time, the sum of the gaps between consecutive answers, leaving out pauses of more
  than 10 minutes (15 runs were interrupted and resumed in another job). On the 13 uninterrupted runs this is 94-99% of
  the step durations the runs recorded themselves.
- Every job served the judge on two H100 GPUs, so GPU-seconds are `judge_seconds` times two.

`gym_cost.csv`: JEV-27B on the same pools (all 28 tasks, no failed grades), one H100 GPU, 32 concurrent requests, 16,000 characters per document.
`seconds` is the wall clock of the grading loop, after the server is up.
