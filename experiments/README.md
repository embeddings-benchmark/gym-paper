# Experiments behind the human-agreement results

These scripts produced the data files in `../data/` that the analysis scripts in `../analysis/` turn into
tables and figures. They ran on our Slurm cluster with GPUs; paths under `/data/home/...` are that cluster's
and need adjusting elsewhere. The judge is `autotrust/JEV-27B` served with vLLM, and the query writer is
DeepSeek-V4-Flash, as in the rest of the paper (MTEB Gym 0.3.0).

## `trec_dl/`: TREC Deep Learning 2019 and 2020

1. `build_subcorpus.py` (`build_subcorpus.sbatch`): the 97 judged queries and a 102K-passage sample of MS MARCO
   that holds every NIST-judged passage and BM25's top 1,000 per query.
2. `gym_trecdl.py`: MTEB Gym on that corpus with the paper's 28 models (`models.json`), on the real queries and on
   100 generated ones. `gen.sbatch` writes the generated queries, `encode.sbatch` runs each model, `judge.sbatch`
   grades (pointwise) and compares (pairwise) with JEV-27B.
3. `nist_scores.py`: each model's nDCG@10 with NIST's labels.
4. `final_results.py` writes `final_results.json` (copied to `../data/trec_dl/agreement.json`), and
   `significant_pairs.py` writes `significant_pairs.json` and `pair_gaps.json` (copied to `../data/trec_dl/`).

`freeze.txt` and `freeze-tf4.txt` are the two Python environments (the second for models that need
transformers 4).

## `cohere_judge/`: the blind study of Schmidt et al. (RCP-nDCG)

Their data: `fabianschmidt-cohere/rcp-ndcg-external-validation` and the code at
https://github.com/cohere-ai/rcp-ndcg.

1. `rebuild_lists.py`: the two top-5 lists shown in each text contest, from their released reranker runs, checked
   against the documents the annotators graded.
2. `build_items.py`, `build_all_items.py`: one item per contest, documents as Gym's judges see them (ViDoRe pages
   as images).
3. `judge_contests.py` (`jev_contests.sbatch`) and `judge_contests_vl.py` (`jev_vl_contests.sbatch`, JEV-27B-VL on
   page images): pointwise grades and pairwise verdicts for every contest. Output: `../data/cohere/`.
4. `analyze.py`: the first version of the agreement table; `../analysis/cohere_humans.py` is the one the paper uses.

`arena_full.py` is an extra analysis of all MTEB Arena votes (ties included) on `../data/arena/`.
