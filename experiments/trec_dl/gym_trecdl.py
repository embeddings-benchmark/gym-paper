"""MTEB Gym on the TREC DL 2019+2020 subcorpus, with the paper's settings.

  python gym_trecdl.py generate <generator_url>          write the generated query set (DeepSeek-V4-Flash)
  python gym_trecdl.py encode <model> [<generator_url>]  one model's predictions on both query sets
  python gym_trecdl.py judge <judge_url> [<generator_url>]  pointwise + pairwise, both query sets
"""
import json, sys
from pathlib import Path
import mteb_gym as gym
from mteb_gym.models.jev_wrapper import JevServer

H = Path(__file__).resolve().parent
CORPUS = str(H / "data" / "corpus.jsonl")
OWN = str(H / "data" / "queries.jsonl")          # the 97 NIST-judged DL19+DL20 queries
MODELS = json.loads((H / "models.json").read_text())
CACHE, OUT = H / "cache", H / "results"
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
GEN_NAME = "deepseek-ai/DeepSeek-V4-Flash"  # served name as in the paper records (deepseek-ai/DeepSeek-V4-Flash+0e4b4485586e)
GEN_EXTRA = {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": "high"}   # as gym-runs/synthetic.py
ARMS = {"original": dict(queries=OWN, n_queries=97), "synthetic": dict(queries="synthetic", n_queries=100)}

def generator(url=None):
    # the URL is not part of the query set's identity, so encoding and judging can name the generator without a server
    return gym.LLM(GEN_NAME, base_url=url or "http://127.0.0.1:9/v1", api_key="EMPTY", timeout=1800, extra_body=GEN_EXTRA)

def predict(model, arm, gen_url, bs=32):
    for b in (bs, 8, 2, 1):
        try:
            return gym.predict(corpus=CORPUS, model=model, generator=generator(gen_url) if arm == "synthetic" else None,
                               task_instruction=INSTRUCTION, seed=0, cache_folder=CACHE, batch_size=b, workers=32, **ARMS[arm])
        except Exception as e:
            if "out of memory" not in str(e).lower(): raise
            import gc, torch; gc.collect(); torch.cuda.empty_cache()
    raise RuntimeError("OOM at batch size 1")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "generate":
        predict("mteb/baseline-bm25s", "synthetic", sys.argv[2])
    elif cmd == "encode":
        model, gen_url = sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else None)
        predict(model, "original", None)
        predict(model, "synthetic", gen_url)   # the query set is cached by now; the generator is only its identity
    elif cmd == "judge":
        judge_url, gen_url = sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else None)
        judge = JevServer("autotrust/JEV-27B", None, judge_url)
        # pairwise reads 4000 characters per document by default; passing doc_chars would also change the generated query set
        for arm in ARMS:
            for judging, extra in [("pointwise", {}), ("pairwise", dict(pairs_per_query=26))]:
                res = gym.run(corpus=CORPUS, models=MODELS, judge=judge, generator=generator(gen_url) if arm == "synthetic" else None,
                              judging=judging, task_instruction=INSTRUCTION, top_k=10, seed=0, cache_folder=CACHE,
                              output_folder=OUT / arm, workers=32, **ARMS[arm], **extra)
                print(arm, judging, res.path, flush=True)
