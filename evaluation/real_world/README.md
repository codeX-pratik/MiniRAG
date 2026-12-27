# Track 2: Real-World Evaluation Benchmark

This folder holds the **real-world benchmark** (separate from the synthetic 12-question development baseline in `evaluation/dataset.json`).

## How to Populate
1. Place **5–10 real technical PDFs** (e.g., research papers, manuals, textbooks, specs) inside `evaluation/real_world/docs/`.
2. Copy `dataset_template.json` → `dataset.json` and write **50–100 manually verified questions** covering:
   - Easy direct fact lookups
   - Multi-paragraph / cross-page synthesis
   - Exact identifiers / formulas / numbers (tests BM25 vs Dense vs Hybrid)
   - Unanswerable out-of-domain questions (20–25% of the set)
3. Verify every `relevant_docs` filename and `expected_pages` number directly in the source PDFs.

## Run Real-World Evaluation
```powershell
python evaluation/run_eval.py `
  --dataset evaluation/real_world/dataset.json `
  --docs-dir evaluation/real_world/docs `
  --output-dir evaluation/real_world/results
```

Report **embedding**, **retrieval**, and **LLM generation** latencies separately. Do not overwrite or fabricate results.
