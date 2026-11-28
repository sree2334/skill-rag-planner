112 heldout tasks, 120 skills, llm=oracle-bfs, embedder=hash

| context | success (95% CI) | first try | repairs | plan length / optimal | prompt chars |
|---|---|---|---|---|---|
| full | 1.000 (1.00-1.00) | 1.000 | 0.00 | 1.00 | 19853 |
| gold | 1.000 (1.00-1.00) | 1.000 | 0.00 | 1.00 | 1560 |
| bm25@5 | 0.188 (0.12-0.26) | 0.188 | 1.62 | 1.00 | 1933 |
| bm25+expand@5 | 0.634 (0.54-0.72) | 0.634 | 0.73 | 1.00 | 2118 |
| hybrid+expand@5 | 0.562 (0.47-0.65) | 0.562 | 0.88 | 1.00 | 2132 |
| bm25+expand@8 | 0.786 (0.71-0.86) | 0.786 | 0.43 | 1.00 | 2631 |
