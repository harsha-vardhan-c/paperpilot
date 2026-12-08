# Evaluation
Use 5 real research papers, 30–50 independently checked questions. The ID is the first 24 hex characters of SHA-256 of the downloaded PDF bytes (visible in GET /papers). Make `eval/golden.jsonl`, one JSON object per line:

    {"paper_id":"REPLACE_WITH_REAL_ID","question":"Which optimizer did the authors use?","evidence":["exact distinctive phrase from PDF"],"expected_answer":"Verified answer","answerable":true}
    {"paper_id":"REPLACE_WITH_REAL_ID","question":"Question confirmed absent from paper","evidence":[],"expected_answer":"","answerable":false}

No measured performance is bundled. Exact phrase matching is a retrieval proxy; review misses manually. `--answers` invokes the cloud LLM and judge, may incur cost, and is not an independent human assessment. Test on held-out questions as well. Compare vector versus hybrid and k=3/6/10. Changing chunking parameters creates a new index; re-upload the corpus.
