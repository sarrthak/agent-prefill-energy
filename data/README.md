# Token-length data for the agent benchmark

Each CSV has two columns, `input_tokens,output_tokens`. The agent benchmark
samples one row per turn: the input length becomes that turn's tool output,
the output length its reply (capped by `--max-delta` / `--max-gen`).

| file | source | licence |
|---|---|---|
| `azure_code.csv` | Azure LLM inference trace 2023, code (8,819 requests): `ContextTokens`, `GeneratedTokens` | CC BY 4.0 |
| `azure_conv.csv` | Azure LLM inference trace 2023, conversation (19,366 requests) | CC BY 4.0 |
| `burstgpt_conv.csv` | BurstGPT_1.csv, "Conversation log" rows with a non-empty response, 20,000-row random sample (seed 0) of 145,707 | CC BY 4.0 |
| `imdb.csv`, `cnn_dailymail.csv`, `wmt14.csv`, `wikitext2.csv` | written by `prepare_workloads.py` with the model's tokenizer | dataset licences |

Sources
- P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki, R. Bianchini. "Splitwise: Efficient generative LLM inference using phase splitting." ISCA 2024. Data: https://github.com/Azure/AzurePublicDataset (AzureLLMInferenceDataset2023.md)
- Y. Wang, Y. Chen, Z. Li, X. Kang, Z. Tang, R. Guo, X. Wang, Q. Wang, A. C. Zhou, X. Chu. "BurstGPT: A Real-world Workload Dataset to Optimize LLM Serving Systems." arXiv:2401.17644, 2024. Data: https://github.com/HPMLL/BurstGPT
