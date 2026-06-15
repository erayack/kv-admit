# Trace CSV format

`kv-admit` accepts CSV traces with this header:

```csv
arrival_tick,prompt_len,true_decode_len,max_tokens
```

Rows are sorted by `arrival_tick` before simulation.
