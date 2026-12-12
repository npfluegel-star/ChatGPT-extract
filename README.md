# ChatGPT-extract

Turns a ChatGPT data export (`.zip` or `conversations.json`) into LLM-ready context files, so your history can seed a new model or agent. It reads the export one conversation at a time, so memory stays bounded even on multi-GB exports.

## Usage

```bash
pip install ijson tiktoken      # optional: streaming parse + exact token counts
python chatgpt_extract.py export.zip --out ./chatgpt_extract
```

| Flag | Default | Effect |
|---|---|---|
| `--out DIR` | `./chatgpt_extract` | output directory |
| `--token-budget N` | 6000 | max tokens per corpus chunk file |
| `--include-assistant` | off | include assistant turns (default: your messages only) |
| `--full-transcripts` | off | also write one markdown file per conversation to `transcripts/` |
| `--progress-every N` | 100 | progress logging interval |

## Output
- **Token-budgeted corpus chunks** of your own messages, sized to paste or load as context
- **`custom_instructions.md`**: your ChatGPT custom instructions, if the export has them
- **`index.csv`**: one row per conversation (title, date, size)
- **`transcripts/`** (optional): full per-conversation markdown

Without `ijson` it falls back to `json.load` (peak memory = file size). Without `tiktoken`, token counts are estimated at about 4 characters per token.

## License
MIT
