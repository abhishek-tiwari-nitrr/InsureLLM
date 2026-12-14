# Data

| File | Contents |
|---|---|
| `sources.txt` | The corpus: one `name url` line per policy document (18 PDFs: 13 Indian, 5 US federal). `insurellm fetch` downloads them into `pdfs/`. |
| `eval.jsonl` | The evaluation set: one JSON object per line. |
| `pdfs/` | Downloaded PDFs (git-ignored: the documents belong to their publishers). Any PDF saved here is added to the corpus. |

## Evaluation format

```json
{"question": "What co-payment applies to every claim under Arogya Sanjeevani?", "keywords": ["5%"]}
{"question": "What is the excess for a windscreen claim under a UK comprehensive car insurance policy?", "answerable": false}
```

- **Answerable** items list `keywords`: facts a correct answer must contain. Matching is on whole tokens, with amounts normalised (`Rs 10,00,000` matches `10 lakh`, `$2,400` matches `2400`), and the score is the share of keywords found.
- **Unanswerable** items (`"answerable": false`) score 1 only when the model declines with `INSUFFICIENT_CONTEXT`.
- Training questions too similar to these are removed automatically, so the evaluation stays fair. Aim for 50–100 items, about a fifth unanswerable.
