# Training and audit record for Q

The [prediction instructions](README.md#reproduce-the-predictions) use frozen weights. The reference functions in [training/](training/) expose the training calculations and audit procedures. Replaying inference requires neither retraining nor a paid API.

## Data and provenance

The organizers’ [2_train.json](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_train.json) contains 20,000 pairs from 4,000 human originals. We grouped each original with its five generations. We connected groups sharing normalized text, long matching substrings or a Jaccard similarity of at least 0.80 between normalized character 13-gram sets. The resulting 3,868 components stayed intact when we partitioned the sources.

Q used 700 source families in each training language, Arabic, Ancient Greek, Classical Chinese and Latin. The [source manifest](logs/sources.jsonl.gz) records the SHA-256 of each human text and its five generations in file order. The 2,800 training families provide 16,800 passages for binary training.

### Transformations for span supervision

For the span stages, an API call used one human original from the training partition. Each request had a single user message with no tools or retrieval. The [prompt functions](training/prompts.py) cover light editing, local edits, restyling, recasting, reconstruction and rewriting an ending. Writers received instructions to preserve the period, language, entities and claims of the original. The routes used were OpenAI, Anthropic and OpenRouter. The [ledger](logs/calls.jsonl.gz) gives each requested model, served model, provider, time, status, token counts and source hash. The [summary](logs/augmentation.json) lists the returned models and counts.

We checked length, copying, character script, new numbers, output wrappers and completion state. Another model family compared each eligible transformation with its original and rejected unsupported changes. We allowed one replacement attempt for eligible rejected transformations. We then removed duplicate outputs and required usable alignments and token coverage. The audit verifies the inputs and screening decisions. Automated review cannot establish perfect factual fidelity.

| Use | Human originals | Retained transformations | Joined passages | Total |
|---|---:|---:|---:|---:|
| Span fit | 2,640 | 12,565 | 3,734 | 18,939 |
| Span validation | 160 | 735 | 208 | 1,103 |

The validation subset held out 40 training sources per language. The 21 fitting writers and three validation writers used distinct checkpoints. The document stage subsequently used all 2,800 training families with their official generations.

## Checkpoints and execution logs

The training seed was 20261224. The [span configuration](logs/span-config.json), [step log](logs/span.jsonl), [epoch log](logs/span-epochs.json) and [checkpoint record](logs/span-done.json) document the initial three stages. Each stage started a fresh LoRA adapter and merged its retained weights into the backbone before the next stage. The auxiliary span heads are discarded at inference.

| File | LoRA rank | Epoch kept | Objective and selection |
|---|---:|---:|---|
| segment.safetensors | 16 | 1 of 1 | Estimate the machine contribution in 15 bins |
| repeat2.safetensors | 16 | 3 of 3 | Repeat each window, add token and mixture losses, validation token Macro-F1 0.5716 |
| crops.safetensors | 8 | 1 of 2 | Sample windows up to 512 tokens near boundaries, validation token Macro-F1 0.5787 |
| Q.safetensors | 16 | 5 of 5 | Final binary document update, step 875 |

[Character alignment](training/alignment.py) identifies preserved runs and ambiguous fragments. [Span losses](training/spans.py) use human, assisted and generated targets. The machine-share target gives an assisted character half weight. The first three stages used batches of 32, peak rates of 0.0001 for segment and repeat, and 0.00002 for crops. The span configuration’s calibration parameter belongs to the span recipe. The final binary classifier uses a fixed threshold of zero.

### Document training

Each update used 16 human and generated pairs. [The sampler](training/document.py) rotates through each source’s five generations once over five epochs. Each passage gets a view sampled from canonical, light, strict or plain normalization with probabilities 0.55, 0.10, 0.20 and 0.15. The plain view removes combining marks. Eight passages per update get a second, different view, four per class.

We minimized binary cross-entropy across all views plus 0.2 times the paired ranking loss and 0.1 times the symmetric consistency loss. The ranking loss averages softplus of one plus the human logit minus the generated logit. Consistency uses the symmetrized Bernoulli KL divergence between views.

AdamW used peak learning rates 0.0001 for the adapter and 0.0003 for the head, betas 0.9 and 0.98, epsilon 0.000001, weight decay 0.01 and gradient clipping at 1.0. We used 8% warm-up and cosine decay to 10% of the peak. The [document configuration](logs/document-config.json) records the six training processes. The [step log](logs/document.jsonl) gives a moving average over the last 25 updates, or all available updates at the start. Each metrics array gives total loss, cross-entropy, ranking loss, consistency loss and gradient norm in order.

The [completion record](logs/document-done.json) includes all five epoch hashes. The [selection record](logs/frozen.json) extracts the deployed settings fixed on December 24, 2026 at 23:22 UTC. The final model uses canonical normalization and one scalar logit. Label 1 requires a logit strictly above zero. No threshold search on evaluation passages was performed.

## Verify the API records

[Download the training API logs](https://github.com/CoderBak/coling-2027-track2/releases/download/v1.0/training-api.zip) or run the commands below from the repository root. Python 3.12 and its standard library are sufficient. The audit reads the ZIP directly and makes no API calls.

```bash
curl -fL https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_train.json -o 2_train.json
curl -fL https://github.com/CoderBak/coling-2027-track2/releases/download/v1.0/training-api.zip -o training-api.zip
python -m training.audit --train 2_train.json --calls training-api.zip
```

ZIP SHA-256 `62c98927dfe4dd320e8610fcd7768d1c5b424dfc5290374cbded728ed607ea44` · [Expected verification output](logs/api-verification.txt)

### Training and review

Each row of `training.jsonl` corresponds to the same row in the [training ledger](logs/calls.jsonl.gz). The 41,189 calls comprise 32 probes, 22,142 transformation requests and 19,015 reviews. All 41,154 successful calls include the recorded answer text. The 35 failed attempts have a status and no saved response body.

The verifier checks the published ZIP digest, reconstructs prompts using the official training originals and matches each candidate in a review to a writer response. It checks all 13,300 retained transformations against passing reviews. The ledger’s original `sha256` values refer to the records before metadata removal. The ZIP checksum covers the public copies. To check only the ledger and source assignments, run `python -m training.audit --train 2_train.json`.

The training records preserve prompts, model names, statuses and recorded answer text. We removed billing data, service identifiers, headers, signatures and provider diagnostics. The logs contain official training passages. Please follow the [shared task conditions](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2#testing-guidelines).
