# Detecting generated text in classical languages

[AIGCTrustDetect at COLING 2027, Shared Task 2](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2) · [Technical report](technical_report.pdf) · [Checkpoints](https://github.com/CoderBak/coling-2027-track2/releases/tag/v1.0) · [Training and API audit](TRAINING.md) · [Execution logs](logs/)

This repository reproduces the 7,031 decisions in [prediction.json](prediction.json). Our detector, Q, uses the Qwen3.5-35B-A3B-Base text model with three Anagram span adapters and one binary document adapter. Each call receives one passage. A positive logit gives **1** for LLM-generated text. Otherwise the result is **0** for human writing.

**For reviewers** · [Training API logs](https://github.com/CoderBak/coling-2027-track2/releases/download/v1.0/training-api.zip) (37 MiB) · [Offline verification](TRAINING.md#verify-the-api-records) · [Verification results](logs/api-verification.txt)

The ZIP contains the prompts, recorded answers and statuses for the 41,189 calls used in training data preparation and review. The verifier checks these against the official training sources. Both verification and inference run locally without an API key.

## Reproduce the predictions

The reference run used Linux x86-64, Python 3.12.3, PyTorch 2.14.0+cu130 and Intel Xeon Platinum 8481C CPUs. All inference runs on CPU with BF16 backbone weights and six threads per passage. The CUDA wheel pins the reference PyTorch build. GPUs are disabled. Allow roughly 80 GB of disk for the base and adapters plus the Python environment. We recommend at least 100 GB of RAM for one resident model, with extra memory for parallel workers.

### 1. Install the reference environment

```bash
git clone --branch v1.0 https://github.com/CoderBak/coling-2027-track2.git
cd coling-2027-track2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python -m unittest discover -s tests
```

The tests run without weights or task inputs. The loader starts with one thread. Each worker switches to six threads before scoring.

### 2. Fetch and verify the inputs

Download the [official evaluation file](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_test.json) under the [task terms](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2#testing-guidelines). The download script fetches four adapters from the GitHub release and the pinned [Qwen base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/tree/0f0813072d2358973511097385626f21fcb6d422) from Hugging Face. The [model manifest](model.json) records the revision and SHA-256 digests.

```bash
curl -fL https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_test.json -o 2_test.json
python verify.py --input 2_test.json
python download.py
python predict.py --verify
```

With an existing copy of that base, use `python download.py --adapters-only` and pass `--base /path/to/base` to the prediction and weight verification commands.

### 3. Run offline

Choose **one** command. The first is portable and serial. The second uses eight independent workers on Linux and needs at least 48 available CPU cores. Run it from a fresh terminal process with the environment variables above. Each worker runs a single passage per forward pass. The reference job used two groups of eight workers on two CPU sockets.

```bash
python predict.py --input 2_test.json --output run/prediction.json
```

```bash
python parallel.py --workers 8 --threads 6 --input 2_test.json --output run/prediction.json
```

Both commands preserve the input order and refuse to overwrite an existing result. The model receives only the text. It has no access to reference predictions, labels, external services or other documents during a decision. To classify one passage, use `python predict.py < passage.txt`.

### 4. Compare the output

```bash
python verify.py --input 2_test.json --predictions run/prediction.json --zip run/track2-final.zip
```

The verifier checks the official input digest, unique IDs, order, integer labels and exact JSON bytes. It reports differences without changing any label. The original ZIP digest can also be reproduced with the reference compression library. Hardware, floating-point kernels or thread counts can affect decisions close to the threshold.

| File | SHA-256 |
|---|---|
| Submitted JSON | `f66c4f0f00ddbe792854f1c02a25dbd7ccd62ec4ac70cc8a12e06711fcce5e31` |
| Original ZIP | `64b3d981b0b5dfe30fddf796d91f5eba4a32d1cd046de6e76829805d74ec48a9` |

## Materials for reviewers

- [Technical report](technical_report.pdf) describes preprocessing, training stages, the binary decision and limitations.
- [Training notes](TRAINING.md) link the recorded training steps to the four released checkpoints. The [API audit](TRAINING.md#verify-the-api-records) can be run separately.
- [Release checks](logs/reproduction.json) distinguish the full archive verification from the fresh inference sample.

Parts of the code are adapted from [Anagram](https://github.com/cal-data-audit/anagram). See the [Anagram notice](notices/Anagram-MIT.txt) and [Qwen license](notices/Qwen-Apache-2.0.txt). The training API logs include task passages. Please follow the [organizers’ data use conditions](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2#testing-guidelines).
