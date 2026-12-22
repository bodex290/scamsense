# ScamSense

Checks a message for scam tactics **on your phone**. The message is never sent anywhere.
University proof of concept (IOT6000U, Queen Mary University of London). Not a finished safety product.

## What it does
1. You paste a message.
2. `harden()` undoes disguises such as spaced-out letters and digits for letters.
3. A small transformer (int8 ONNX, run by ONNX Runtime in the browser) scores it as genuine, spam or scam, and tags the seven persuasion principles of Stajano and Wilson (2011).
4. You see plain advice for each tactic. An optional report preview shows the only data a bank would get.

## Run it
```bash
cd web && npm ci
npm run dev                                  # try it
npm test                                     # unit tests, incl. Python/TypeScript parity
npm run build && npx playwright install chromium && npm run e2e   # browser and security tests
```
Open `/?bench` on a phone to measure speed and download size. To deploy, import the repo in Vercel with root directory `web`.

## Train it
Open `notebooks/scamsense_training.ipynb` in Google Colab with a T4 GPU, or:
```bash
cd ml && pip install -r requirements.txt && python prepare_data.py && python train_transformer.py --model tiny
```

## Results
All numbers come from `results/results.json`. Test scams are 652 real reports sent from UK networks, never seen in training.

| Model | UK scams caught | Genuine flagged | Synthetic service texts flagged | Size |
|---|---|---|---|---|
| Assessment 001 export | 44.3% | 0.6% | 6/40 | 0.45 MB |
| TF-IDF, retrained | 87.7% | 0.0% | 4/40 | not exported |
| Tiny transformer, from scratch (current demo) | 95.2% | 0.5% | 6/40 | 1.74 MB |
| MiniLM-L6, DistilBERT | run the notebook | | | |

## Known limits
- Genuine personal messages in the data pre-date 2015. Genuine bank and delivery messages are AI-written templates. False alarms on real service messages are therefore not yet measured: see `ml/evaluate_real_service.py`.
- English only. "Hi Mum" scams are rare in the data (10 in the UK test set).
- The content security policy cannot stop a malicious browser extension or page navigation.

## Data and licences
Code: MIT. Corpora are downloaded, not redistributed: UCL smishing reports (Agarwal et al., 2025, CC BY 4.0), UCI SMS Spam Collection (Almeida et al., 2011), NUS SMS Corpus (Chen and Kan, 2013).

## AI use
Most of this code was written by Claude (Anthropic) as an agentic coding tool, directed and reviewed by Samuel Ojeiwa. Commits by Claude carry its name. See `docs/ai-log.md`.
