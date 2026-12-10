# Information Intelligence V2.7: learned financial sentiment

This is an optional noncommercial research model, not a market-direction
classifier. Financial PhraseBank (Malo, Sinha, Korhonen, Wallenius, Takala,
2014, Good debt or bad debt) is CC BY-NC-SA 3.0. Source:
https://huggingface.co/datasets/takala/financial_phrasebank
Original pinned archive and SHA-256 are in information_sentiment.py.
No dataset sentences or weights are committed. The research workflow
trains and reports the original annotated sentiment test, not synthetic
returns. The checkpoint artifact is research-only, subject to the dataset
license; obtain commercial permission before commercial use. The corpus
has no article identifiers/dates, so the group split prevents exact and
number-normalized template overlap but cannot guarantee article or temporal
separation or represent today's US market.

The training pipeline selects regularization and temperature using a
separate calibration fold, then evaluates a held-out group fold against
prior and lexical baselines. Numeric NPZ stores only coefficients,
intercepts and metadata (no pickle). Run the research workflow or use the
pinned archive locally:

    python -m foresight.information_sentiment --archive data/phrasebank.zip --model data/sentiment.npz --report data/sentiment-report.json --noncommercial-research
    python -m foresight.information_capture export --db data/info.db --out data/research/information.jsonl --start ISO_START --end ISO_END --sentiment-model data/sentiment.npz

The existing optional information_v2 expert consumes annotated evidence
via its unchanged JSONL interface. Seven new numerical features enter its
model automatically when eligible annotations exist. Model training time
must precede the prediction cutoff; the same raw observations can be
exported without annotations. Mixed checkpoint IDs abstain and model
identity is included in the information input hash. Annotation metadata
is caller-declared; independent provenance still needs review.
Older V2.5 and V2.6 fitted models retain their original column contracts.
No new dependencies, automated promotion, primary model changes or
changes to other project sections.
