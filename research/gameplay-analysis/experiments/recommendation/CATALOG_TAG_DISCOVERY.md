# Catalog tag discovery

Goal: recover existing Steam-vocabulary tags omitted from game metadata using gameplay. This is an exploratory experiment, not a production tagging policy. The historical 23-feature classifier bank and original catalog remain unchanged.

## Run

From the repository root on Windows, run `run_catalog_tag_discovery.bat`. It uses the existing locked Python environment. No original gameplay media is needed. The first CLIP run may download weights. Outputs are local under the ignored research outputs directory; an existing output directory is never overwritten. Provide a different output directory with the optional first argument for a separate run.

From research/gameplay-analysis:

```
uv sync --locked --python 3.12
uv run --locked python -m unittest tests.test_catalog_tag_discovery
uv run --locked python experiments/recommendation/catalog_tag_discovery.py --output outputs/catalog_tag_discovery
```

Add `--metadata-only` and choose a different output directory to reproduce the metadata baselines without model weights. Use `--revision` to pin a verified Hugging Face model revision; the resolved revision is logged when available.

## Method

The frozen research catalog contains 1,621 games and 438 unique comma-separated tags. Seven historical game profiles contain the means of normalized CLIP image embeddings; five have matched catalog IDs. Score every tag using two text prompts. The mean image vector dotted with the mean of the normalized text vectors equals the average of all frame/prompt cosine similarities; neither mean is renormalized. No softmax is applied. Ten tags have more explicit descriptions as an initial prompt experiment. All other tags are still scored; the conservative visual subset is for reporting and human review only, not an assertion that any tag can be confidently inferred.

Leave one known tag out at a time; rank it against all tags not already present in the remaining context. Compare visual-only scores, tag popularity, and mean smoothed conditional co-occurrence. Exclude all five matched query games from the metadata training catalog. Midranks handle ties; reported hit rates use the midrank cutoff. Aggregate the metrics equally across games. The remaining metadata is used to filter candidates for every method. This test measures recovery of catalog assignments, not true precision or reliable discovery of genuinely missing tags. Unlisted tags are unknown. Correlated tags can help metadata recovery.

## First executed result

Local numerical validation used the exact historical catalog and profile blobs in the consolidated branch (Git blob IDs 545e05d14d4cb5b318785a98f06dcd79b3e96efc and 3e93f8ff8616d98d48280e59e6eccc21f4b8da46). Three unit tests passed; CLIP execution is pending because the local validation environment lacks transformers and the pretrained weights.

| Scope | Method | Games | Withheld tags | MRR | Hit@5 | Hit@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All | Popularity | 5 | 100 | 0.223925 | 0.290000 | 0.400000 |
| All | Co-occurrence | 5 | 100 | 0.298737 | 0.390000 | 0.580000 |
| Visual subset | Popularity | 5 | 19 | 0.077488 | 0.116667 | 0.216667 |
| Visual subset | Co-occurrence | 5 | 19 | 0.181845 | 0.276667 | 0.506667 |

Input SHA-256:
- Catalog: 5bdb73de3e246b7b2b827241ca454ca3df9f95676e1c56d1ecf3250fe1123bb7
- Profiles: 09c1371c1b677c6718af9096e1448fba6095583817b8538a20a6cec437b073cd

## Outputs and limitations

- vocabulary.csv: exact vocabulary and prompt templates
- withheld_tags.csv and summary.csv: per-test and game-macro metrics
- all_tag_scores.csv: 7 x 438 scores, including unlisted and unmapped metadata
- review_candidates.csv: unlisted tags from the provisional visual subset, with blank decision/evidence fields
- text_embeddings.npz and run.json: reproducibility information

No tags are automatically assigned. These historical profiles include targeted footage (e.g. Terraria and Hollow Knight); they are not representative coverage or an independent test of trained models. Five mapped games are too few to select thresholds or make general claims. No holdout should be used for subsequent supervised training or threshold fitting. Verify prompt quality and encoder revision compatibility; calibrate on development games, independently review true additions, and evaluate on game-disjoint holdouts. Nonvisual tags need audio, temporal, textual or store evidence. Supervised weak-label learning, approved catalog augmentation, recommendation evaluation, frontend result export and live uploads are follow-up work.
