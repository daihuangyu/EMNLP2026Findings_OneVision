# Data format

Each dataset is UTF-8 JSONL with one object per line. The examples use synthetic identifiers. Image paths are relative to `--image-root`. View IDs consumed by a stage must exist in its catalog. A catalog may include multiple views of the same item.

## Catalog

A catalog row provides the image and training annotations for one view.

```json
{"view_id":"cup-front","item_id":"cup-1","image":"cup/front.png","title":"Ceramic cup","category":"drinkware","category_features":[0.2,-0.1,0.5],"statistics":[45.0,12.0,2.0],"rank_score":0.7}
```

- `view_id` is unique per catalog. `item_id` groups views for item-level retrieval.
- `title` and `category` are text used by GR pretraining. Supply a nonempty category.
- `category_features` contains a fixed-width category embedding. Run `features --category-model <model>` to generate it with BGE. The `features` command also populates `visual_features` using the aligned ViT.
- `statistics` optionally provides one fixed-width vector per catalog row. PCA requires at least `--dimension` statistic features and at least that many fit rows. Numeric features must be finite.
- `rank_score` optionally orders items sharing a leaf SID. It defaults to zero, with item ID as the tie-breaker. To apply Eq. 13, supply `5 * orders_30d + 0.01 * gmv_30d + 0.1 * clicks_30d` as the item score for each of its views.
- `encode-catalog` emits `sid` as a zero-based integer array in codebook order. The same SID may map to multiple items.
- `codebook_id` identifies the VRQ checkpoint that produced the SIDs. Preserve it when filtering or copying catalog rows. GR training and retrieval check it against the model checkpoint.

## View pairs

Image alignment and VRQ use the alignment training pair file. Multi-view SFT takes its own file in the same format. Supply any similarity filtering and product-region crops upstream. Appendix A.5 gives the paper's thresholds.

```json
{"views":["cup-front","cup-side"]}
{"views":["mug-front"]}
```

A single view is a valid self-target for multi-view SFT. Image alignment and RQ training use two-view rows. VRQ fitting reads feature vectors for the views in those training pairs. When training RQ with in-batch negatives, sample pairs so semantically equivalent items are unlikely to appear as separate positives in the same batch.

## Personalized training and preferences

Use the same query and history fields for personalized SFT, DPO, and distillation. Supply either `query`, a catalog view ID, or `image`, a query path relative to `--image-root`. Histories must precede the query and be ordered from oldest to most recent. Long-term history uses up to `--history-limit` click or purchase SIDs for mean pooling. Short-term history takes up to five recent image-search clicks, capped by `--history-limit`.

```json
{"query":"cup-front","chosen":"cup-side","long":["bottle-front"],"short":["cup-front"]}
```

DPO adds one or two lower-preference views as `rejected`. Remove rows with collisions among the chosen and rejected SIDs because BART assigns the same sequence probability to items with the same SID.

```json
{"query":"cup-front","chosen":"cup-side","rejected":["bottle-front","mug-front"],"long":["bottle-front"],"short":["cup-front"]}
```

## Inference queries and results

The query image can be outside the catalog. Retrieval uses the history limit saved in the checkpoint unless you set `--history-limit`. The retained history views must exist in the catalog.

```json
{"query_id":"example-1","image":"queries/cup.png","short":["cup-front"]}
```

The output JSONL has one row per query. A SID score is the sum of next-token log-probabilities for its fixed-depth code. Every item at that leaf shares the score.

```json
{"query_id":"example-1","results":[{"item_id":"cup-1","sid":[32,5,18,7,13],"sid_log_probability":-6.4}]}
```
