# docs

## charts

`regional_species.png` is the README's species chart: the regional head's species
detections on the held-out test set. It reads the cached embeddings and the saved head,
so it needs no images and no GPU:

```
python scripts/plot_regional_species.py --head outputs/regional_head.pkl
```
