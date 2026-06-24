# Pipeline and developer tasks. Override paths on the command line, e.g.
#   make download DEST=/mnt/hdd/oregon
#   make predict IMAGES=/mnt/hdd/oregon/images
PY ?= python
DEST ?= data/oregon
IMAGES ?= $(DEST)/images
METADATA ?= $(DEST)/oregon_critters.json
PREDICTIONS ?= outputs/predictions.json
SKEL ?= outputs/skeleton
HEAD ?= outputs/regional_head.pkl
HEAD_CELL ?= outputs/regional_head_cell.pkl
SPECIES ?= other bird

.DEFAULT_GOAL := help
.PHONY: help all download predict evaluate evaluate-detection eval-end-to-end fair-comparison crops embed regional save-head eval-detector eval-sequences plot-regional-species plot-regional-diagnostics split-sweep compare-heads diagnose-confusion fetch-cache cache-lock reproduce inspect-annotations report-locations check-official-split check-empty-split detection-at-prevalence year-split-hja skeleton format check

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | sort \
		| awk 'BEGIN{FS=":.*?## "}{printf "  %-10s %s\n", $$1, $$2}'

all: predict evaluate  ## predict, evaluate

download:  ## download the dataset images from LILA
	$(PY) scripts/download_oregon.py --dest $(DEST)

predict:  ## run SpeciesNet over the images
	$(PY) scripts/predict.py --images $(IMAGES) --output $(PREDICTIONS)

evaluate:  ## held-out metrics (site-disjoint) -> outputs/
	$(PY) scripts/evaluate.py --by-stem --predictions $(PREDICTIONS) --metadata $(METADATA) --images-root $(IMAGES)

evaluate-detection:  ## empty-vs-animal detection on the FULL set (the site-disjoint split can't measure it) -> results/detection.md
	$(PY) scripts/evaluate_detection.py --predictions $(PREDICTIONS) --metadata $(METADATA) --images-root $(IMAGES)

detection-at-prevalence:  ## reweight detection precision/recall to a deployment-like empty prevalence (needs detection.json, CPU) -> results/detection_prevalence.md
	$(PY) scripts/detection_at_prevalence.py

eval-end-to-end:  ## end-to-end species ID on the cell-level headline split (CPU) -> results/end_to_end.md (needs make regional)
	$(PY) scripts/eval_end_to_end.py --merge-cell --seed 5 --head $(HEAD_CELL) --metadata $(METADATA) --predictions $(PREDICTIONS)

fair-comparison:  ## fair head-vs-SpeciesNet number on the labels SpeciesNet can express (cache, CPU) -> results/fair_comparison.md
	$(PY) scripts/fair_comparison.py --metadata $(METADATA) --predictions $(PREDICTIONS)

crops:  ## export labeled animal crops -> outputs/crops/
	$(PY) scripts/export_crops.py --metadata $(METADATA) --images-root $(IMAGES)

embed:  ## extract frozen-backbone embeddings -> outputs/embeddings/
	$(PY) scripts/extract_embeddings.py --crops-dir outputs/crops

regional:  ## fit + evaluate the cell-level headline head, saving it for the deployment evals -> results/regional.md
	$(PY) scripts/train_head.py --by-stem --merge-cell --seed 5 --save-head $(HEAD_CELL)  # seed 5 ~ cross-draw median

# Two heads, by design. save-head fits the BY-STATION head (--by-stem, no --merge-cell) that the
# GPU detector-box check and the regional figures load; its split matches the by-station pooled_site_split those
# re-derive. make regional fits the CELL-LEVEL head (--merge-cell --seed 5), the headline, and
# saves it to $(HEAD_CELL) for the CPU deployment evals (eval-end-to-end, eval-sequences), which
# pass --merge-cell --seed 5 to re-derive the SAME split the head trained on, disjoint from it
# (no leak). Crossing them (a by-station eval on the cell head, or the reverse) would leak.
save-head:  ## fit the by-station head for the figures and the GPU detector-box check -> $(HEAD)
	$(PY) scripts/train_head.py --by-stem --save-head $(HEAD) --out outputs/regional_by_station.md

eval-detector:  ## score the head on detector boxes; first run embeds on GPU and caches, reruns on CPU (needs the head)
	$(PY) scripts/eval_detector_boxes.py --by-stem --metadata $(METADATA) --images-root $(IMAGES) --predictions $(PREDICTIONS) --head $(HEAD)

eval-sequences:  ## soft-vote the cell-level head per detection burst (CPU) -> results/sequences.md (needs make regional)
	$(PY) scripts/eval_sequences.py --by-stem --merge-cell --seed 5 --head $(HEAD_CELL) --metadata $(METADATA)

plot-regional-species:  ## chart the head's species detections on the test split -> docs/ (needs the head)
	$(PY) scripts/plot_regional_species.py --by-stem --head $(HEAD)

plot-regional-diagnostics:  ## confusion matrix + per-class PR curves for the head -> docs/ (needs the head, CPU)
	$(PY) scripts/plot_regional_diagnostics.py --head $(HEAD)

split-sweep:  ## regenerate the split-seed variance band (cell + by-station, CPU) -> results/split_variance.md
	$(PY) scripts/split_sweep.py --by-stem --out results/split_variance.md

compare-heads:  ## compare heads default vs matched tuning across the cell-level draws (CPU, slow) -> results/head_comparison.md
	$(PY) scripts/compare_heads.py --tuned --out results/head_comparison.md

year-split-hja:  ## held-out-year (temporal) split on the Andrews grid, from the cache (CPU) -> results/hja_year_split.md
	$(PY) scripts/year_split_hja.py

diagnose-confusion:  ## diagnose where one species' crops are misread (SPECIES="other bird", CPU)
	$(PY) scripts/diagnose_confusion.py --by-stem --species "$(SPECIES)"

CACHE_TAG ?= reproducibility-cache
fetch-cache:  ## download the release cache into place and checksum-verify it against cache.sha256; needs gh
	mkdir -p outputs/embeddings/dinov2_vitl14 outputs/crops outputs data/oregon
	gh release download $(CACHE_TAG) --pattern train.npz --dir outputs/embeddings/dinov2_vitl14 --clobber
	gh release download $(CACHE_TAG) --pattern test.npz --dir outputs/embeddings/dinov2_vitl14 --clobber
	gh release download $(CACHE_TAG) --pattern detector_boxes.npz --dir outputs/embeddings/dinov2_vitl14 --clobber
	gh release download $(CACHE_TAG) --pattern manifest.csv --dir outputs/crops --clobber
	gh release download $(CACHE_TAG) --pattern predictions.json --dir outputs --clobber
	gh release download $(CACHE_TAG) --pattern oregon_critters.json --dir data/oregon --clobber
	sha256sum -c cache.sha256

cache-lock:  ## (re)generate cache.sha256 from the cache currently in place on disk
	sha256sum outputs/embeddings/dinov2_vitl14/train.npz outputs/embeddings/dinov2_vitl14/test.npz \
		outputs/embeddings/dinov2_vitl14/detector_boxes.npz outputs/crops/manifest.csv \
		outputs/predictions.json data/oregon/oregon_critters.json > cache.sha256

reproduce:  ## regenerate every CPU-reproducible results/*.md from the pinned cache, in one pass
	$(MAKE) regional         # results/regional.md + the cell-level head the deployment evals load
	$(PY) scripts/split_sweep.py --by-stem --out results/split_variance.md
	$(MAKE) eval-sequences   # results/sequences.md, cell-level
	$(MAKE) eval-end-to-end  # results/end_to_end.md, cell-level
	$(PY) scripts/evaluate.py --by-stem --predictions $(PREDICTIONS) --metadata $(METADATA) --images-root $(IMAGES) --out-md results/metrics.md
	$(PY) scripts/evaluate_detection.py --predictions $(PREDICTIONS) --metadata $(METADATA) --images-root $(IMAGES)
	$(PY) scripts/detection_at_prevalence.py
	$(PY) scripts/fair_comparison.py --metadata $(METADATA) --predictions $(PREDICTIONS)
	$(PY) scripts/year_split_hja.py
	$(PY) scripts/report_locations.py --out results/locations.md
	$(PY) scripts/check_official_split.py --metadata $(METADATA)
	@echo "reproduce OK: regenerated results/ (detector_boxes.md is GPU-only; run make eval-detector)"

inspect-annotations:  ## show the raw dataset annotations behind a species' crops (SPECIES=, CPU)
	$(PY) scripts/inspect_annotations.py --metadata $(METADATA) --species "$(SPECIES)"

report-locations:  ## camera-location counts + the site_stem id distribution -> results/locations.md (CPU)
	$(PY) scripts/report_locations.py --out results/locations.md

check-official-split:  ## check the dataset's official train/val/test split is site-disjoint (CPU) -> results/official_split.md
	$(PY) scripts/check_official_split.py --metadata $(METADATA)

check-empty-split:  ## do empty frames share a physical site with animals? (CPU, metadata only)
	$(PY) scripts/check_empty_split.py --coco $(METADATA)

skeleton:  ## walking skeleton: tiny end-to-end crops->embed->head to validate wiring
	rm -rf $(SKEL)
	$(PY) scripts/export_crops.py --metadata $(METADATA) --images-root $(IMAGES) --out-dir $(SKEL)/crops --limit 600
	$(PY) scripts/extract_embeddings.py --crops-dir $(SKEL)/crops --out-dir $(SKEL)/embeddings
	$(PY) scripts/train_head.py --embeddings-dir $(SKEL)/embeddings/dinov2_vitl14 --out $(SKEL)/regional.md
	@echo "walking skeleton OK: $(SKEL)/regional.md"

format:  ## auto-format the code
	ruff format .

check:  ## lint, format check, type-check, and test
	ruff check .
	ruff format --check .
	mypy
	pytest -q
