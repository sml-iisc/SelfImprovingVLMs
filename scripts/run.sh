#!/usr/bin/env bash
# Train one configuration, then run the full evaluation of its final checkpoint against the base model.
#   scripts/run.sh configs/reinforce_base.yaml [extra sivlm.train flags, e.g. --steps 50]
# Environment: COCO_DIR (default data/coco), OUTPUT_DIR (default runs).
set -euo pipefail

config="${1:?usage: scripts/run.sh CONFIG.yaml [train flags]}"
shift
OUTPUT_DIR="${OUTPUT_DIR:-runs}"
export OUTPUT_DIR
name="$(python - "$config" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["name"])
PY
)"
run_dir="${OUTPUT_DIR}/${name}"

python -m sivlm.train --config "$config" "$@"

# the last saved checkpoint of the run
last="${run_dir}/lora_step$(ls "${run_dir}" | sed -n 's/^lora_step//p' | sort -n | tail -n 1)"
eval_dir="${run_dir}/eval"
mkdir -p "$eval_dir"
python -m sivlm.evaluate --lora base "$last" --n 500 --out "${eval_dir}/chair_all.json"
python -m sivlm.matched_chair --inputs "${eval_dir}/chair_all.json" --words 15 20 25 --out "${eval_dir}/chair_matched.json"
python -m sivlm.matched_siglip --inputs "${eval_dir}/chair_all.json" --words 15 20 25 --out "${eval_dir}/siglip_matched.json"
python -m sivlm.tables --chair "${eval_dir}/chair_matched.json" --siglip "${eval_dir}/siglip_matched.json" \
    --out "${eval_dir}/matched_table.md"
echo "done: ${eval_dir}"
