#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON_BIN:-python}"
data_root="${DATA_ROOT:-/data/user/dataset/timematch_data}"
source_root="${SOURCE_ROOT:-outputs/timematch_historical_rerun_seed1/source}"
experiment="${EXPERIMENT:-timematch_structured_phenology_selectors_seed1}"
out="outputs/$experiment"
logs="logs/$experiment"
read -r -a gpus <<< "${GPUS:-0 1 2 3}"
mkdir -p "$logs"
exec >> "$logs/launcher.log" 2>&1

[[ ${#gpus[@]} == 4 && -d "$data_root" ]] || { echo 'Expected four GPU IDs and the TimeMatch dataset'; exit 1; }
declare -A used=()
for gpu in "${gpus[@]}"; do
    [[ "$gpu" =~ ^[0-9]+$ && -z "${used[$gpu]:-}" ]] || { echo 'Expected four distinct numeric GPU IDs'; exit 1; }
    used[$gpu]=1
done
if [[ -e "$out" && "${RESUME:-0}" != 1 ]]; then
    echo "Existing experiment: $out. Set RESUME=1 to reuse completed artifacts."
    exit 1
fi

names=(AT1 FR1 FR2 DK1)
tiles=(33UVP 30TXT 31TCJ 32VNH)
domains=(austria/33UVP/2017 france/30TXT/2017 france/31TCJ/2017 denmark/32VNH/2017)
for tile in "${tiles[@]}"; do
    for artifact in fold_0/model.pt train_config.json closed_set_protocol.json; do
        path="$source_root/closedset_source_${tile}_seed1/$artifact"
        [[ -s "$path" ]] || { echo "Missing Original Source artifact: $path"; exit 1; }
    done
done

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_selector() {
    local arm="$1" name="$2" domain="$3" source="$4" calendar="$5"
    local leaf="$out/$arm/$name" log="$logs/${name}_${arm}"
    local test="$out/$arm/$name/fold_0/test_${domain//\//_}.json"
    local options=()
    if [[ "$arm" != network_combination ]]; then options+=(--structured_pelt); fi
    if [[ "$arm" != network_pelt_inshape ]]; then options+=(--segment_combinations --combination_guarded); fi
    if [[ -s "$leaf/fold_0/model.pt" && -s "$test" ]]; then
        echo "FINETUNE_REUSE|domain=$name|arm=$arm"
    else
        if [[ -e "$leaf" ]]; then
            echo "Incomplete Source output: $leaf"
            return 1
        fi
        echo "FINETUNE_START|domain=$name|arm=$arm|gpu=$CUDA_VISIBLE_DEVICES"
        "$python_bin" -u train_segment_timematch.py --stage finetune --variant inshape \
            --source "$domain" --target "$domain" --weights "$source" --closed_set true \
            --data_root "$data_root" --output_dir "$leaf" --epochs 20 --seed 1 \
            --pelt_penalty .8 --pelt_min_size 3 --pelt_penalty_mode absolute --progress_bar off \
            --structured_calendar "$calendar" "${options[@]}" > "${log}_finetune.log" 2>&1
    fi
    "$python_bin" -u -m analysis.phenology_finetune_report --experiment-root "$out/$arm" \
        --domain "$name" --data-root "$data_root" > "${log}_plots.log" 2>&1
    echo "FINETUNE_COMPLETE|domain=$name|arm=$arm|plots=$out/$arm/visualization/$name"
}

run_domain() {
    local i="$1" name="${names[$1]}" domain="${domains[$1]}"
    local source="$source_root/closedset_source_${tiles[$1]}_seed1"
    local detector="$out/detector/$name"
    local calendar="$out/detector/$name/calendar.json"
    export CUDA_VISIBLE_DEVICES="${gpus[$i]}"
    if [[ ! -s "$detector/calendar_model.json" || ! -s "$detector/ndvi_e10.pt" || ! -s "$detector/pc1.npz" ]]; then
        echo "DETECTOR_START|domain=$name|epochs=10|gpu=$CUDA_VISIBLE_DEVICES"
        "$python_bin" -u -m analysis.structured_phenology_experiment --domain "$name" \
            --data-root "$data_root" --original-source "$source" --output "$detector" \
            --device cuda --teacher-rule quality_ranked --calendar-model-only > "$logs/${name}_detector.log" 2>&1
    fi
    if [[ ! -s "$calendar" || ! -s "$detector/network_by_class.csv" ]]; then
        "$python_bin" -u -m analysis.structured_phenology_finetune calendar --domain "$name" \
            --data-root "$data_root" --original-source "$source" --detector "$detector" \
            --jobs "${CALENDAR_JOBS:-4}" --output "$calendar" > "$logs/${name}_calendar.log" 2>&1
    fi
    run_selector network_pelt_inshape "$name" "$domain" "$source" "$calendar"
    run_selector network_pelt_combination "$name" "$domain" "$source" "$calendar"
    if [[ "$name" == AT1 ]]; then
        run_selector network_combination "$name" "$domain" "$source" "$calendar"
    fi
}

pids=()
for i in "${!names[@]}"; do run_domain "$i" & pids+=("$!"); done
status=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
        echo "EXPERIMENT_FAILED|domain=${names[$i]}|logs=$logs"
        status=1
    fi
done
(( status == 0 )) || exit "$status"
"$python_bin" -u -m analysis.structured_phenology_finetune summary --root "$out"
echo "COMPLETE|tasks=9|summary=$out/summary.csv|by_class=$out/by_class.csv"
