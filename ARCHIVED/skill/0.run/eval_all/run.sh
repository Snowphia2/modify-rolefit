export LIBSUMO_AS_TRACI=1

hhmm=$(date +%H%M)
group="eval_all"

# bash run.sh eval_all re_gamma ++batch_run_group=${hhmm}/${group}
bash run.sh eval_all re_mapdn ++batch_run_group=${hhmm}/${group}

# bash run.sh eval_all mw_eval ++batch_run_group=${hhmm}/${group}
# bash run.sh eval_all mw_llm_eval ++batch_run_group=${hhmm}/${group}

# bash run.sh eval_all mapdn_load ++batch_run_group=${hhmm}/${group}
# bash run.sh eval_all mapdn_load_llm ++batch_run_group=${hhmm}/${group}

# bash run.sh eval_all sumo_lane ++batch_run_group=${hhmm}/${group}
# bash run.sh eval_all sumo_lane_llm ++batch_run_group=${hhmm}/${group}

curl https://api.day.app/Ya5CADvAuDWf5NR4E8ZGt5/eval_all?level=timeSensitive