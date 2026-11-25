hhmm=$(date +%H%M)
group="ablation_rl"

bash run.sh ablations/1.various_rl_base mapdn_load_llm ++batch_run_group=${hhmm}/${group}
export LIBSUMO_AS_TRACI=1
bash run.sh ablations/1.various_rl_base sumo_lane_llm ++batch_run_group=${hhmm}/${group}
bash run.sh ablations/1.various_rl_base mw_llm_eval ++batch_run_group=${hhmm}/${group}

curl https://api.day.app/Ya5CADvAuDWf5NR4E8ZGt5/LLMASC_RL?level=timeSensitive