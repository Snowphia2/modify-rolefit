hhmm=$(date +%H%M)
group="ablation_env"

bash run.sh ablations/3.various_env_settings mw_llm_eval ++batch_run_group=${hhmm}/${group}

curl https://api.day.app/Ya5CADvAuDWf5NR4E8ZGt5/LLMASC_RL?level=timeSensitive