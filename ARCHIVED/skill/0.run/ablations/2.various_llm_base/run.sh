export LIBSUMO_AS_TRACI=1

hhmm=$(date +%H%M)
# for openai_model in claude-3-5-sonnet-latest # gemini-2.5-pro DeepSeek-V3-1226 gpt-4o claude-3-7-sonnet-20250219 DeepSeek-V3 gpt-4o-mini qwen3-0.6b qwen3-1.7b 
# do
#   export OPENAI_MODEL="${openai_model}"
#   bash run.sh ablations/2.various_llm_base mw_llm_eval ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
#   # bash run.sh ablations/2.various_llm_base mapdn_load_llm ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
#   bash run.sh ablations/2.various_llm_base sumo_lane_llm ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
# done


# export OPENAI_API_KEY=sk-CT2xD9JuXeoFWeny1dAaE8Ea485e45E5Ac5bF85700927388
# export OPENAI_BASE_URL=https://api.gpt.ge/v1

# for openai_model in gemini-2.5-pro # gemini-2.5-pro DeepSeek-V3-1226 deepseek-chat  
# do
#   export OPENAI_MODEL="${openai_model}"
#   # bash run.sh ablations/2.various_llm_base mw_llm_eval ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
#   bash run.sh ablations/2.various_llm_base mapdn_load_llm ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
#   # bash run.sh ablations/2.various_llm_base sumo_lane_llm ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
# done


# export OPENAI_API_KEY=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
# export OPENAI_BASE_URL=https://ai-proxy.chatwise.app/openrouter/api/v1

# for openai_model in meta-llama/llama-3.2-1b-instruct:free # deepseek/deepseek-chat-v3-0324:free # gemini-2.5-pro DeepSeek-V3-1226  meta-llama/llama-3.2-3b-instruct:free 
# do
#   export OPENAI_MODEL="${openai_model}"
#   bash run.sh ablations/2.various_llm_base mw_llm_eval ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
#   bash run.sh ablations/2.various_llm_base mapdn_load_llm ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
#   bash run.sh ablations/2.various_llm_base sumo_lane_llm ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
# done

export OPENAI_API_KEY=sk-fa1222f467234d2481473a661a52d7b7
export OPENAI_BASE_URL=http://ssh.itechs.space:61318/api

for openai_model in llama3.2:1b # deepseek/deepseek-chat-v3-0324:free # gemini-2.5-pro DeepSeek-V3-1226  meta-llama/llama-3.2-3b-instruct:free 
doPU
  export OPENAI_MODEL="${openai_model}"
  bash run.sh ablations/2.various_llm_base mw_llm_eval ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
  bash run.sh ablations/2.various_llm_base mapdn_load_llm ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
  bash run.sh ablations/2.various_llm_base sumo_lane_llm ++batch_run_group="${hhmm}-llm/${OPENAI_MODEL}"
done

curl https://api.day.app/Ya5CADvAuDWf5NR4E8ZGt5/LLMASC_LLM?level=timeSensitive


# some not available in aigcbest: llama-3.2-3b-instruct llama-3.2-1b-instruct gemini-2.5-pro DeepSeek-V3-1226
# try on vapi: gemini-2.5-pro


# too expensive!!! claude-sonnet-4-20250514