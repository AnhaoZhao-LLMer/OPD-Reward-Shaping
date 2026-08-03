from vllm import LLM, SamplingParams


model_path = "/data/anhao/OPD-Reward-Shaping/models/Qwen3-4B"

llm = LLM(
    model=model_path,
    trust_remote_code=True,
)

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=32,
)

outputs = llm.generate(["Solve 1+1. Answer briefly."], sampling_params)

print(outputs[0].outputs[0].text)
