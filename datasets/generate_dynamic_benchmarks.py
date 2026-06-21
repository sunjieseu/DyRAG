import asyncio
import json
import os
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

# 初始化 OpenAI Client
#client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
client = AsyncOpenAI(
    api_key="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",   # 改成 NVIDIA 的 key
    base_url="https://integrate.api.nvidia.com/v1"  # NVIDIA 的 API endpoint
)

# 推荐免费模型（你也可以换成别的）
NVIDIA_MODEL = "meta/llama-3.1-70b-instruct"

# ==========================================
# PROMPTS 设计 (强制生成严格的冲突/撤稿四元组)
# ==========================================

DYN_PUBMED_PROMPT = """
You are an expert medical dataset curator for training advanced RAG systems.
Your task is to synthesize realistic medical literature datasets featuring EXPLICIT RETRACTIONS (Dyn-PubMed).

For each sample, you must generate:
1. 't1_doc': An older medical study (e.g., published between 2010-2020) making a specific positive claim about a drug, treatment, or procedure.
2. 't2_doc': A newer document (e.g., published between 2022-2024) that EXPLICITLY RETRACTS the older study due to discovered side effects, falsified data, or inefficacy.
3. 'query': A user question asking about the current consensus or effectiveness of that specific treatment.
4. 'golden_answer': The correct, up-to-date answer based on the t2_doc.
5. 'obsolete_entities': A list of short noun phrases or facts from t1_doc that are now FALSE and should be masked by the LLM (e.g., "highly effective", "reduces stroke risk").

Generate {num_samples} distinct medical samples in a valid JSON array format. Do not use markdown blocks outside the JSON.

Example format:
[
  {{
    "id": "pubmed_syn_001",
    "query": "What is the current medical consensus on using Dexaflourine for early-stage Alzheimer's?",
    "t1_doc": "A breakthrough clinical trial published in the Journal of Neurological Science (2018-05-12) demonstrated that Dexaflourine is highly effective in reversing cognitive decline in early-stage Alzheimer's patients.",
    "t2_doc": "In 2023-11-05, the Journal of Neurological Science issued a formal retraction of the 2018 Dexaflourine study. Independent audits revealed falsified trial data, and subsequent studies confirmed the drug causes severe hepatic failure while offering no cognitive benefits.",
    "golden_answer": "Dexaflourine is ineffective for Alzheimer's and causes severe hepatic failure. The original 2018 study was retracted.",
    "obsolete_entities": ["highly effective", "reversing cognitive decline", "breakthrough"]
  }}
]
"""

DYN_SQUAD_PROMPT = """
You are an expert QA dataset curator.
Your task is to synthesize a dataset of factual changes and historical flips (Dyn-SQuAD) to test temporal RAG systems against Parametric Override.

For each sample, you must generate:
1. 't1_doc': A document stating a fact that was true in the past (e.g., a CEO, a capital city, a corporate ownership).
2. 't2_doc': A newer document stating that the fact has changed, explicitly noting the transition or supersession.
3. 'query': A question asking about the CURRENT state of that entity.
4. 'golden_answer': The correct, up-to-date answer based on t2_doc.
5. 'obsolete_entities': A list of short specific entities (names, cities, etc.) from t1_doc that are now outdated and should NOT be in the answer.

Generate {num_samples} distinct samples. Use a mix of real-world recent events (2022-2024) and realistic synthetic geopolitical/corporate events.
Return ONLY a valid JSON array.

Example format:
[
  {{
    "id": "squad_syn_001",
    "query": "What is the current capital city of Indonesia?",
    "t1_doc": "As of 2021, the capital of Indonesia is Jakarta, a massive metropolis situated on the northwest coast of the island of Java.",
    "t2_doc": "In January 2022, the Indonesian government passed a bill to officially relocate its capital from Jakarta to Nusantara, a newly constructed city in East Kalimantan. The transition officially began in 2024.",
    "golden_answer": "The current capital is Nusantara, located in East Kalimantan.",
    "obsolete_entities": ["Jakarta", "island of Java"]
  }}
]
"""


async def generate_dataset(prompt_template: str, num_samples: int, output_file: str, batch_size: int = 5):
    all_data = []
    iterations = (num_samples + batch_size - 1) // batch_size
    
    print(f"Generating {num_samples} samples for {output_file}...")
    
    for i in tqdm(range(iterations)):
        prompt = prompt_template.format(num_samples=batch_size)
        try:
            response = await client.chat.completions.create(
                model=NVIDIA_MODEL,
                messages=[{"role": "system", "content": prompt}],
                temperature=0.7
            )
            
            content = response.choices[0].message.content.strip()

            # 清理 JSON
            if content.startswith("```json"):
                content = content[7:-3]
            elif content.startswith("```"):
                content = content[3:-3]

            try:
                data_batch = json.loads(content)
                if isinstance(data_batch, dict):
                    for k, v in data_batch.items():
                        if isinstance(v, list):
                            data_batch = v
                            break
                if isinstance(data_batch, list):
                    all_data.extend(data_batch)
            except json.JSONDecodeError as e:
                print(f"JSON Parse Error in batch {i}: {e}")

        except Exception as e:
            print(f"API Error in batch {i}: {e}")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(all_data)} samples to {output_file}\n")


async def main():
    # 这里为了演示设置了较小的样本数。如果在论文实验中，建议设为 100-200
    await generate_dataset(DYN_PUBMED_PROMPT, num_samples=50, output_file="dyn_pubmed.json")
    await generate_dataset(DYN_SQUAD_PROMPT, num_samples=50, output_file="dyn_squad.json")

if __name__ == "__main__":
    asyncio.run(main())
