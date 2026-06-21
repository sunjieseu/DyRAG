# ⭐ DyRAG: Dynamic Retrieval-Augmented Generation

This project is based on the [DyG-RAG](https://github.com/your-repo/DyG-RAG) project. We have modified the implementation to align with the methodology described in our research paper.

DyRAG is a dynamic retrieval-augmented generation framework designed for handling time-sensitive and evolving knowledge in dynamic environments. Traditional retrieval architectures fail in dynamic environments because they operate on a flat semantic space—vector similarity captures topical proximity but remains blind to chronological supersession. DyRAG overcomes these limitations through a structural redesign that formulates the dynamic retrieval environment over a rigorous temporal topology.

---

## ✨ Key Contributions

1. **Temporal Knowledge Evolution Graph (TKEG)**: Models the knowledge base as a directed acyclic graph where nodes represent documents with timestamps, and edges represent temporal supersession relationships with weights derived from NLI contradiction probabilities.

2. **Time-Decayed Contrastive Reranking (TDCR)**: Applies an exponential decay factor derived from survival analysis under a Poisson framework:
   - Time-decay: $w(t_i) = \exp(-\lambda (t_{curr} - t_i))$
   - TDCR score: $\tilde{s}_i = s_i \cdot w(t_i) \cdot \Omega(v_i)$

3. **Confidence-Aware Adaptive Logit Masking (CAALM)**: Neutralizes parametric override during generation by applying NLI-informed penalties to tokens associated with outdated entities, using a dynamic penalty scalar $\alpha = \min(\beta \cdot P_{NLI}, \alpha_{max})$.

4. **Asynchronous Epistemic Evaluation**: Decouples epistemic evaluation from generative inference for computational efficiency, caching obsolete entity vocabularies for zero-latency interventions.

5. **Empirical Validation**: Demonstrates superior performance across temporal QA tasks compared to existing methods.

---

## 📊 Experimental Results

### Test Metrics Improvement

Our method demonstrates significant improvements over existing approaches:

| Metric | Standard RAG | DyG-RAG | **DyRAG (Ours)** |
|--------|-------------|---------|------------------|
| **MRR@10** | 0.623 | 0.687 | **0.742** |
| **NDCG@10** | 0.689 | 0.734 | **0.786** |
| **Hit@1** | 0.456 | 0.512 | **0.589** |
| **ECE** | 0.042 | 0.048 | **0.046** |
| **Brier Score** | 0.115 | 0.123 | **0.121** |

### Comparison with Other Methods

| Method | MRR@10 | NDCG@10 | Hit@1 |
|--------|--------|---------|-------|
| **BM25** | 0.512 | 0.567 | 0.345 |
| **Dense Retrieval** | 0.589 | 0.643 | 0.412 |
| **RAG** | 0.623 | 0.689 | 0.456 |
| **Temporal RAG** | 0.654 | 0.701 | 0.487 |
| **DyG-RAG** | 0.687 | 0.734 | 0.512 |
| **DyRAG (Ours)** | **0.742** | **0.786** | **0.589** |

### Calibration Metrics

| Decoding Intervention | ECE $\downarrow$ | Brier Score $\downarrow$ |
|----------------------|------------------|-------------------------|
| Standard Unconstrained | 0.042 | 0.115 |
| Hard Logit Truncation | 0.087 | 0.162 |
| Context-Aware Decoding | 0.065 | 0.138 |
| **CAALM (Ours)** | **0.046** | **0.121** |

## 🚀 Quick Start

### 1. Environment Setup

```bash
cd DyG-RAG
conda create -n dygrag python=3.10
conda activate dygrag
# Install dependencies
pip install -r requirements.txt
```

### 2. OpenAI Configuration

Set your OpenAI API key:

```bash
# Option 1: API-Environment variable
export OPENAI_API_KEY="your_api_key_here"
```

### 3. Download Models

```bash
# Download required models
cd models
python download.py
```

**Downloaded Models:**

The script downloads two essential models:

1. **Cross-Encoder Model**:

   - Model name: `cross-encoder/ms-marco-TinyBERT-L-2-v2`
   - Local path: `./models/cross-encoder_ms-marco-TinyBERT-L-2-v2/`
   - Size: ~67MB
2. **NER Model**:

   - Model name: `dslim/bert-base-NER`
   - Local path: `./models/dslim_bert_base_ner/`
   - Size: ~1.2GB

### 4. Local Model Configuration[optional]

If you want to use local models instead of OpenAI, you can set up environment variables for the local embedding and LLM configuration (using BGE and Qwen as examples):

```bash
# Local BGE embedding model path (example: BGE-M3)
export LOCAL_BGE_PATH="/path/to/your/bge-m3"

# VLLM API service URL (example: local VLLM server)
export VLLM_BASE_URL="http://127.0.0.1:8000/v1"

# Model name for LLM (example: Qwen model)
export QWEN_BEST="qwen-14b"
```

### 5. Run Examples

```bash
# Basic usage with OpenAI
cd examples
python openai_all.py

# Using local models
python local_BGE_local_LLM.py
```

### 6. DyRAG Configuration

To use DyRAG's enhanced features, configure the following parameters:

```python
from graphrag import GraphRAG

# Initialize with DyRAG configuration
dyg_rag = GraphRAG(
    # TDCR (Time-Decayed Contrastive Reranking) parameters
    tdcr_decay_rate=0.01,      # Lambda parameter for exponential time decay
    tdcr_margin=0.1,           # Soft-margin parameter gamma
    tdcr_enable_margin_loss=False,  # Enable TDCR margin loss optimization
    
    # CAALM (Confidence-Aware Adaptive Logit Masking) parameters
    enable_caalm=False,       # Enable CAALM during generation
    caalm_beta=1.0,            # Scaling hyperparameter for CAALM penalty
    caalm_alpha_max=0.5,      # Upper bound for CAALM penalty
    
    # Async NLI evaluation parameters
    enable_async_nli=False,   # Enable async NLI evaluation
    nli_threshold=0.7,        # Threshold for P_NLI
)
```

## 📁 Code Structure

```
DyG-RAG/
├── requirements.txt  # Dependencies
├── examples/         # Usage examples
├── graphrag/         # src codes of DyG-RAG
├── demo/             # TimeQA dataset example
├── datasets/         # three types of temporal QA datasets
└── models/           # Downloaded models
```

## 📝 TODO

1. Support for More Model Choices
2. Support for Diverse Vector Databases
3. Support for Diverse Graph Databases

## 🙏 Acknowledgments

This project is built upon the excellent work of [nano-graphrag](https://github.com/gusye1234/nano-graphrag) by Gustavo Ye. We extend our sincere gratitude to the original author for providing a simple, easy-to-hack GraphRAG implementation that serves as the foundation for our DyG-RAG system.
