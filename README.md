# CtrlShift: Steering Language Models for Dense Quotation Retrieval with Dynamic Prompt
This is the implementation of CtrlShift in the IJCNLP-AACL'25 paper
****
![poster.png](./figure/main.svg)

Quotation recommendation is an inherently asymmetric retrieval task, where the intended meaning of a quote often diverges from surface expressions, creating significant semantic shifts. Combined with minimal lexical overlap, this poses a core challenge for classic dense retrievers, which struggle to capture non-literal and rhetorical alignments. To bridge this semantic gap, we propose introducing controllable signals to guide the model’s attention toward abstract, context-relevant concepts. We propose CtrlShift, a framework that leverages a Variational Autoencoder (VAE) to capture latent associations between context and quotation, which is used to derive context-aware control signals to modulate semantic focus and support bidirectional alignment and rhetorical intent modeling. Experiments show that our method consistently outperforms baselines on the quotation recommendation task and can be effectively transfered to the general purposed benchmark. Further, CtrlShift integrates seamlessly with general-purpose generative models without additional fine-tuning, and provides satisfactory interpretability by generating textual explaination to uncover the model’s focus on abstract, citation-aligned semantics.


# Get Started

## Project Structure
```
├── src/                # Core Source Code
│   ├── models_main.py  # Primary model architecture
│   ├── models_proj.py  # VAE layer implementations
│   ├── models_embs.py  # Embedding Models
│   ├── data.py         # Data loader & preprocessing
│   ├── config.py       # Hyperparameters & path configs
│   └── utils.py        # Logging & metric utilities
├── train.py            # Main training entry point
├── eval.py             # Model validation & evaluation
├── demo.py             # Functional demonstration script
├── cluster.ipynb       # Jupyter Notebook for cluster analysis
├── interpreter.ipynb   # Notebook for model interpretability
├── requirements.txt    # Python dependency list
├── Dockerfile          # Configuration for containerization
├── conf/               # External YAML/JSON configuration files
└── data/quoter/        # Data storage directory
```

## Env
```bash
# CUDA 12.1
conda install pytorch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 pytorch-cuda=12.1 -c pytorch -c nvidia
conda install transformers lightning rich tqdm pydantic tensorboard
pip install -r requirements.txt
```

We also released Dockerfile and VS Code devcontainer configuration for easy setup and development.

## Dataset

| Dataset          | Link                                         |
| ---------------- | -------------------------------------------- |
| Quoter           | https://github.com/thunlp/QuoteR             |
| MS MACRO Passage | https://microsoft.github.io/msmarco/Datasets |


- Clone the **quoter** repository to the following directory: `./ctrlshift/data/quoter/raw`.
- Clone the **MSMACRO** repository to the following directory: `./CtrlShift/data/msmacro`.

# Training And Eval

``` bash
python trian.py --config conf/qwen3-0.6b/baseline.yml
```

# Cluster result
- **Cluster Analysis**: The detailed clustering results can be found in cluster_ctrlshift.xlsx and cluster_raw.xlsx.

# Acknowledgments
We sincerely appreciate the following works for CtrlShift:

Our implementation is built upon the [Pytorch Lightning](https://lightning.ai/docs/pytorch/stable/) framework.

