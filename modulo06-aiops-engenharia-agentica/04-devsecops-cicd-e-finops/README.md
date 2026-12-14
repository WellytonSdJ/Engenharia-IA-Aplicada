# 04 — DevSecOps, CI/CD e FinOps com IA

Quarto projeto do **Nexus**. Três aulas com o mesmo formato: um agente especialista recebe uma tool que **lê um arquivo real** (relatório, workflow, inventário) e transforma dados crus em decisão.

| Lab | Agente | Entrada | Saída |
| --- | --- | --- | --- |
| `lab07_devsecops.py` | Analista de DevSecOps | `data/trivy.json` (scan da imagem `python:3.11-slim`) | Triagem com foco no backdoor do XZ Utils (CVE-2024-3094) |
| `lab08_cicd.py` | Engenheiro de CI/CD | `data/workflow_lento.yaml` (GitHub Actions sem cache) | YAML otimizado com cache e estimativa de ganho |
| `lab09_finops.py` | Consultor de FinOps | `data/inventario_cloud.json` (volume órfão, IP solto, instância ociosa) | Plano de corte com economia estimada |

## Como rodar

Requer Python 3.10–3.13 e chave da Groq.

```bash
python -m venv venv && source venv/bin/activate     # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                                 # GROQ_API_KEY

python labs/lab07_devsecops.py
python labs/lab08_cicd.py
python labs/lab09_finops.py
```

## Estrutura

```text
04-devsecops-cicd-e-finops/
├── core/                       # LLM central e fábrica de agentes
├── labs/
│   ├── lab07_devsecops.py      # tool analyze_trivy_report definida no próprio lab
│   ├── lab08_cicd.py           # tool analyze_workflow_yaml
│   └── lab09_finops.py         # tool analyze_cloud_costs
├── tools/
│   └── governance_tools.py     # versões "mock" das mesmas tools (respostas fixas), não usadas pelos labs
└── data/
    ├── trivy.json              # relatório de vulnerabilidades
    ├── workflow_lento.yaml     # pipeline sem cache
    ├── workflow_rapido.yaml    # pipeline com cache (referência)
    └── inventario_cloud.json   # inventário de recursos AWS
```

Documentação de estudo em [`docs/`](./docs/README.md).
