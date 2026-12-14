# 01 — Fundamentos de agentes para DevOps e IaC Copilot

Primeiro projeto do **Nexus**, uma plataforma de operações em que agentes de IA (CrewAI + Llama na Groq) projetam, auditam e operam infraestrutura. Aqui nascem as peças que todo o módulo reutiliza: o **LLM central**, a **fábrica de agentes** e as primeiras **tools**. Os dois labs fazem a IA projetar um bucket S3 conforme as normas da empresa e depois gerar o `main.tf` e auditá-lo com Checkov e regras de governança.

```text
lab01: Arquiteto ─► check_compliance_rules (normas) ─► plano do bucket
lab02: Arquiteto ─► write_file ─► main.tf ─► Auditor ─► run_checkov_scan + validate_opa_policies ─► relatório
```

## Como rodar

Requer **Python 3.10 a 3.13** e uma chave da **Groq**.

```bash
python -m venv venv
source venv/bin/activate              # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                  # e preencha GROQ_API_KEY

python labs/lab01_foundation.py       # design do bucket com normas
python labs/lab02_iac_copilot.py      # gera main.tf e audita (Checkov + OPA simulado)
```

## Estrutura

```text
01-fundamentos-e-iac-copilot/
├── core/
│   ├── llm_config.py      # nexus_llm: Llama 3.1 8B na Groq, temperature 0.2
│   └── agents.py          # fábrica de agentes (get_architect, get_auditor, ...)
├── tools/
│   ├── policy_rag.py      # check_compliance_rules: "RAG" de normas (resposta fixa)
│   ├── file_writer.py     # write_file: grava o código gerado no disco
│   └── security_scan.py   # run_checkov_scan (Checkov real) + validate_opa_policies (simulado)
├── labs/
│   ├── lab01_foundation.py
│   └── lab02_iac_copilot.py
└── main.tf                # exemplo de saída do lab02
```

Documentação de estudo em [`docs/`](./docs/README.md).

