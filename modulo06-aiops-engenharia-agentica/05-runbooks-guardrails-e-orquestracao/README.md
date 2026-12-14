# 05 — Runbooks, guardrails e orquestração hierárquica

Quinto projeto do **Nexus**, o fechamento do ciclo de agentes:

- **RAG de runbooks** (`lab10`): o banco está com conexões saturadas; o agente consulta o runbook oficial, propõe a remediação e rascunha o post-mortem.
- **Guardrails** (`lab11`): o agente gera a correção de um Deployment, mas só pode submetê-la por uma tool que faz *dry-run* e **pergunta no terminal** se você aprova.
- **Projeto final** (`lab12`): um incidente em três frentes (checkout fora do ar, backdoor e pico de custo). O **Nexus Manager** coordena SRE, Segurança e FinOps num processo **hierárquico** e entrega um relatório executivo.

```text
lab10: SRE ─► consult_runbook("db") ─► data/runbook_db.md ─► remediação + post-mortem
lab11: Safety SRE ─► executar_fix_k8s_com_seguranca(manifesto) ─► dry-run ─► input("sim/nao") ─► 🚀 / 🛑
lab12: Nexus Manager ─delega─► SRE · Segurança · FinOps ─► relatório executivo
```

## Como rodar

Requer Python 3.10–3.13 e chave da Groq. O `lab11` é interativo: rode num terminal de verdade.

```bash
python -m venv venv && source venv/bin/activate     # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                                 # GROQ_API_KEY

python labs/lab10_remediation.py
python labs/lab11_guardrails.py                      # responda "sim" ou "nao" quando pedir
python labs/lab12_projeto_final.py
```

## Estrutura

```text
05-runbooks-guardrails-e-orquestracao/
├── core/                         # LLM central e fábrica de agentes (com o Nexus Manager)
├── labs/
│   ├── lab10_remediation.py      # tool consult_runbook (RAG por nome de serviço)
│   ├── lab11_guardrails.py       # tool executar_fix_k8s_com_seguranca (dry-run + aprovação)
│   └── lab12_projeto_final.py    # Process.hierarchical com manager_agent
└── data/
    └── runbook_db.md             # runbook de saturação de conexões do PostgreSQL
```

Documentação de estudo em [`docs/`](./docs/README.md).
