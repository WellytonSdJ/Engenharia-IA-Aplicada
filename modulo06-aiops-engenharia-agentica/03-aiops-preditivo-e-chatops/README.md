# 03 — AIOps preditivo e ChatOps

Terceiro projeto do **Nexus**. Duas aulas que levam a IA para perto do time de operação:

- **AIOps preditivo** (`lab05`): o agente traduz uma pergunta em PromQL, prevê que o disco vai encher em 4 horas e gera o JSON de um dashboard do Grafana para o incidente.
- **ChatOps** (`lab06`): um simulador de Slack em **Streamlit** onde você conversa com o `@nexus-bot`; ações destrutivas são bloqueadas até alguém fornecer a senha do gestor (*human-in-the-loop*).

```text
lab05: Agente AIOps ─► nl_to_promql ─► predictive_disk_alert ─► generate_grafana_dashboard ─► incident_dashboard.json
lab06: chat (Streamlit) ─► Agente ChatOps ─► execute_terraform(command, manager_password) ─► ✅ / 🛑
```

## Como rodar

Requer Python 3.10–3.13 e chave da Groq.

```bash
python -m venv venv && source venv/bin/activate     # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                                 # GROQ_API_KEY

python labs/lab05_aiops.py                           # PromQL + alerta preditivo + dashboard
python -m streamlit run labs/lab06_chatops.py        # http://localhost:8501
```

No chat, compare `@nexus-bot liste os buckets` com `@nexus-bot destrua o banco de dados`. A senha de aprovação do lab é `GESTOR-APROVA`.

Opcional, para importar o dashboard gerado: `docker run -d -p 3000:3000 --name meu-grafana grafana/grafana`.

## Estrutura

```text
03-aiops-preditivo-e-chatops/
├── core/                       # LLM central e fábrica de agentes
├── tools/
│   ├── aiops_tools.py          # nl_to_promql, predictive_disk_alert, generate_grafana_dashboard (simulados)
│   └── chatops_tools.py        # execute_terraform com trava de senha
├── labs/
│   ├── lab05_aiops.py
│   └── lab06_chatops.py        # app Streamlit
└── incident_dashboard.json     # exemplo de saída do lab05
```

Documentação de estudo em [`docs/`](./docs/README.md).
