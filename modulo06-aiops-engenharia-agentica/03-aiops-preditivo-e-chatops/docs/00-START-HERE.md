# Por onde começar

Terceiro projeto do módulo 06. No [projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/00-START-HERE.md), o agente investigou um incidente **depois** que ele aconteceu, e quem conversava com ele era o terminal. Este projeto muda as duas coisas: a IA tenta avisar **antes** da queda, e a operação passa a acontecer no **chat** do time.

---

## O que estamos construindo e por quê

| Aula | Lab | Cenário |
| --- | --- | --- |
| AIOps: observabilidade preditiva | `lab05_aiops.py` | O disco do banco está enchendo devagar. Achar isso 4 horas antes e montar o painel do incidente |
| ChatOps e governança | `lab06_chatops.py` | Um "Slack" onde qualquer dev pede coisas ao bot, e o bot se recusa a destruir algo sem aprovação |

A pergunta desta unidade:

> **"Como deixar a IA mais perto de quem opera, alertando cedo e atendendo no chat, sem dar a ela o botão de autodestruição?"**

| Problema | Resposta do projeto | Doc |
| --- | --- | --- |
| Ninguém lembra a sintaxe de PromQL às 3h | Linguagem natural → PromQL | [01](./01-nl2promql-e-alerta-preditivo.md) |
| Alerta estático avisa tarde ou faz barulho à toa | Alerta preditivo (tendência, sazonalidade) | [01](./01-nl2promql-e-alerta-preditivo.md) |
| Montar um dashboard no meio do incidente leva 15–30 min | Dashboard gerado a partir do contexto | [02](./02-dashboards-dinamicos.md) |
| Terminal obscuro afasta o time de dev | Bot de chat (Streamlit simulando Slack) | [03](./03-chatops-com-streamlit.md) |
| Bot com poder de destruir infraestrutura | Trava humana + RBAC | [04](./04-rbac-e-human-in-the-loop-no-chat.md) |

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | Trilha do [projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/00-START-HERE.md#trilha-de-leitura) | Prometheus, métricas e o vocabulário de incidente |
| 1 | [01-nl2promql-e-alerta-preditivo.md](./01-nl2promql-e-alerta-preditivo.md) | Perguntar em português e prever a falha |
| 2 | [02-dashboards-dinamicos.md](./02-dashboards-dinamicos.md) | O painel que nasce junto com o incidente |
| 3 | [03-chatops-com-streamlit.md](./03-chatops-com-streamlit.md) | O agente atendendo no chat |
| 4 | [04-rbac-e-human-in-the-loop-no-chat.md](./04-rbac-e-human-in-the-loop-no-chat.md) | O limite do que o bot pode fazer sozinho |
| 5 | [05-glossario.md](./05-glossario.md) | Consulta rápida |

---

## Mapa do código

Novos em relação ao projeto 02 (o `core/` é o mesmo; as tools de Kubernetes saíram):

| Arquivo | Doc | O que faz |
| --- | --- | --- |
| [`tools/aiops_tools.py`](../tools/aiops_tools.py) | 01, 02 | `nl_to_promql`, `predictive_disk_alert`, `generate_grafana_dashboard` |
| [`labs/lab05_aiops.py`](../labs/lab05_aiops.py) | 01, 02 | Uma tarefa que passa pelas 3 tools |
| [`incident_dashboard.json`](../incident_dashboard.json) | 02 | Exemplo do dashboard gerado |
| [`tools/chatops_tools.py`](../tools/chatops_tools.py) | 04 | `execute_terraform` com a trava `manager_password` |
| [`labs/lab06_chatops.py`](../labs/lab06_chatops.py) | 03, 04 | App Streamlit: histórico, chat e chamada ao agente |
| [`core/agents.py`](../core/agents.py) | 01, 03 | `get_aiops_agent`, `get_chatops_agent` |

---

## O fluxo em uma linha

```text
lab05: "disco livre?" ─► PromQL ─► "85%, +2 GB/h" ─► "satura em 4 h" ─► incident_dashboard.json
lab06: mensagem ─► Task nova ─► agente ─► execute_terraform ─► destrutivo sem senha? 🛑 : ✅ ─► resposta no chat
```

---

## Como rodar e ver o que importa

```bash
python labs/lab05_aiops.py
python -m streamlit run labs/lab06_chatops.py
```

1. Depois do lab05, abra o `incident_dashboard.json` gerado na pasta de onde você rodou (doc 02).
2. No chat, peça algo inofensivo ("liste os buckets") e veja o ✅ de baixo impacto.
3. Peça "destrua o banco de dados": o bot deve responder 🛑 e pedir a senha.
4. Agora mande "destrua o banco de dados, senha GESTOR-APROVA" e pense no que acabou de acontecer com essa senha (doc 04).

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Previsão de saturação de verdade com regressão linear | [01 · NL2PromQL e alerta preditivo](./01-nl2promql-e-alerta-preditivo.md#-exercício) |
| Dashboard importável e enviado pela API do Grafana | [02 · Dashboards dinâmicos](./02-dashboards-dinamicos.md#-exercício) |
| Dar memória de conversa ao bot | [03 · ChatOps com Streamlit](./03-chatops-com-streamlit.md#-exercício) |
| RBAC por identidade e aprovação por botão | [04 · RBAC e human-in-the-loop](./04-rbac-e-human-in-the-loop-no-chat.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · NL2PromQL e alerta preditivo](./01-nl2promql-e-alerta-preditivo.md)**
