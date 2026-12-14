# Documentação — 03-aiops-preditivo-e-chatops

Terceiro projeto do módulo 06. A base de agentes vem do [projeto 01](../../01-fundamentos-e-iac-copilot/docs/00-START-HERE.md) e o vocabulário de observabilidade do [projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/03-troubleshooting-react-e-observabilidade.md). Aqui a IA **antecipa** incidentes (AIOps) e passa a operar pelo **chat** da empresa (ChatOps), com uma trava humana para o que é destrutivo.

> **Estado atual:** 2 labs (`lab05_aiops.py`, `lab06_chatops.py`), 2 agentes (AIOps e ChatOps), 4 tools. As três tools de AIOps são simuladas (regras por palavra-chave, sem modelo de ML); a trava de senha é real. O `lab06` é um app Streamlit. Sem testes automatizados.

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código e como rodar |
| [01-nl2promql-e-alerta-preditivo.md](./01-nl2promql-e-alerta-preditivo.md) | Linguagem natural → PromQL, alerta estático × preditivo, Prophet e Isolation Forest |
| [02-dashboards-dinamicos.md](./02-dashboards-dinamicos.md) | O dashboard gerado para o incidente, o JSON do Grafana e a tool que grava no disco |
| [03-chatops-com-streamlit.md](./03-chatops-com-streamlit.md) | ChatOps, o simulador de Slack em Streamlit e o ciclo de rerun |
| [04-rbac-e-human-in-the-loop-no-chat.md](./04-rbac-e-human-in-the-loop-no-chat.md) | Autonomia × anarquia: trava de senha, RBAC por identidade e workflow de aprovação |
| [05-glossario.md](./05-glossario.md) | Termos novos |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [01 / 01-crewai-agentes-tarefas-e-crews.md](../../01-fundamentos-e-iac-copilot/docs/01-crewai-agentes-tarefas-e-crews.md) | `Agent`, `Task`, `Crew`, `@tool` |
| [02 / 03-troubleshooting-react-e-observabilidade.md](../../02-kubernetes-gitops-e-troubleshooting/docs/03-troubleshooting-react-e-observabilidade.md) | Prometheus, métricas, traces, MTTR |
| [modulo02 / 03-text-to-cypher.md](../../../modulo02-integracao-apis-llms/06-rag-neo4j-students/docs/03-text-to-cypher.md) | Linguagem natural → linguagem de consulta (lá Cypher, aqui PromQL) |
| [modulo02 / 04-rbac.md](../../../modulo02-integracao-apis-llms/05-safeguard-prompt-injection/docs/04-rbac.md) | RBAC aplicado a um assistente com LLM |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| PromQL | **Nova** em código. Consulta gerada a partir de linguagem natural |
| Prophet / Isolation Forest | **Novos** (citados, simulados). Previsão e detecção de anomalia |
| Grafana | **Novo.** Destino do dashboard gerado (`incident_dashboard.json`) |
| Streamlit | **Novo.** Interface de chat em Python puro (`st.chat_input`, `st.session_state`) |
| ChatOps | **Novo.** Operação de infra pelo chat do time |
| Human-in-the-loop | **Novo** aqui; volta no [projeto 05](../../05-runbooks-guardrails-e-orquestracao/docs/02-guardrails-dry-run-e-hitl.md) |
| CrewAI, Groq | Já existiam (projeto 01) |

---

⬅️ Anterior: [05 · Glossário do projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/05-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
