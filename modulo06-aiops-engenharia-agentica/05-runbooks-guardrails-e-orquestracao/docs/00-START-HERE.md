# Por onde começar

Quinto projeto do módulo 06. Até aqui você viu agentes que diagnosticam ([02](../../02-kubernetes-gitops-e-troubleshooting/docs/00-START-HERE.md)), alertam e atendem no chat ([03](../../03-aiops-preditivo-e-chatops/docs/00-START-HERE.md)) e analisam riscos e custos ([04](../../04-devsecops-cicd-e-finops/docs/00-START-HERE.md)). Cada um trabalhava sozinho, sem conhecimento da empresa e com travas simples. Este projeto fecha essas três lacunas.

---

## O que estamos construindo e por quê

| Aula | Lab | Lacuna que fecha |
| --- | --- | --- |
| RAG de runbooks | `lab10_remediation.py` | O agente **sabe** como a empresa resolve aquele problema |
| Guardrails e governança | `lab11_guardrails.py` | O agente **não aplica** nada sem dry-run e aprovação humana |
| Projeto final | `lab12_projeto_final.py` | Os especialistas trabalham **juntos**, coordenados por um gerente |

A pergunta desta unidade:

> **"Como sair de agentes que ajudam para um sistema que opera, sem perder o controle?"**

### O circuito de remediação

A aula desenha o fluxo ideal, juntando peças de todos os projetos:

```text
1. alerta dispara                  (projeto 03: alerta preditivo)
2. IA diagnostica pelos logs       (projeto 02: ReAct)
3. IA consulta o runbook (RAG)     ← doc 01
4. IA propõe o fix no chat         (projeto 03: ChatOps)
5. humano aprova, IA executa       ← doc 02
   ... e um gerente coordena tudo  ← doc 03
```

| Problema | Resposta do projeto | Doc |
| --- | --- | --- |
| Documentação que ninguém lê no meio do incidente | Runbook consultado pelo agente | [01](./01-rag-de-runbooks-e-post-mortem.md) |
| Reconstruir o que aconteceu às 3h | Post-mortem rascunhado pela IA | [01](./01-rag-de-runbooks-e-post-mortem.md) |
| IA que alucina comando destrutivo | Dry-run + aprovação humana na tool | [02](./02-guardrails-dry-run-e-hitl.md) |
| Incidente que cruza segurança, SRE e custo | Manager hierárquico que delega | [03](./03-orquestracao-hierarquica.md) |

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | Trilha do [projeto 04](../../04-devsecops-cicd-e-finops/docs/00-START-HERE.md#trilha-de-leitura) e [HITL do projeto 03](../../03-aiops-preditivo-e-chatops/docs/04-rbac-e-human-in-the-loop-no-chat.md) | Os especialistas e a primeira trava humana |
| 1 | [01-rag-de-runbooks-e-post-mortem.md](./01-rag-de-runbooks-e-post-mortem.md) | Conhecimento da empresa na mão do agente |
| 2 | [02-guardrails-dry-run-e-hitl.md](./02-guardrails-dry-run-e-hitl.md) | O freio antes da ação |
| 3 | [03-orquestracao-hierarquica.md](./03-orquestracao-hierarquica.md) | A equipe com um gerente |
| 4 | [04-glossario.md](./04-glossario.md) | Consulta rápida |

---

## Mapa do código

Novos em relação ao projeto 04 (o `core/` é o mesmo; a pasta `tools/` saiu, porque as tools deste projeto vivem dentro dos labs):

| Arquivo | Doc | O que faz |
| --- | --- | --- |
| [`labs/lab10_remediation.py`](../labs/lab10_remediation.py) | 01 | Tool `consult_runbook(service_name)` + tarefa de remediação e post-mortem |
| [`data/runbook_db.md`](../data/runbook_db.md) | 01 | Runbook de saturação de conexões do PostgreSQL |
| [`labs/lab11_guardrails.py`](../labs/lab11_guardrails.py) | 02 | Tool `executar_fix_k8s_com_seguranca` com dry-run e `input()` |
| [`labs/lab12_projeto_final.py`](../labs/lab12_projeto_final.py) | 03 | Crew hierárquica: manager + 3 especialistas |
| [`core/agents.py`](../core/agents.py) | 01–03 | `get_sre_knowledge_agent`, `get_safety_sre_agent`, `get_nexus_manager_agent` |

---

## O fluxo em uma linha

```text
lab10: alerta ─► consult_runbook("db") ─► comando do runbook ─► post-mortem
lab11: manifesto ─► tool: dry-run ─► "aprova?" ─► sim: 🚀 / não: 🛑
lab12: missão ─► Manager ─► (SRE, Segurança, FinOps) ─► relatório executivo + ROI
```

---

## Como rodar e ver o que importa

```bash
python labs/lab10_remediation.py
python labs/lab11_guardrails.py
python labs/lab12_projeto_final.py
```

1. No lab10, abra o `data/runbook_db.md` e compare com o "comando exato" que o agente apresentou (doc 01: o runbook termina antes do comando).
2. No lab11, responda **nao** primeiro: o agente recebe 🛑 e precisa lidar com a recusa. Depois rode de novo e responda **sim**.
3. No lab12, siga no log as delegações do manager ("Delegate work to coworker") e veja quem respondeu o quê.

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Completar o runbook e proteger a tool contra path traversal | [01 · RAG de runbooks](./01-rag-de-runbooks-e-post-mortem.md#-exercício) |
| Dry-run real e log de auditoria | [02 · Guardrails](./02-guardrails-dry-run-e-hitl.md#-exercício) |
| Dar ferramentas aos especialistas do projeto final | [03 · Orquestração hierárquica](./03-orquestracao-hierarquica.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · RAG de runbooks e post-mortem](./01-rag-de-runbooks-e-post-mortem.md)**
