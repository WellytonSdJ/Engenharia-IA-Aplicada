# Documentação — 05-runbooks-guardrails-e-orquestracao

Quinto projeto do módulo 06 e o fechamento do ciclo de agentes. Os projetos anteriores criaram especialistas isolados; aqui eles ganham **conhecimento da empresa** (runbooks), **freios** (dry-run e aprovação humana) e um **chefe** (orquestração hierárquica). O [projeto 06](../../06-plataforma-nexus-no-kubernetes/docs/00-START-HERE.md) depois empacota tudo e sobe num cluster.

> **Estado atual:** 3 labs, 3 agentes novos (SRE de conhecimento, Safety SRE, Nexus Manager) e o reaproveitamento de SRE de plantão, DevSecOps e FinOps. A leitura do runbook é real; o dry-run do `lab11` é simulado (só `print`), mas a aprovação via `input()` é real. Sem testes automatizados.

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | A pergunta da unidade, o circuito de remediação, trilha, mapa e como rodar |
| [01-rag-de-runbooks-e-post-mortem.md](./01-rag-de-runbooks-e-post-mortem.md) | Playbooks vivos, a tool que lê o runbook, post-mortem automático e o runbook incompleto |
| [02-guardrails-dry-run-e-hitl.md](./02-guardrails-dry-run-e-hitl.md) | Riscos da IA autônoma, dry-run, aprovação humana dentro da tool e log de auditoria |
| [03-orquestracao-hierarquica.md](./03-orquestracao-hierarquica.md) | `Process.hierarchical`, `manager_agent`, delegação, game day e ROI |
| [04-glossario.md](./04-glossario.md) | Termos novos |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [01 / 02-rag-e-prompting-para-infra.md](../../01-fundamentos-e-iac-copilot/docs/02-rag-e-prompting-para-infra.md) | RAG como "consulte antes de gerar" |
| [03 / 04-rbac-e-human-in-the-loop-no-chat.md](../../03-aiops-preditivo-e-chatops/docs/04-rbac-e-human-in-the-loop-no-chat.md) | Primeira trava humana (senha no chat) |
| [modulo04 / 01-embeddings-e-similaridade.md](../../../modulo04-criacao-agentes-autonomos/03-memoria-e-reflexao-em-agentes-autonomos/docs/01-embeddings-e-similaridade.md) | Busca semântica, que um RAG de runbooks real usaria |
| [modulo04 / 05-plan-and-execute.md](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/05-plan-and-execute.md) | Planejador que divide o trabalho, parente do manager hierárquico |
| [modulo02 / 02-guardrails.md](../../../modulo02-integracao-apis-llms/05-safeguard-prompt-injection/docs/02-guardrails.md) | Guardrails na **entrada** do LLM; aqui eles ficam na **ação** |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Runbook em Markdown | **Novo.** Base de conhecimento lida pelo agente |
| Post-mortem | **Novo.** Documento pós-incidente rascunhado pela IA |
| Dry-run (`kubectl --dry-run`) | **Novo** (simulado). Prever o impacto antes de aplicar |
| `input()` dentro de uma tool | **Novo.** Aprovação humana síncrona no terminal |
| `Process.hierarchical` + `manager_agent` | **Novos.** Orquestração com um gerente que delega |
| CrewAI, Groq, agentes dos projetos 02 e 04 | Já existiam |

---

⬅️ Anterior: [04 · Glossário do projeto 04](../../04-devsecops-cicd-e-finops/docs/04-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
