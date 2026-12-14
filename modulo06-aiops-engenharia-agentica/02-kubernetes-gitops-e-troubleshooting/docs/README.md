# Documentação — 02-kubernetes-gitops-e-troubleshooting

Segundo projeto do módulo 06. A base (LLM central, fábrica de agentes, `write_file`) vem do [projeto 01](../../01-fundamentos-e-iac-copilot/docs/00-START-HERE.md). Agora os agentes operam **Kubernetes**: geram manifestos, reconciliam o estado no cluster, decidem um rollout canary e investigam um incidente até produzir a correção.

> **Estado atual:** 2 labs (`lab03_k8s_ops.py`, `lab04_troubleshooting.py`), 3 agentes usados (arquiteto, SRE, SRE de plantão), 8 tools. `kubectl apply` é real quando há cluster; Prometheus, Jaeger e o diagnóstico de pod são simulados. Sem testes automatizados.

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código e como rodar |
| [01-manifestos-k8s-e-gitops.md](./01-manifestos-k8s-e-gitops.md) | YAML generativo, Deployment + Service, readiness probe, reconciliação e GitOps (Argo CD / Flux) |
| [02-canary-go-no-go.md](./02-canary-go-no-go.md) | Canary deployment, a decisão por métricas e o rollback preventivo |
| [03-troubleshooting-react-e-observabilidade.md](./03-troubleshooting-react-e-observabilidade.md) | MTTR, ReAct no plantão, CrashLoopBackOff/OOMKilled/ImagePullBackOff, métricas + traces |
| [04-self-healing.md](./04-self-healing.md) | Do diagnóstico ao manifesto corrigido, regras estritas no prompt e o humano que aplica |
| [05-glossario.md](./05-glossario.md) | Termos novos |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [01 / 01-crewai-agentes-tarefas-e-crews.md](../../01-fundamentos-e-iac-copilot/docs/01-crewai-agentes-tarefas-e-crews.md) | `Agent`, `Task`, `Crew`, `@tool`, `nexus_llm` |
| [01 / 03-iac-copilot-gerar-e-gravar-hcl.md](../../01-fundamentos-e-iac-copilot/docs/03-iac-copilot-gerar-e-gravar-hcl.md) | Tool que escreve arquivo (`write_file`) |
| [modulo04 / 04-react.md](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/04-react.md) | O padrão ReAct em detalhe |
| [modulo03 / 03-observabilidade-agent-loop.md](../../../modulo03-mcp-na-pratica/01-multiple-mcp-tools/docs/03-observabilidade-agent-loop.md) | Observar o loop do agente (aqui: observar a aplicação) |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Kubernetes (`kubectl`) | **Novo.** Orquestrador de containers; alvo dos manifestos |
| Deployment / Service | **Novos.** Objetos que o arquiteto gera |
| Readiness / liveness probes | **Novas.** Checagens de saúde do container |
| GitOps (Argo CD, Flux) | **Novo** (simulado). Git como fonte da verdade do cluster |
| Canary deployment | **Novo.** Liberação gradual decidida por métricas |
| Prometheus / Jaeger | **Novos** (simulados). Métricas e traces distribuídos |
| CrewAI, Groq, `write_file` | Já existiam (projeto 01) |

---

⬅️ Anterior: [05 · Glossário do projeto 01](../../01-fundamentos-e-iac-copilot/docs/05-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
