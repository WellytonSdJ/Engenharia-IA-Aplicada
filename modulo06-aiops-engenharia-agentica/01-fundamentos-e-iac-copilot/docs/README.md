# Documentação — 01-fundamentos-e-iac-copilot

Primeiro projeto do módulo 06. Os módulos anteriores foram em TypeScript; este muda para **Python** e para o **CrewAI**, um framework de agentes baseado em *papéis*: em vez de montar um grafo, você descreve uma equipe (arquiteto, auditor) e as tarefas de cada um. O cenário é DevOps: a IA traduz um pedido de negócio em **Terraform** e audita o resultado.

> **Estado atual:** 2 labs (`lab01_foundation.py`, `lab02_iac_copilot.py`), 2 agentes usados (arquiteto e auditor), 4 tools. Sem testes automatizados. O Checkov roda de verdade; o "RAG" de normas e o OPA são simulados.

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | O que é o Nexus, a pergunta da unidade, trilha, mapa do código e como rodar |
| [01-crewai-agentes-tarefas-e-crews.md](./01-crewai-agentes-tarefas-e-crews.md) | LLMs para código, `LLM` via LiteLLM, `Agent` (role/goal/backstory), `Task`, `Crew`, `Process` e `@tool` |
| [02-rag-e-prompting-para-infra.md](./02-rag-e-prompting-para-infra.md) | RAG como "consulte antes de gerar", a tool de normas, Chain-of-Thought e few-shot |
| [03-iac-copilot-gerar-e-gravar-hcl.md](./03-iac-copilot-gerar-e-gravar-hcl.md) | De requisito a HCL, a diferença entre gerar texto e escrever arquivo, o `main.tf` gerado |
| [04-compliance-as-code-checkov-e-opa.md](./04-compliance-as-code-checkov-e-opa.md) | Checkov via `subprocess`, OPA/Rego, o feedback loop que a aula promete e drift detection |
| [05-glossario.md](./05-glossario.md) | Termos novos |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [modulo04 / 01-function-calling-e-design-de-tools.md](../../../modulo04-criacao-agentes-autonomos/02-function-calling-e-tool-use/docs/01-function-calling-e-design-de-tools.md) | Function calling e "o schema é o prompt": no CrewAI a docstring da tool faz esse papel |
| [modulo04 / 04-react.md](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/04-react.md) | O loop pensar → agir → observar que o agente do CrewAI executa por baixo |
| [modulo04 / 09-variaveis-de-ambiente-com-env-file.md](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/09-variaveis-de-ambiente-com-env-file.md) | `.env` e chaves fora do código; aqui via `python-dotenv` |
| [modulo02 / 01-rag-com-grafos.md](../../../modulo02-integracao-apis-llms/06-rag-neo4j-students/docs/01-rag-com-grafos.md) | RAG de verdade, com recuperação em banco |
| [modulo05 / 04-temperature-e-safety-settings.md](../../../modulo05-ferramentas-de-IA-para-UI-UX/01-discovery-e-refinamento/docs/04-temperature-e-safety-settings.md) | Temperature |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Python 3.10–3.13 | **Nova** linguagem da wiki. Todo o módulo 06 é Python |
| CrewAI 1.14 | **Novo.** Framework de agentes por papéis: `Agent`, `Task`, `Crew`, `@tool` |
| LiteLLM | **Novo.** Camada que o `LLM` do CrewAI usa para falar com qualquer provedor (`groq/...`) |
| Groq + Llama 3.1 8B Instant | **Novo** provedor. Inferência rápida e barata do modelo central (`nexus_llm`) |
| Terraform (HCL) | **Novo.** Linguagem de infraestrutura como código gerada pelo agente |
| Checkov | **Novo.** Scanner estático de segurança para IaC, chamado de verdade via `subprocess` |
| OPA / Rego | **Novo** (simulado). Motor de políticas de negócio |
| `python-dotenv` | Equivalente Python do `--env-file` do módulo 04 |

---

⬅️ Anterior: [Módulo 05 · Glossário do projeto 05](../../../modulo05-ferramentas-de-IA-para-UI-UX/05-ia-integrada-ao-app/docs/05-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
