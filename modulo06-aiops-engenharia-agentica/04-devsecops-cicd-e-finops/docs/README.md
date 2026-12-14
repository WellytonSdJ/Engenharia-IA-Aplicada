# Documentação — 04-devsecops-cicd-e-finops

Quarto projeto do módulo 06. A base de agentes vem do [projeto 01](../../01-fundamentos-e-iac-copilot/docs/00-START-HERE.md). Aqui três especialistas atacam três desperdícios da plataforma: **risco** (vulnerabilidades), **tempo** (pipeline lento) e **dinheiro** (recursos esquecidos na nuvem). O padrão técnico se repete nos três: uma tool que **lê dados reais** de um arquivo e devolve para o LLM interpretar.

> **Estado atual:** 3 labs, 3 agentes (DevSecOps, CI/CD, FinOps), 3 tools que leem arquivos (definidas dentro dos labs) e 3 tools "mock" em `tools/governance_tools.py`, mantidas para comparação. Sem testes automatizados.

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | A pergunta da unidade, o padrão "tool que lê arquivo", trilha, mapa e como rodar |
| [01-triagem-de-vulnerabilidades-com-ia.md](./01-triagem-de-vulnerabilidades-com-ia.md) | Fadiga de alertas, Trivy, CVE-2024-3094 (XZ Utils), falsos positivos e compliance contínuo |
| [02-cicd-copilot.md](./02-cicd-copilot.md) | Pipeline lento, cache de dependências, CI adaptativo e gates com auto-rollback |
| [03-finops-com-ia.md](./03-finops-com-ia.md) | Custo no PR, recursos zumbis, rightsizing, instâncias spot e a conta que o LLM não deve fazer de cabeça |
| [04-glossario.md](./04-glossario.md) | Termos novos |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [01 / 01-crewai-agentes-tarefas-e-crews.md](../../01-fundamentos-e-iac-copilot/docs/01-crewai-agentes-tarefas-e-crews.md) | `Agent`, `Task`, `Crew`, `@tool` |
| [01 / 04-compliance-as-code-checkov-e-opa.md](../../01-fundamentos-e-iac-copilot/docs/04-compliance-as-code-checkov-e-opa.md) | Scanner estático e políticas como código |
| [02 / 02-canary-go-no-go.md](../../02-kubernetes-gitops-e-troubleshooting/docs/02-canary-go-no-go.md) | Decisão por métricas e rollback, base do gate pós-deploy |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Trivy | **Novo.** Scanner de vulnerabilidades de imagens; o lab lê o JSON dele |
| CVE / severidade | **Novo.** Vocabulário de vulnerabilidades |
| GitHub Actions | **Novo.** Formato dos workflows analisados |
| `actions/cache` | **Novo.** Cache de dependências entre execuções |
| FinOps (EBS, Elastic IP, EC2) | **Novo.** Recursos AWS e seus custos |
| Infracost | **Novo** (citado). Estimativa de custo no PR |
| CrewAI, Groq | Já existiam (projeto 01) |

---

⬅️ Anterior: [05 · Glossário do projeto 03](../../03-aiops-preditivo-e-chatops/docs/05-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
