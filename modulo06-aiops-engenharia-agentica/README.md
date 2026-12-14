# Módulo 06 — AIOps e Engenharia Agêntica

No módulo 05, a IA ajudou a **construir** produto. Agora ela vai para a **operação**: um esquadrão de agentes, o **Nexus**, escreve Terraform, opera Kubernetes, prevê incidentes, atende no chat, tria vulnerabilidades, corta custos, consulta runbooks e, coordenado por um gerente, responde a uma crise em várias frentes. No fim, o próprio Nexus vira uma plataforma: container, cluster, nuvem simulada, painel e LLM local.

```text
fundamentos ─► Kubernetes ─► AIOps/ChatOps ─► DevSecOps/CI/FinOps ─► runbooks/guardrails/orquestração ─► plataforma
     01             02              03                  04                          05                       06
```

A stack muda de TypeScript para **Python**: CrewAI (agentes por papéis), Groq com Llama 3.1 8B (via LiteLLM), Streamlit, Docker, Minikube, LocalStack e Ollama.

### Como os projetos se relacionam com as aulas

O curso tem 13 aulas sobre **um único código** que cresce a cada aula. Para a wiki, as aulas foram agrupadas por tema em 6 projetos. Cada projeto traz o `core/` (LLM e agentes) mais só os labs, tools e dados das suas aulas, e roda sozinho. O projeto 06 tem o código completo.

| Projeto | Aulas | Labs |
| --- | --- | --- |
| 01 | 1 (fundamentos) e 2 (IaC Copilot) | `lab01`, `lab02` |
| 02 | 3 (K8s e GitOps) e 4 (troubleshooting) | `lab03`, `lab04` |
| 03 | 5 (AIOps) e 6 (ChatOps) | `lab05`, `lab06` |
| 04 | 7 (DevSecOps), 8 (CI/CD) e 9 (FinOps) | `lab07`, `lab08`, `lab09` |
| 05 | 10 (runbooks), 11 (guardrails) e 12 (projeto final) | `lab10`, `lab11`, `lab12` |
| 06 | 13.1 a 13.5 (Docker, Minikube, LocalStack, painel, Ollama) | todos + `k8s/` |

## Projetos

| # | Projeto | Status | Descrição |
|---|---------|--------|-----------|
| 01 | [fundamentos-e-iac-copilot](./01-fundamentos-e-iac-copilot/) | ✅ concluído | CrewAI (`Agent`, `Task`, `Crew`, `@tool`) com Llama na Groq; RAG de normas; arquiteto gera `main.tf` e auditor valida com Checkov real e regras de governança simuladas |
| 02 | [kubernetes-gitops-e-troubleshooting](./02-kubernetes-gitops-e-troubleshooting/) | ✅ concluído | Manifestos K8s gerados, reconciliação (apply real ou GitOps simulado), decisão de canary e SRE de plantão em ReAct com métricas, traces e self-healing |
| 03 | [aiops-preditivo-e-chatops](./03-aiops-preditivo-e-chatops/) | ✅ concluído | Linguagem natural → PromQL, alerta preditivo de disco, dashboard do Grafana gerado e simulador de Slack em Streamlit com trava humana para ações destrutivas |
| 04 | [devsecops-cicd-e-finops](./04-devsecops-cicd-e-finops/) | ✅ concluído | Tools que leem arquivos reais: triagem do scan Trivy (backdoor do XZ), otimização de workflow com cache e auditoria de recursos zumbis e rightsizing |
| 05 | [runbooks-guardrails-e-orquestracao](./05-runbooks-guardrails-e-orquestracao/) | ✅ concluído | RAG de runbook com post-mortem, dry-run com aprovação humana dentro da tool e projeto final com orquestração hierárquica (Nexus Manager) |
| 06 | [plataforma-nexus-no-kubernetes](./06-plataforma-nexus-no-kubernetes/) | ✅ concluído | Nexus completo em imagem Docker, Job no Minikube com Secret, LocalStack, painel Streamlit no cluster e Ollama como LLM local |

## Requisitos gerais

| Requisito | Versão | Observação |
| --- | --- | --- |
| **Python** | 3.10 a 3.13 | Evite o 3.14: CrewAI e Pydantic desta versão não são compatíveis |
| **Chave da Groq** | — | `GROQ_API_KEY` no `.env` de cada projeto (modelo `groq/llama-3.1-8b-instant`) |
| **Checkov** | < 3.0 | Projeto 01; já vem no `requirements.txt` |
| **kubectl + cluster local** | — | Opcional nos projetos 02 e 05 (sem cluster, as tools simulam); obrigatório no 06 |
| **Docker + Minikube** | — | Projeto 06 |
| **Ollama** | — | Opcional, projeto 06 |

> Cada projeto tem seu próprio `README.md`, `requirements.txt`, `.env.example` e `docs/`.

## Conceitos abordados

- Agentes por papéis no CrewAI: `role`/`goal`/`backstory`, `Task` com `expected_output`, `Crew` sequencial e hierárquica, `@tool` com docstring como descrição
- Um LLM central via LiteLLM (`provedor/modelo`), trocável por API externa ou modelo local
- RAG como "consultar antes de gerar", Chain-of-Thought e few-shot contra alucinação em infraestrutura
- Infraestrutura como código gerada por IA e gravada em disco; compliance as code com Checkov (segurança) e OPA/Rego (regras de negócio); o feedback loop e o drift como exercício
- Kubernetes: Deployment, Service, probes, reconciliação, GitOps (Argo CD/Flux) e canary go/no-go por métricas
- Troubleshooting com ReAct: métricas, traces e eventos de pod (CrashLoopBackOff, OOMKilled, ImagePullBackOff), MTTR e self-healing
- AIOps: NL2PromQL, alerta estático × preditivo, Prophet e Isolation Forest, dashboards dinâmicos do Grafana
- ChatOps com Streamlit, RBAC por identidade e human-in-the-loop
- Tools que leem dados reais × tools mock; triagem de vulnerabilidades (CVE-2024-3094), cache em CI e auto-rollback, FinOps (zumbis, rightsizing, spot, Infracost)
- Runbooks como base de conhecimento, post-mortem automático, dry-run, guardrail estrutural e log de auditoria
- Plataforma: imagem Docker, Minikube, Secret, Job × Deployment, limites de recurso, LocalStack, service discovery, boto3 e Ollama (soberania digital)

## Documentação de conceitos (projeto 01)

Documentação aprofundada em [`01-fundamentos-e-iac-copilot/docs/`](./01-fundamentos-e-iac-copilot/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./01-fundamentos-e-iac-copilot/docs/00-START-HERE.md) | O que é o Nexus, a pergunta da unidade, trilha, mapa do código e como rodar |
| [01-crewai-agentes-tarefas-e-crews.md](./01-fundamentos-e-iac-copilot/docs/01-crewai-agentes-tarefas-e-crews.md) | LLMs para código, `LLM` via LiteLLM, `Agent`, `Task`, `Crew`, `Process` e `@tool` |
| [02-rag-e-prompting-para-infra.md](./01-fundamentos-e-iac-copilot/docs/02-rag-e-prompting-para-infra.md) | RAG, a tool de normas, Chain-of-Thought e few-shot |
| [03-iac-copilot-gerar-e-gravar-hcl.md](./01-fundamentos-e-iac-copilot/docs/03-iac-copilot-gerar-e-gravar-hcl.md) | De requisito a HCL e a tool que grava o `main.tf` |
| [04-compliance-as-code-checkov-e-opa.md](./01-fundamentos-e-iac-copilot/docs/04-compliance-as-code-checkov-e-opa.md) | Checkov via `subprocess`, OPA/Rego, feedback loop e drift |
| [05-glossario.md](./01-fundamentos-e-iac-copilot/docs/05-glossario.md) | Termos novos |

## Documentação de conceitos (projeto 02)

Documentação aprofundada em [`02-kubernetes-gitops-e-troubleshooting/docs/`](./02-kubernetes-gitops-e-troubleshooting/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./02-kubernetes-gitops-e-troubleshooting/docs/00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código e como rodar |
| [01-manifestos-k8s-e-gitops.md](./02-kubernetes-gitops-e-troubleshooting/docs/01-manifestos-k8s-e-gitops.md) | Deployment, Service, probes, reconciliação e GitOps |
| [02-canary-go-no-go.md](./02-kubernetes-gitops-e-troubleshooting/docs/02-canary-go-no-go.md) | Canary e a decisão por métricas |
| [03-troubleshooting-react-e-observabilidade.md](./02-kubernetes-gitops-e-troubleshooting/docs/03-troubleshooting-react-e-observabilidade.md) | ReAct no plantão, estados de pod, métricas + traces e a tool que mente |
| [04-self-healing.md](./02-kubernetes-gitops-e-troubleshooting/docs/04-self-healing.md) | Do diagnóstico ao manifesto corrigido |
| [05-glossario.md](./02-kubernetes-gitops-e-troubleshooting/docs/05-glossario.md) | Termos novos |

## Documentação de conceitos (projeto 03)

Documentação aprofundada em [`03-aiops-preditivo-e-chatops/docs/`](./03-aiops-preditivo-e-chatops/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./03-aiops-preditivo-e-chatops/docs/00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código e como rodar |
| [01-nl2promql-e-alerta-preditivo.md](./03-aiops-preditivo-e-chatops/docs/01-nl2promql-e-alerta-preditivo.md) | NL → PromQL, alerta estático × preditivo, Prophet e Isolation Forest |
| [02-dashboards-dinamicos.md](./03-aiops-preditivo-e-chatops/docs/02-dashboards-dinamicos.md) | Dashboard do Grafana gerado para o incidente |
| [03-chatops-com-streamlit.md](./03-aiops-preditivo-e-chatops/docs/03-chatops-com-streamlit.md) | ChatOps e o simulador de Slack em Streamlit |
| [04-rbac-e-human-in-the-loop-no-chat.md](./03-aiops-preditivo-e-chatops/docs/04-rbac-e-human-in-the-loop-no-chat.md) | Trava de senha, RBAC e workflow de aprovação |
| [05-glossario.md](./03-aiops-preditivo-e-chatops/docs/05-glossario.md) | Termos novos |

## Documentação de conceitos (projeto 04)

Documentação aprofundada em [`04-devsecops-cicd-e-finops/docs/`](./04-devsecops-cicd-e-finops/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./04-devsecops-cicd-e-finops/docs/00-START-HERE.md) | O padrão "tool que lê arquivo" × mock, trilha, mapa e como rodar |
| [01-triagem-de-vulnerabilidades-com-ia.md](./04-devsecops-cicd-e-finops/docs/01-triagem-de-vulnerabilidades-com-ia.md) | Fadiga de alertas, Trivy, CVE-2024-3094 e compliance contínuo |
| [02-cicd-copilot.md](./04-devsecops-cicd-e-finops/docs/02-cicd-copilot.md) | Cache em CI, CI adaptativo e auto-rollback |
| [03-finops-com-ia.md](./04-devsecops-cicd-e-finops/docs/03-finops-com-ia.md) | Zumbis, rightsizing, spot, Infracost e a conta em código |
| [04-glossario.md](./04-devsecops-cicd-e-finops/docs/04-glossario.md) | Termos novos |

## Documentação de conceitos (projeto 05)

Documentação aprofundada em [`05-runbooks-guardrails-e-orquestracao/docs/`](./05-runbooks-guardrails-e-orquestracao/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./05-runbooks-guardrails-e-orquestracao/docs/00-START-HERE.md) | O circuito de remediação, trilha, mapa e como rodar |
| [01-rag-de-runbooks-e-post-mortem.md](./05-runbooks-guardrails-e-orquestracao/docs/01-rag-de-runbooks-e-post-mortem.md) | Playbooks vivos, post-mortem e o runbook incompleto |
| [02-guardrails-dry-run-e-hitl.md](./05-runbooks-guardrails-e-orquestracao/docs/02-guardrails-dry-run-e-hitl.md) | Dry-run, aprovação humana na tool e auditoria |
| [03-orquestracao-hierarquica.md](./05-runbooks-guardrails-e-orquestracao/docs/03-orquestracao-hierarquica.md) | `Process.hierarchical`, `manager_agent`, game day e ROI |
| [04-glossario.md](./05-runbooks-guardrails-e-orquestracao/docs/04-glossario.md) | Termos novos |

## Documentação de conceitos (projeto 06)

Documentação aprofundada em [`06-plataforma-nexus-no-kubernetes/docs/`](./06-plataforma-nexus-no-kubernetes/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./06-plataforma-nexus-no-kubernetes/docs/00-START-HERE.md) | As camadas da plataforma, trilha, mapa e como rodar |
| [01-dockerizando-o-agente.md](./06-plataforma-nexus-no-kubernetes/docs/01-dockerizando-o-agente.md) | Imagem imutável, camadas, `.dockerignore` e `PYTHONPATH` |
| [02-kubernetes-local-com-minikube.md](./06-plataforma-nexus-no-kubernetes/docs/02-kubernetes-local-com-minikube.md) | Minikube, Secret, limites de recurso e Job × Deployment |
| [03-localstack-e-painel-streamlit.md](./06-plataforma-nexus-no-kubernetes/docs/03-localstack-e-painel-streamlit.md) | Nuvem simulada, service discovery, boto3 e o painel |
| [04-llm-local-com-ollama.md](./06-plataforma-nexus-no-kubernetes/docs/04-llm-local-com-ollama.md) | Ollama no cluster e a troca do `LLM` central |
| [05-glossario.md](./06-plataforma-nexus-no-kubernetes/docs/05-glossario.md) | Termos novos |

## Próximos passos

Todas as aulas do módulo 06 estão na wiki. Os exercícios 🧪 de cada projeto (listados no `00-START-HERE.md` de cada um) são o melhor jeito de revisar: vários deles trocam um dublê por uma integração real (diagnóstico com `kubectl`, previsão com regressão, dry-run de verdade, Ollama no lugar da Groq). O próximo módulo do curso é o **07 — Ferramentas de IA para Gestão de Projetos**, ainda não iniciado neste repositório.
