# Documentação — 06-plataforma-nexus-no-kubernetes

Último projeto do módulo 06. Os projetos [01 a 05](../../01-fundamentos-e-iac-copilot/docs/00-START-HERE.md) construíram os agentes aula por aula; este junta tudo num só código e responde à pergunta de operação: **como esse sistema de agentes roda fora do meu notebook?** A resposta vem em camadas: imagem Docker, Kubernetes local, nuvem simulada, painel web e LLM local.

> **Estado atual:** código completo do Nexus (12 labs, 11 agentes, 9 arquivos de tools), `Dockerfile` e 7 manifestos em `k8s/`. Os labs são os mesmos dos projetos anteriores; o que é novo aqui é a infraestrutura para rodá-los. Sem testes automatizados.

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | A pergunta da unidade, as camadas da plataforma, trilha, mapa e como rodar |
| [01-dockerizando-o-agente.md](./01-dockerizando-o-agente.md) | Imagem imutável, `python:3.12-slim`, cache de camadas, `.dockerignore` e `PYTHONPATH` |
| [02-kubernetes-local-com-minikube.md](./02-kubernetes-local-com-minikube.md) | Minikube, imagem dentro do cluster, Secret, limites de recurso, e Deployment × Job |
| [03-localstack-e-painel-streamlit.md](./03-localstack-e-painel-streamlit.md) | Nuvem simulada, service discovery, boto3 com endpoint, painel do Nexus e `minikube service` |
| [04-llm-local-com-ollama.md](./04-llm-local-com-ollama.md) | Soberania digital, fim do rate limit, Ollama no cluster e como apontar o CrewAI para ele |
| [05-glossario.md](./05-glossario.md) | Termos novos |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| Projetos [01](../../01-fundamentos-e-iac-copilot/docs/00-START-HERE.md) a [05](../../05-runbooks-guardrails-e-orquestracao/docs/00-START-HERE.md) | Cada lab, agente e tool que esta imagem empacota |
| [02 / 01-manifestos-k8s-e-gitops.md](../../02-kubernetes-gitops-e-troubleshooting/docs/01-manifestos-k8s-e-gitops.md) | Pod, Deployment, Service, probes e reconciliação |
| [03 / 03-chatops-com-streamlit.md](../../03-aiops-preditivo-e-chatops/docs/03-chatops-com-streamlit.md) | O ciclo de execução do Streamlit |
| [01 / 04-compliance-as-code-checkov-e-opa.md](../../01-fundamentos-e-iac-copilot/docs/04-compliance-as-code-checkov-e-opa.md) | As regras de política que o painel usa |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Docker | **Novo** em código. Imagem `nexus-bot:v1` com o Nexus inteiro |
| Minikube | **Novo.** Cluster Kubernetes local com driver Docker |
| Secret, Job, `resources` | **Novos.** Objetos do Kubernetes para rodar o bot com segurança |
| LocalStack | **Novo.** AWS simulada (S3, SQS, IAM) dentro do cluster |
| boto3 | **Novo.** SDK da AWS em Python, apontado para o LocalStack |
| Streamlit (painel) | Já existia (projeto 03); aqui vira um Pod com Service |
| Ollama | **Novo.** Servidor de LLM local dentro do cluster |
| CrewAI, Groq, labs 1–12 | Já existiam (projetos 01–05) |

---

⬅️ Anterior: [04 · Glossário do projeto 05](../../05-runbooks-guardrails-e-orquestracao/docs/04-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
