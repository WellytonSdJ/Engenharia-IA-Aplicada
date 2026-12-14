# Por onde começar

Último projeto do módulo 06. Os projetos 01 a 05 rodaram tudo com `python labs/...` no seu `venv`. Isso funciona na sua máquina, com o seu Python e a sua chave no `.env`. Este projeto leva o Nexus para onde sistemas de verdade moram: um **container**, num **cluster**, falando com uma **nuvem**, com um **painel** e, no fim, com o **próprio LLM** rodando ao lado.

---

## O que estamos construindo e por quê

As cinco partes da última aula, cada uma resolvendo uma dor:

| Parte | Dor | Solução | Doc |
| --- | --- | --- | --- |
| 13.1 Dockerização | "Na minha máquina funciona" (Python 3.14, venv quebrado) | Imagem imutável `nexus-bot:v1` | [01](./01-dockerizando-o-agente.md) |
| 13.2 Kubernetes local | Rodar como serviço, com limites e segredo | Minikube + Secret + Job | [02](./02-kubernetes-local-com-minikube.md) |
| 13.3 Cloud simulada | Testar AWS sem conta e sem custo | LocalStack no cluster | [03](./03-localstack-e-painel-streamlit.md) |
| 13.4 Interface do agente | Ninguém quer ler log de terminal | Painel Streamlit como Pod | [03](./03-localstack-e-painel-streamlit.md) |
| 13.5 Soberania digital | Rate limit da API e dados saindo do cluster | Ollama no cluster | [04](./04-llm-local-com-ollama.md) |

A pergunta desta unidade:

> **"O que falta para um sistema de agentes deixar de ser um script no meu notebook e virar uma plataforma?"**

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | [Manifestos do projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/01-manifestos-k8s-e-gitops.md) | Pod, Deployment, Service: a base dos manifestos daqui |
| 1 | [01-dockerizando-o-agente.md](./01-dockerizando-o-agente.md) | A imagem que todo o resto usa |
| 2 | [02-kubernetes-local-com-minikube.md](./02-kubernetes-local-com-minikube.md) | Subir o bot no cluster do jeito certo |
| 3 | [03-localstack-e-painel-streamlit.md](./03-localstack-e-painel-streamlit.md) | Nuvem falsa e painel de verdade |
| 4 | [04-llm-local-com-ollama.md](./04-llm-local-com-ollama.md) | O modelo dentro de casa |
| 5 | [05-glossario.md](./05-glossario.md) | Consulta rápida |

---

## Mapa do código

O código dos agentes é a soma dos projetos 01 a 05. Os arquivos **novos** são estes:

| Arquivo | Doc | O que faz |
| --- | --- | --- |
| [`Dockerfile`](../Dockerfile) | 01 | `python:3.12-slim`, dependências, `PYTHONPATH`, `CMD` do projeto final |
| [`.dockerignore`](../.dockerignore) | 01 | Mantém `.env`, `venv` e `data/*.json` fora da imagem |
| [`k8s/secret.yml`](../k8s/secret.yml) | 02 | `GROQ_API_KEY` em base64 |
| [`k8s/deploy.yml`](../k8s/deploy.yml) | 02 | Deployment do bot, com `imagePullPolicy: Never` e limites |
| [`k8s/job.yaml`](../k8s/job.yaml) | 02 | Job que roda o projeto final uma vez |
| [`k8s/localstack.yml`](../k8s/localstack.yml) | 03 | LocalStack 3.0 com S3, SQS e IAM |
| [`k8s/connect-test.yaml`](../k8s/connect-test.yaml) | 03 | Job que lista buckets via `http://localstack:4566` |
| [`ui/app.py`](../ui/app.py) | 03 | Painel: agentes, explorador de buckets, sandbox de políticas |
| [`k8s/streamlit.yaml`](../k8s/streamlit.yaml) | 03 | Painel como Pod + Service `LoadBalancer` |
| [`k8s/ollama.yaml`](../k8s/ollama.yaml) | 04 | Ollama com `requests` e `limits` de memória |
| [`nexus_iac_copilot.py`](../nexus_iac_copilot.py) | 00 | Menu de terminal: escolhe um lab (1–12) ou abre o painel |

---

## O fluxo em uma linha

```text
código ─► docker build (nexus-bot:v1) ─► minikube ─► Secret ─► Job(lab12) ─► logs
                                                  └► LocalStack ◄─ boto3 ─ painel Streamlit ◄─ minikube service
                                                  └► Ollama (LLM local)
```

---

## Como rodar e ver o que importa

```bash
minikube start --driver=docker
eval $(minikube docker-env)                # PowerShell: & minikube -p minikube docker-env --shell powershell | Invoke-Expression
docker build -t nexus-bot:v1 .
kubectl apply -f k8s/secret.yml -f k8s/localstack.yml -f k8s/job.yaml
kubectl logs -f job/nexus-bot-run
kubectl apply -f k8s/streamlit.yaml && minikube service nexus-ui
```

1. Veja o Job terminar com `Completed` (doc 02). Depois aplique o `deploy.yml` e veja o mesmo bot entrar em `CrashLoopBackOff`. Esse contraste é a melhor aula do projeto.
2. No painel, crie um bucket na aba de S3 e confira com `kubectl exec deployment/localstack -- awslocal s3 ls` (doc 03).
3. Na aba de governança, cole um HCL com `t3.large` e veja a regra de custo reprovar.

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Imagem menor e que não roda como root | [01 · Dockerizando](./01-dockerizando-o-agente.md#-exercício) |
| Rodar os labs 07 e 09 dentro do container | [02 · Minikube](./02-kubernetes-local-com-minikube.md#-exercício) |
| Fazer o Job salvar o relatório no S3 do LocalStack | [03 · LocalStack e painel](./03-localstack-e-painel-streamlit.md#-exercício) |
| Apontar o `nexus_llm` para o Ollama | [04 · LLM local](./04-llm-local-com-ollama.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · Dockerizando o agente](./01-dockerizando-o-agente.md)**
