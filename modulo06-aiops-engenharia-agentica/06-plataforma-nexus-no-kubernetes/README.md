# 06 — Plataforma Nexus no Kubernetes

Sexto e último projeto do módulo 06. Aqui está o **Nexus completo** (os 12 labs, as 11 fábricas de agentes, todas as tools e dados), empacotado como imagem Docker e operado num **Kubernetes local**, com uma nuvem AWS simulada (**LocalStack**), um painel em **Streamlit** e, por fim, um LLM rodando **dentro do cluster** com **Ollama**.

```text
Minikube
├── Job nexus-bot-run    (imagem nexus-bot:v1 → labs/lab12_projeto_final.py)
├── Secret nexus-secrets (GROQ_API_KEY)
├── localstack:4566      (S3/SQS/IAM simulados)
├── nexus-ui:8501        (Streamlit: agentes, buckets, sandbox de políticas)
└── ollama:11434         (LLM local, sem rate limit)
```

## Como rodar localmente (sem cluster)

```bash
python -m venv venv && source venv/bin/activate     # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                                 # GROQ_API_KEY

python nexus_iac_copilot.py                          # menu para rodar qualquer lab (1 a 12) ou o painel
streamlit run ui/app.py                              # painel (a aba de buckets precisa do LocalStack)
```

## Como rodar no Minikube

```bash
minikube start --driver=docker
eval $(minikube docker-env)              # PowerShell: & minikube -p minikube docker-env --shell powershell | Invoke-Expression
docker build -t nexus-bot:v1 .

kubectl apply -f k8s/secret.yml          # antes, troque a chave pelo seu valor em base64
kubectl apply -f k8s/localstack.yml
kubectl apply -f k8s/job.yaml            # roda o projeto final uma vez
kubectl logs -f job/nexus-bot-run

kubectl apply -f k8s/streamlit.yaml
minikube service nexus-ui                # abre o painel

kubectl apply -f k8s/ollama.yaml         # opcional: LLM local
```

## Estrutura

```text
06-plataforma-nexus-no-kubernetes/
├── core/                    # nexus_llm + as 11 fábricas de agentes
├── tools/                   # todas as tools dos projetos 01 a 04
├── labs/lab01..lab12        # os 12 labs do módulo
├── data/                    # trivy.json, workflows, inventário, runbook
├── ui/app.py                # painel Streamlit (agentes, S3 no LocalStack, sandbox de políticas)
├── nexus_iac_copilot.py     # menu de terminal para disparar os labs
├── Dockerfile / .dockerignore
└── k8s/
    ├── secret.yml           # GROQ_API_KEY em base64
    ├── deploy.yml           # Deployment do bot (contraexemplo: veja o doc 02)
    ├── job.yaml             # Job que roda o projeto final
    ├── localstack.yml       # Service + Deployment do LocalStack
    ├── connect-test.yaml    # Job que testa a conexão com o LocalStack
    ├── streamlit.yaml       # Service (LoadBalancer) + Deployment do painel
    └── ollama.yaml          # Service + Deployment do Ollama
```

Documentação de estudo em [`docs/`](./docs/README.md).
