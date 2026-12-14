# 02 — Kubernetes, GitOps e troubleshooting com IA

Segundo projeto do **Nexus**. Os agentes saem do Terraform e entram no **Kubernetes**: o arquiteto gera os manifestos, o SRE aplica no cluster (ou simula o GitOps) e decide o rollout pelas métricas do canary. Depois um incidente: o `checkout-api` quebra, o **SRE de plantão** investiga no estilo ReAct (métricas, traces, pod) e o arquiteto gera o manifesto corrigido (*self-healing*).

```text
lab03: Arquiteto ─► generate_k8s_manifest ─► nexus-api-k8s.yaml
       SRE ─► apply_k8s_manifest (kubectl apply / simulação GitOps) ─► analyze_canary_metrics ─► PROCEED / ROLLBACK
lab04: SRE on-call ─► Prometheus + Jaeger + inspect_pod_failure + suggest_fix ─► relatório
       Arquiteto ─► write_file ─► checkout-k8s-fix.yaml
```

## Como rodar

Requer Python 3.10–3.13, chave da Groq e, opcionalmente, `kubectl` com um cluster local (Minikube, kind ou Docker Desktop). Sem cluster, as tools entram em modo simulação.

```bash
python -m venv venv && source venv/bin/activate     # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                                 # GROQ_API_KEY

python labs/lab03_k8s_ops.py                         # manifesto + GitOps + canary

kubectl apply -f checkout-broken.yaml                # provoca o incidente (ImagePullBackOff)
python labs/lab04_troubleshooting.py                 # diagnóstico ReAct + manifesto corrigido
kubectl apply -f checkout-k8s-fix.yaml               # aplica a correção
kubectl get pods
```

## Estrutura

```text
02-kubernetes-gitops-e-troubleshooting/
├── core/                     # LLM central e fábrica de agentes (do projeto 01)
├── tools/
│   ├── k8s_ops.py            # generate_k8s_manifest, apply_k8s_manifest, analyze_canary_metrics
│   ├── k8s_diag.py           # inspect_pod_failure, suggest_fix (diagnóstico simulado)
│   ├── obs_tools.py          # query_prometheus_metrics, query_jaeger_traces (simulados)
│   └── file_writer.py        # write_file (do projeto 01)
├── labs/
│   ├── lab03_k8s_ops.py
│   └── lab04_troubleshooting.py
├── nexus-api-k8s.yaml        # exemplo de saída do lab03
├── checkout-broken.yaml      # cenário quebrado (imagem inexistente)
└── checkout-k8s-fix.yaml     # exemplo de correção gerada no lab04
```

Documentação de estudo em [`docs/`](./docs/README.md).
