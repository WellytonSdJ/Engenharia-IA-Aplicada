# Por onde começar

Segundo projeto do módulo 06. O [projeto 01](../../01-fundamentos-e-iac-copilot/docs/00-START-HERE.md) ensinou a montar uma equipe de agentes e a deixá-la escrever Terraform. Agora a equipe opera **Kubernetes**, primeiro num dia tranquilo (deploy) e depois num dia ruim (incidente).

---

## O que estamos construindo e por quê

Duas aulas, dois labs:

| Aula | Lab | Cenário |
| --- | --- | --- |
| K8s AI-Ops e GitOps | `lab03_k8s_ops.py` | Subir o `nexus-api` com 2 réplicas, reconciliar no cluster e aprovar o rollout pelo canary |
| Troubleshooting com ReAct | `lab04_troubleshooting.py` | O `checkout-api` está quebrado. Achar a causa raiz e gerar o manifesto corrigido |

A pergunta desta unidade:

> **"A IA consegue reduzir o tempo entre 'quebrou' e 'voltou' sem virar um risco a mais no cluster?"**

| Problema | Resposta do projeto | Doc |
| --- | --- | --- |
| Escrever YAML na mão é lento e cheio de detalhes | Tool que gera Deployment + Service com probe | [01](./01-manifestos-k8s-e-gitops.md) |
| Quem aplica no cluster? | Reconciliação via `kubectl apply` ou GitOps | [01](./01-manifestos-k8s-e-gitops.md) |
| Deploy novo pode estar ruim | Canary + decisão por taxa de erro | [02](./02-canary-go-no-go.md) |
| Incidente às 3h: onde está o problema? | SRE de plantão em ReAct: métricas → traces → pod | [03](./03-troubleshooting-react-e-observabilidade.md) |
| Diagnóstico sem correção não resolve | Arquiteto gera o manifesto corrigido | [04](./04-self-healing.md) |

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | Trilha do [projeto 01](../../01-fundamentos-e-iac-copilot/docs/00-START-HERE.md#trilha-de-leitura) | CrewAI, tools e `write_file` |
| 1 | [01-manifestos-k8s-e-gitops.md](./01-manifestos-k8s-e-gitops.md) | O mínimo de Kubernetes e o caminho até o cluster |
| 2 | [02-canary-go-no-go.md](./02-canary-go-no-go.md) | Como a IA decide seguir ou voltar |
| 3 | [03-troubleshooting-react-e-observabilidade.md](./03-troubleshooting-react-e-observabilidade.md) | O agente investigando um incidente |
| 4 | [04-self-healing.md](./04-self-healing.md) | Do diagnóstico à correção |
| 5 | [05-glossario.md](./05-glossario.md) | Consulta rápida |

---

## Mapa do código

Novos em relação ao projeto 01 (o `core/` é o mesmo; as tools de Terraform saíram):

| Arquivo | Doc | O que faz |
| --- | --- | --- |
| [`tools/k8s_ops.py`](../tools/k8s_ops.py) | 01, 02 | `generate_k8s_manifest`, `apply_k8s_manifest`, `analyze_canary_metrics` |
| [`labs/lab03_k8s_ops.py`](../labs/lab03_k8s_ops.py) | 01, 02 | Crew sequencial: arquiteto (design) → SRE (sync + monitor) |
| [`nexus-api-k8s.yaml`](../nexus-api-k8s.yaml) | 01 | Exemplo do manifesto gerado |
| [`tools/obs_tools.py`](../tools/obs_tools.py) | 03 | `query_prometheus_metrics`, `query_jaeger_traces` (simulados) |
| [`tools/k8s_diag.py`](../tools/k8s_diag.py) | 03, 04 | `inspect_pod_failure`, `suggest_fix` (simulados) |
| [`checkout-broken.yaml`](../checkout-broken.yaml) | 03 | Incidente proposital: imagem que não existe |
| [`labs/lab04_troubleshooting.py`](../labs/lab04_troubleshooting.py) | 03, 04 | SRE de plantão (ReAct) → arquiteto (fix) |
| [`checkout-k8s-fix.yaml`](../checkout-k8s-fix.yaml) | 04 | Exemplo da correção gerada |
| [`core/agents.py`](../core/agents.py) | 01, 03 | `get_sre_agent`, `get_oncall_sre` (com `allow_delegation=True`) |

---

## O fluxo em uma linha

```text
lab03: design(YAML) ─► sync(kubectl apply | simulação) ─► monitor("error_rate: 1%") ─► PROCEED
lab04: Prometheus(erro, latência) ─► Jaeger(gargalo) ─► pod(status) ─► suggest_fix ─► write_file(fix.yaml)
```

---

## Como rodar e ver o que importa

```bash
python labs/lab03_k8s_ops.py
kubectl apply -f checkout-broken.yaml && kubectl get pods     # veja o ImagePullBackOff
python labs/lab04_troubleshooting.py
kubectl apply -f checkout-k8s-fix.yaml && kubectl get pods
```

1. No lab03, abra o `nexus-api-k8s.yaml` gerado e ache a `readinessProbe` (doc 01).
2. Sem cluster, a saída do sync diz "Simulation Mode" ou "GitOps Simulation". Com cluster, aparece o `deployment.apps/nexus-api created` de verdade.
3. No lab04, siga no log a ordem das tools que o agente escolheu. Depois compare o **diagnóstico** dele com o `kubectl describe pod` real (doc 03: eles não batem, e isso ensina muito).

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Fazer o canary considerar a latência | [02 · Canary](./02-canary-go-no-go.md#-exercício) |
| Diagnóstico com `kubectl` de verdade | [03 · Troubleshooting](./03-troubleshooting-react-e-observabilidade.md#-exercício) |
| Validar o manifesto antes de entregar | [04 · Self-healing](./04-self-healing.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · Manifestos Kubernetes e GitOps](./01-manifestos-k8s-e-gitops.md)**
