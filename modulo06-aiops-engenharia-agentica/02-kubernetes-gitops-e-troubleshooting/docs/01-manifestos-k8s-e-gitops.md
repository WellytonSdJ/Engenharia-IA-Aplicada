# Manifestos Kubernetes e GitOps — do YAML gerado ao cluster reconciliado

> Este doc cobre `generate_k8s_manifest` e `apply_k8s_manifest` em [`tools/k8s_ops.py`](../tools/k8s_ops.py) e as duas primeiras tarefas do [`lab03`](../labs/lab03_k8s_ops.py). Antes, leia [01 · CrewAI](../../01-fundamentos-e-iac-copilot/docs/01-crewai-agentes-tarefas-e-crews.md) do projeto 01.
>
> **Em 30 segundos**
>
> - No Kubernetes você declara o **estado desejado** (YAML) e o cluster trabalha para chegar lá. Isso é **reconciliação**.
> - O mínimo para uma API: um **Deployment** (quantos pods, qual imagem) e um **Service** (um endereço estável na frente deles).
> - A **readiness probe** impede que o tráfego chegue a um pod que ainda não está pronto.
> - **GitOps**: em vez de rodar `kubectl apply`, você faz commit do YAML no Git e um controlador (Argo CD, Flux) aplica. A IA vira "o engenheiro que abre o PR".
> - No Nexus, a geração é um **template** preenchido pela IA, e o apply é real se houver cluster ou simulado se não houver.

---

## O que é

**Analogia: o termostato.** Você não liga e desliga o ar-condicionado a cada minuto. Você diz "quero 22 °C" e o termostato fica comparando a temperatura real com a desejada, corrigindo sozinho. O Kubernetes é o termostato; o YAML é o "22 °C".

```text
YAML (desejado: 2 réplicas) ──► API do cluster ──► controlador compara com o real
                                                     ├─ 0 pods? cria 2
                                                     ├─ 1 morreu? cria outro
                                                     └─ 2 rodando? nada a fazer
```

| Objeto | Papel | Analogia |
| --- | --- | --- |
| **Pod** | Um ou mais containers rodando juntos | Um funcionário |
| **Deployment** | Mantém N pods iguais e faz atualizações | O RH que garante 2 atendentes no turno |
| **Service** | IP/DNS estável que distribui tráfego entre os pods | O ramal da central que toca para quem estiver livre |
| **Readiness probe** | "Já posso receber cliente?" | O atendente só entra na fila depois de ligar o computador |
| **Liveness probe** | "Ainda estou vivo?" Se falhar, reinicia o container | O supervisor que manda alguém travado ir tomar um café |

### `kubectl apply` × GitOps

| | `kubectl apply` direto | GitOps (Argo CD / Flux) |
| --- | --- | --- |
| Quem aplica | Uma pessoa ou script com credencial do cluster | Um controlador **dentro** do cluster |
| Fonte da verdade | O que alguém aplicou por último | O que está no **Git** |
| Auditoria | Difícil ("quem rodou isso?") | Histórico de commits e PRs |
| Papel da IA | Executa o comando | Abre o PR com o YAML; humano revisa; controlador aplica |

> ✅ **Checkpoint**: com GitOps, a IA não precisa de credencial de produção. Ela "submete o desejo ao Git", e o resto do caminho tem revisão.

---

## Como está no projeto

### Gerar o manifesto

```python
# tools/k8s_ops.py
@tool("generate_k8s_manifest")
def generate_k8s_manifest(app_name: str, replicas: int, port: int) -> str:
    """Generates Kubernetes Deployment and Service YAML manifests on disk."""
    manifest = f"""apiVersion: apps/v1
kind: Deployment
metadata:
  name: {app_name}
spec:
  replicas: {replicas}
  ...
      containers:
      - name: {app_name}
        image: nginx:latest
        ports:
        - containerPort: {port}
        readinessProbe:
          httpGet:
            path: /
            port: {port}
---
apiVersion: v1
kind: Service
...
"""
    filename = f"{app_name}-k8s.yaml"
    with open(filename, "w", encoding="utf-8") as file:
        file.write(manifest)
    return f"✅ Kubernetes manifests for '{app_name}' successfully generated in '{filename}'."
```

Repare no **desenho**: a IA não escreve o YAML. Ela extrai do pedido os três parâmetros (`app_name`, `replicas`, `port`) e a tool preenche um template seguro. Isso troca criatividade por previsibilidade: a probe sempre está lá e a indentação nunca quebra.

| Abordagem | Vantagem | Risco |
| --- | --- | --- |
| LLM escreve o YAML inteiro | Flexível (qualquer recurso) | Indentação, campos inventados, probe esquecida |
| LLM preenche parâmetros de um template (Nexus) | Saída sempre válida | Só gera o que o template prevê |

### Aplicar (ou simular)

```python
# tools/k8s_ops.py
@tool("apply_k8s_manifest")
def apply_k8s_manifest(filename: str) -> str:
    """Simulates or executes GitOps reconciliation using 'kubectl apply'."""
    if not os.path.exists(filename):
        return f"❌ Error: The file '{filename}' was not found to apply."

    try:
        # Attempts to apply the manifest to a real cluster if available
        result = subprocess.run(
            ["kubectl", "apply", "-f", filename],
            capture_output=True,
            text=True,
            check=False
        )
        if result.returncode == 0:
            return f"✅ GitOps Sync Success: {result.stdout.strip()}"
        
        return (
            f"⚠️ GitOps Simulation: File '{filename}' is syntactically valid, "
            f"but no Kubernetes cluster was detected. The GitOps controller would reconcile this state."
        )
    except FileNotFoundError:
        return (
            f"ℹ️ Simulation Mode: 'kubectl' command line tool is not installed. "
            f"In a production system, ArgoCD or Flux would apply this manifest now."
        )
```

Três saídas, três situações: cluster disponível (apply real), `kubectl` instalado sem cluster (simulação) e `kubectl` ausente (simulação). O lab roda em qualquer máquina, e quem tem cluster vê o efeito real.

### As tarefas

```python
# labs/lab03_k8s_ops.py
architect = get_architect(tools=[generate_k8s_manifest])
sre = get_sre_agent(tools=[apply_k8s_manifest, analyze_canary_metrics])

task_design = Task(
    description="Desenhe o manifesto K8s para o app 'nexus-api' com 2 réplicas na porta 80. Use a imagem 'nginx:latest' e inclua readinessProbe.",
    expected_output="Arquivo YAML criado no disco com sintaxe Kubernetes V1 estrita.",
    agent=architect
)

task_sync = Task(
    description="Realize a reconciliação (Sync) do manifesto 'nexus-api-k8s.yaml' no cluster usando o apply_k8s_manifest.",
    expected_output="Confirmação de que o estado desejado foi enviado ao cluster.",
    agent=sre
)
```

Separação de papéis: quem **desenha** (arquiteto) não tem a tool de **aplicar**, e vice-versa. É o princípio do menor privilégio aplicado a agentes.

> ✅ **Checkpoint**: dar a cada agente só as tools do seu papel é o primeiro guardrail, antes de qualquer prompt.

---

## ⚠️ Pegadinhas

- **"Syntactically valid" é mentira piedosa.** Qualquer `returncode != 0` cai na mensagem "arquivo válido, sem cluster". Um YAML quebrado ou uma permissão negada no cluster real também recebem essa frase. Leia `result.stderr` antes de concluir.
- **`nginx:latest` em produção.** A tag `latest` muda sem aviso, e o mesmo manifesto sobe versões diferentes em dias diferentes. Fixe a versão (`nginx:1.27`) ou use digest.
- **O template ignora o pedido de imagem.** A tarefa pede `nginx:latest`, e funciona porque é o valor fixo do template. Peça outra imagem e o arquivo continua com nginx. A tool não tem parâmetro `image`.
- **Probe no caminho errado derruba tudo.** Se a app não responde em `/`, a readiness nunca fica verde e o Service fica sem pods. O [doc 04](./04-self-healing.md) mostra a regra "path `/`, porque o nginx devolve 404 em `/healthz`".

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Template de manifesto | [`tools/k8s_ops.py`](../tools/k8s_ops.py) | `generate_k8s_manifest`, `readinessProbe` |
| Apply real ou simulado | [`tools/k8s_ops.py`](../tools/k8s_ops.py) | `apply_k8s_manifest`, os 3 retornos |
| Papéis separados | [`labs/lab03_k8s_ops.py`](../labs/lab03_k8s_ops.py) | Tools do arquiteto × do SRE |
| Saída | [`nexus-api-k8s.yaml`](../nexus-api-k8s.yaml) | Deployment + Service |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · Canary: go/no-go](./02-canary-go-no-go.md)**
