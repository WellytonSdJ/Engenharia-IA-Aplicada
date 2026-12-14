# Kubernetes local com Minikube — subir o bot no cluster do jeito certo

> Este doc cobre [`k8s/secret.yml`](../k8s/secret.yml), [`k8s/deploy.yml`](../k8s/deploy.yml) e [`k8s/job.yaml`](../k8s/job.yaml). Pod, Deployment e Service foram explicados no [projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/01-manifestos-k8s-e-gitops.md); aqui o foco é o que muda quando o workload é um **agente de IA**.
>
> **Em 30 segundos**
>
> - **Minikube** é um cluster Kubernetes de uma máquina só, ótimo para aprender. Com o driver Docker, ele roda dentro do Docker Desktop.
> - Com `minikube docker-env`, você constrói a imagem **direto no Docker do cluster**: nada de registry. Por isso o `imagePullPolicy: Never`.
> - A chave vai num **Secret** e entra no container como variável de ambiente.
> - **Limites de recurso** (`requests`/`limits`) são obrigatórios: LLMs e agentes podem ser gulosos.
> - Um script que **termina** é um **Job**, não um Deployment. O `deploy.yml` é o contraexemplo perfeito.

---

## O que é

**Analogia: funcionário fixo × freelancer.** O Deployment é o funcionário fixo: se ele sai, o RH contrata outro na hora, para sempre. O Job é o freelancer: faz a entrega e encerra o contrato. Contratar um freelancer como fixo dá problema: ele entrega, vai embora, e o RH fica recontratando sem parar.

| | Deployment | Job |
| --- | --- | --- |
| Para quê | Processo que fica rodando (API, painel) | Tarefa que começa, termina e acaba |
| Quando o processo termina | Reinicia (`restartPolicy: Always`) | Marca `Completed` |
| No Nexus | Painel Streamlit, LocalStack, Ollama | O bot rodando o projeto final |

```text
Deployment + script que termina:  Running ─► sai com 0 ─► reinicia ─► sai ─► ... ─► CrashLoopBackOff
Job        + script que termina:  Running ─► sai com 0 ─► Completed ✅
```

> ✅ **Checkpoint**: antes de escrever o manifesto, pergunte "esse processo termina?". Se sim, é Job.

---

## Como está no projeto

### Construindo a imagem dentro do cluster

```bash
minikube start --driver=docker
eval $(minikube docker-env)       # PowerShell: & minikube -p minikube docker-env --shell powershell | Invoke-Expression
docker build -t nexus-bot:v1 .
```

O `docker-env` aponta o seu terminal para o daemon Docker **do Minikube**. A imagem nasce lá dentro, e o cluster a encontra sem baixar de lugar nenhum.

### O segredo

```yaml
# k8s/secret.yml
apiVersion: v1
kind: Secret
metadata:
  name: nexus-secrets
  labels:
    app: nexus-bot
type: Opaque
data:
  # Substitua pelo valor da sua chave Groq em base64 (ex: echo -n "gsk_..." | base64)
  GROQ_API_KEY: aW5zaXJhX3N1YV9jaGF2ZV9hcXVp
```

O valor de exemplo é só `insira_sua_chave_aqui` em base64. Gere o seu com `echo -n "gsk_..." | base64` (o `-n` evita incluir a quebra de linha na chave).

### O Job

```yaml
# k8s/job.yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: nexus-bot-run
spec:
  template:
    spec:
      containers:
      - name: nexus-bot
        image: nexus-bot:v1
        imagePullPolicy: Never
        env:
        - name: GROQ_API_KEY
          valueFrom:
            secretKeyRef:
              name: nexus-secrets
              key: GROQ_API_KEY
        - name: AWS_ENDPOINT_URL
          value: "http://localstack:4566" # A PONTE AQUI!
      restartPolicy: OnFailure # Só reinicia se der erro real, não se completar
```

| Linha-chave | Por quê |
| --- | --- |
| `kind: Job` | Roda o `CMD` da imagem (o lab12) uma vez |
| `imagePullPolicy: Never` | Usa a imagem local; não tenta baixar `nexus-bot:v1` da internet |
| `secretKeyRef` | A chave sai do Secret e vira a variável `GROQ_API_KEY`, que o `load_dotenv()`/`os.getenv` lê |
| `AWS_ENDPOINT_URL` | Aponta qualquer SDK AWS para o LocalStack (doc 03) |
| `restartPolicy: OnFailure` | Reinicia só se falhar; terminou com sucesso, acabou |

### O Deployment (e os limites)

```yaml
# k8s/deploy.yml (trecho)
        image: nexus-bot:v1
        # Crucial para o Minikube não tentar buscar a imagem na internet
        imagePullPolicy: Never 
        
        # Boas práticas de SRE: Limites de recursos
        resources:
          limits:
            memory: "512Mi"
            cpu: "500m"
          requests:
            memory: "256Mi"
            cpu: "250m"
        ...
        # Garante que o log apareça em tempo real no kubectl logs
        - name: PYTHONUNBUFFERED
          value: "1"
```

| Campo | Significado |
| --- | --- |
| `requests` | O que o cluster **reserva** para o Pod (usado para decidir em qual nó ele cabe) |
| `limits` | O teto. Memória acima disso = `OOMKilled` (o mesmo erro do [projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/03-troubleshooting-react-e-observabilidade.md#os-estados-de-pod-que-todo-sre-reconhece)) |
| `cpu: "500m"` | 500 milicores = meio núcleo |
| `PYTHONUNBUFFERED=1` | Sem buffer: o `print` aparece na hora no `kubectl logs` |

Os limites e o `PYTHONUNBUFFERED` do Deployment são boas práticas; vale copiá-los para o Job.

---

## ⚠️ Pegadinhas

- **`deploy.yml` entra em CrashLoopBackOff.** O `CMD` roda o projeto final, que termina. O Deployment reinicia o container para sempre e chama outra vez a API da Groq a cada volta, gastando cota. Use o `job.yaml`.
- **Base64 não é criptografia.** Qualquer um com acesso de leitura ao Secret decodifica a chave com `base64 -d`. E commitar o `secret.yml` com a chave real é vazar a chave. Mantenha o arquivo com placeholder e crie o Secret real com `kubectl create secret generic nexus-secrets --from-literal=GROQ_API_KEY=...`.
- **Esqueceu o `docker-env` no terminal novo?** O `docker build` vai para o Docker do host; o cluster não acha a imagem e o Pod fica em `ErrImageNeverPull`.
- **Nomes de arquivo.** Os manifestos daqui usam `.yml` em uns e `.yaml` em outros (`secret.yml`, `job.yaml`). Confira a extensão no `kubectl apply -f`.

---

## 🧪 Exercício

1. Aplique o `deploy.yml`, observe o `CrashLoopBackOff` com `kubectl get pods -w`, apague com `kubectl delete -f k8s/deploy.yml` e aplique o `job.yaml`. Explique a diferença com as suas palavras.
2. Copie o bloco `resources` e o `PYTHONUNBUFFERED` para o Job.
3. Rode os labs 07 e 09 dentro do cluster: crie um Job que sobrescreve o comando (`command: ["python", "labs/lab07_devsecops.py"]`) e resolva a falta do `data/trivy.json` (ajuste o `.dockerignore` ou use um ConfigMap montado em `/app/data`).

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Segredo | [`k8s/secret.yml`](../k8s/secret.yml) | `data.GROQ_API_KEY` em base64 |
| Tarefa única | [`k8s/job.yaml`](../k8s/job.yaml) | `kind: Job`, `restartPolicy: OnFailure` |
| Contraexemplo e limites | [`k8s/deploy.yml`](../k8s/deploy.yml) | `resources`, `PYTHONUNBUFFERED`, `imagePullPolicy: Never` |
| O que o container roda | [`Dockerfile`](../Dockerfile) | `CMD` |

---

⬅️ Anterior: [01 · Dockerizando o agente](./01-dockerizando-o-agente.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · LocalStack e painel Streamlit](./03-localstack-e-painel-streamlit.md)**
