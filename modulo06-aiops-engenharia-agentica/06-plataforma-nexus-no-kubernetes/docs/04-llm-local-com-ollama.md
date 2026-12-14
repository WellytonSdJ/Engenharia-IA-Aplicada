# LLM local com Ollama — soberania digital e fim do rate limit

> Este doc cobre [`k8s/ollama.yaml`](../k8s/ollama.yaml) e a troca de modelo em [`core/llm_config.py`](../core/llm_config.py). O `LLM` central foi apresentado no [projeto 01](../../01-fundamentos-e-iac-copilot/docs/01-crewai-agentes-tarefas-e-crews.md#1-o-llm-central).
>
> **Em 30 segundos**
>
> - APIs externas têm **limites** de tokens e requisições por minuto (TPM/RPM). A orquestração hierárquica do projeto 05 bate nesses limites rápido.
> - **Ollama** roda modelos abertos (Llama 3.1 8B, por exemplo) como um serviço HTTP local, na porta 11434.
> - Dentro do cluster, os agentes acessam `http://ollama:11434` pelo service discovery, como o LocalStack.
> - **Soberania digital**: prompts e dados (logs, scans, inventário) nunca saem do cluster.
> - O código do Nexus ainda aponta para a Groq. Trocar para o Ollama é mudar o `LLM` central, e isso fica de exercício.

---

## O que é

**Analogia: cozinhar em casa × pedir delivery.** O delivery (API externa) é prático, mas tem horário, taxa, limite de pedidos e o restaurante sabe o que você come. Cozinhar em casa (modelo local) exige fogão (RAM, CPU) e o prato pode ser mais simples, mas não tem fila e ninguém de fora vê a sua comida.

| | API externa (Groq) | Ollama no cluster |
| --- | --- | --- |
| Limite de uso | TPM/RPM do plano | A capacidade do seu hardware |
| Custo | Por token | Hardware e energia |
| Privacidade | Os dados vão para o provedor | Os dados ficam no cluster |
| Qualidade/velocidade | Modelos grandes, rápidos | Limitado ao que cabe na sua máquina |
| Funciona offline | Não | Sim, depois de baixar o modelo |

```text
Agentes (CrewAI) ──► nexus_llm ──┬──► groq/llama-3.1-8b-instant   (hoje)
                                 └──► ollama/llama3.1 @ http://ollama:11434   (exercício)
```

> ✅ **Checkpoint**: com o `LLM` centralizado num arquivo só, trocar de "delivery" para "cozinha própria" é mudar uma configuração, não reescrever os agentes.

---

## Como está no projeto

```yaml
# k8s/ollama.yaml
apiVersion: v1
kind: Service
metadata:
  name: ollama
spec:
  selector:
    app: ollama
  ports:
  - port: 11434
    targetPort: 11434
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ollama
spec:
  ...
      containers:
      - name: ollama
        image: ollama/ollama:latest
        ports:
        - containerPort: 11434
        resources:
          requests: # O mínimo reservado para o Pod (LLMs precisam de mais RAM)
            memory: "1536Mi"
            cpu: "500m"
          limits: # O máximo que ele pode usar
            memory: "2Gi"
            cpu: "1"
```

```bash
kubectl apply -f k8s/ollama.yaml
kubectl exec -it deployment/ollama -- ollama pull llama3.1           # baixa o modelo para dentro do Pod
kubectl exec -it deployment/nexus-ui -- curl http://ollama:11434/api/tags   # outro Pod enxerga o Ollama?
```

| Peça | Papel |
| --- | --- |
| Service `ollama:11434` | O endereço interno que os agentes usam |
| `ollama pull` / `ollama run` | Baixa o modelo (e `run` abre um chat para testar) |
| `GET /api/tags` | Lista os modelos baixados: o "health check" mais simples |
| `requests` / `limits` | Memória reservada e o teto. Para LLM, é a configuração mais importante do arquivo |

### Apontando o CrewAI para o Ollama

O CrewAI usa o formato `provedor/modelo` (via LiteLLM), e o `LLM` aceita um `base_url`. A troca fica toda em `core/llm_config.py`:

```python
# exemplo de exercício (core/llm_config.py hoje usa a Groq)
nexus_llm = LLM(
    model="ollama/llama3.1",
    base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
    temperature=0.2
)
```

Fora do cluster, rode `ollama serve` na sua máquina e use `OLLAMA_BASE_URL=http://localhost:11434`.

---

## ⚠️ Pegadinhas

- **2 GiB não cabem um modelo de 8B.** O `llama3.1` (8B, quantizado) ocupa quase 5 GB só de pesos. Com `limits.memory: 2Gi`, o Pod tende a ser morto com `OOMKilled` ao carregar o modelo. Aumente o limite (e a memória do Minikube: `minikube start --memory=8192`) ou use um modelo menor (ex.: `llama3.2:1b`).
- **Chave `limits` duplicada.** É fácil escrever dois blocos `limits` seguidos querendo dizer "mínimo" e "máximo". Em YAML, chave repetida ou dá erro ou faz o segundo bloco apagar o primeiro. O mínimo reservado se chama `requests`, e é por isso que o manifesto tem `requests` + `limits`.
- **O modelo some quando o Pod reinicia.** Não há volume: o `pull` fica no sistema de arquivos efêmero do container. Monte um PersistentVolumeClaim em `/root/.ollama` para não baixar tudo de novo.
- **Modelo local menor = agente mais confuso.** Um 1B ou 3B erra muito mais o formato de chamada de tool que o 8B na Groq. Teste os labs simples (01, 05) antes do hierárquico (12).

---

## 🧪 Exercício

1. Faça o `nexus_llm` ler o provedor do ambiente: `NEXUS_LLM_MODEL` (padrão `groq/llama-3.1-8b-instant`) e `OLLAMA_BASE_URL` opcional. Rode o lab01 com Groq e depois com Ollama, sem mudar código.
2. Passe essas variáveis no `job.yaml` e rode o projeto final 100% dentro do cluster.
3. Compare: tempo total, qualidade do relatório e quantas vezes o agente errou a chamada de tool.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Ollama no cluster | [`k8s/ollama.yaml`](../k8s/ollama.yaml) | Service `ollama`, porta 11434, `requests`/`limits` |
| Onde trocar o modelo | [`core/llm_config.py`](../core/llm_config.py) | `LLM(model=...)` |
| Quem consome o LLM | [`core/agents.py`](../core/agents.py) | `llm=nexus_llm` em todas as fábricas |

---

⬅️ Anterior: [03 · LocalStack e painel Streamlit](./03-localstack-e-painel-streamlit.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [05 · Glossário](./05-glossario.md)**
