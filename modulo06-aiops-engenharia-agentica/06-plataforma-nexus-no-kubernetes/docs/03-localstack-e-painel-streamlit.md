# LocalStack e painel Streamlit — nuvem simulada e a cara da plataforma

> Este doc cobre [`k8s/localstack.yml`](../k8s/localstack.yml), [`k8s/connect-test.yaml`](../k8s/connect-test.yaml), [`k8s/streamlit.yaml`](../k8s/streamlit.yaml) e o painel [`ui/app.py`](../ui/app.py). O ciclo de execução do Streamlit foi explicado no [projeto 03](../../03-aiops-preditivo-e-chatops/docs/03-chatops-com-streamlit.md#o-ciclo-do-streamlit).
>
> **Em 30 segundos**
>
> - **LocalStack** imita as APIs da AWS (S3, SQS, IAM) num container. Desenvolvimento offline, sem conta e sem fatura.
> - Dentro do cluster, os Pods acham o LocalStack pelo **nome do Service**: `http://localstack:4566`. Isso é **service discovery**.
> - O SDK da AWS (**boto3**) fala com o LocalStack só trocando o `endpoint_url`. O código é o mesmo da AWS real.
> - O painel Streamlit vira um Pod com Service `LoadBalancer`, aberto no seu navegador com `minikube service nexus-ui`.
> - O painel mostra os agentes, lista e cria buckets no LocalStack e testa HCL contra as políticas de governança.

---

## O que é

**Analogia: o simulador de voo.** O piloto treina com os mesmos botões e instrumentos do avião, mas sem decolar e sem gastar combustível. LocalStack é o simulador da AWS: mesma API, mesmos comandos, nada é cobrado e nada sai do seu computador.

```text
Minikube
 ├── Service localstack:4566 ──► Pod LocalStack (S3, SQS, IAM)
 │          ▲                ▲
 │          │ boto3          │ boto3
 ├── Pod nexus-ui (Streamlit)│
 │          ▲                │
 └── Job nexus-conn-test ────┘
            ▲
   seu navegador ── minikube service nexus-ui
```

| AWS real | LocalStack |
| --- | --- |
| Conta, cartão e IAM de verdade | Credenciais falsas (`test`/`test`) |
| `https://s3.amazonaws.com` | `http://localstack:4566` (um endpoint para todos os serviços) |
| Cada chamada pode custar | Grátis |
| Bom para produção | Bom para lab, teste e CI |

> ✅ **Checkpoint**: o agente aprende a falar com **endpoints de API**, não com caminhos locais. Trocar LocalStack por AWS real é trocar uma URL.

---

## Como está no projeto

### O LocalStack no cluster

```yaml
# k8s/localstack.yml (trecho)
apiVersion: v1
kind: Service
metadata:
  name: localstack
spec:
  selector:
    app: localstack
  ports:
  - port: 4566
    targetPort: 4566
---
      containers:
      - name: localstack
        # Usar uma versão específica estável costuma evitar o check de licença Pro
        image: localstack/localstack:3.0
        env:
        - name: SERVICES
          value: "s3,sqs,iam"
        ...
        - name: ACTIVATE_PRO
          value: "0" 
```

| Linha-chave | Por quê |
| --- | --- |
| `name: localstack` no Service | Vira o hostname `localstack` para todos os Pods do namespace |
| `localstack/localstack:3.0` | Versão fixa: a `latest` pode mudar de comportamento e pedir licença |
| `SERVICES: s3,sqs,iam` | Sobe só o necessário, gastando menos memória |

### O teste de conexão

```yaml
# k8s/connect-test.yaml (trecho)
        image: nexus-bot:v1
        # O segredo: usamos o nome do SERVICE do localstack como hostname
        command: ["python", "-c", "import boto3, os; url=os.getenv('AWS_ENDPOINT_URL'); s3=boto3.client('s3', endpoint_url=url); print(f'Conectado em {url}!', s3.list_buckets())"]
        env:
        - name: AWS_ENDPOINT_URL
          value: "http://localstack:4566"
```

Um Job de uma linha que prova três coisas: a imagem tem boto3, o DNS interno resolve `localstack` e o S3 simulado responde.

```bash
kubectl exec -it deployment/localstack -- awslocal s3 mb s3://nexus-logs
kubectl exec -it deployment/localstack -- awslocal s3 ls
```

`awslocal` é o `aws` CLI já apontado para o LocalStack.

### O painel

```python
# ui/app.py
url = os.getenv("AWS_ENDPOINT_URL", "http://localhost:4566")
# Fallback to localstack host when running inside a container, otherwise localhost
if os.getenv("RUNNING_IN_DOCKER"):
    url = "http://localstack:4566"

s3_client = boto3.client(
    "s3",
    endpoint_url=url,
    aws_access_key_id="mock_key",
    aws_secret_access_key="mock_secret",
    region_name="us-east-1"
)
```

| Aba | O que faz | Liga com |
| --- | --- | --- |
| Orchestrator Overview | Cards dos agentes especialistas e do Nexus Manager | Projetos 01–05 |
| S3 Local Storage Explorer | `list_buckets` e `create_bucket` no LocalStack | Este doc |
| OPA Governance Sandbox | Roda `validate_opa_policies` sobre o HCL colado | [Projeto 01](../../01-fundamentos-e-iac-copilot/docs/04-compliance-as-code-checkov-e-opa.md) |

```yaml
# k8s/streamlit.yaml (trecho)
spec:
  ports:
  - port: 8501
    targetPort: 8501
  type: LoadBalancer # Facilita o acesso via túnel no Minikube
...
        image: nexus-bot:v1
        command: ["streamlit", "run", "ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

A mesma imagem `nexus-bot:v1` serve ao Job e ao painel: só o `command` muda. `--server.address=0.0.0.0` é necessário para o Streamlit aceitar conexões de fora do container. O `minikube service nexus-ui` abre um túnel e o navegador.

---

## ⚠️ Pegadinhas

- **`boto3` não está no `requirements.txt`.** O painel e o `connect-test.yaml` importam `boto3`, mas ele não é declarado explicitamente. Se `import boto3` falhar no seu ambiente ou na imagem, acrescente `boto3` ao `requirements.txt`.
- **`localhost` dentro do container é o próprio container.** Rodando o painel fora do cluster, o padrão `http://localhost:4566` funciona se o LocalStack estiver exposto nessa porta. Dentro do cluster, precisa ser `http://localstack:4566`; o `streamlit.yaml` resolve isso com `AWS_ENDPOINT_URL`.
- **Credencial "mock" fixa no código.** Para o LocalStack, qualquer valor serve. O mesmo código apontado para a AWS real precisa de credenciais de verdade, vindas do ambiente, nunca do código.
- **Tool chamada fora do agente.** O sandbox chama `validate_opa_policies(code_input)` diretamente, mas o decorator `@tool` transforma a função num objeto de ferramenta do CrewAI. Se a sua versão do CrewAI não aceitar a chamada direta, use `validate_opa_policies.run(content=code_input)` ou separe a lógica numa função comum que a tool e o painel chamam.

---

## 🧪 Exercício

Feche o ciclo "o agente produz, o painel mostra", como a aula desenha:

1. No fim do `lab12_projeto_final.py`, grave o relatório no S3 do LocalStack: `boto3.client("s3", endpoint_url=os.getenv("AWS_ENDPOINT_URL")).put_object(Bucket="nexus-logs", Key="relatorio.md", Body=str(resultado))`.
2. No painel, crie uma aba que lista os objetos do bucket `nexus-logs` e mostra o conteúdo do relatório escolhido.
3. Rode o Job e atualize o painel: o relatório do agente aparece na interface.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Nuvem simulada | [`k8s/localstack.yml`](../k8s/localstack.yml) | Service `localstack`, versão 3.0, `SERVICES` |
| Teste de DNS + boto3 | [`k8s/connect-test.yaml`](../k8s/connect-test.yaml) | Hostname `localstack` |
| Painel | [`ui/app.py`](../ui/app.py) | `endpoint_url`, as 3 abas |
| Painel no cluster | [`k8s/streamlit.yaml`](../k8s/streamlit.yaml) | `LoadBalancer`, `command` do Streamlit |

---

⬅️ Anterior: [02 · Kubernetes local com Minikube](./02-kubernetes-local-com-minikube.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · LLM local com Ollama](./04-llm-local-com-ollama.md)**
