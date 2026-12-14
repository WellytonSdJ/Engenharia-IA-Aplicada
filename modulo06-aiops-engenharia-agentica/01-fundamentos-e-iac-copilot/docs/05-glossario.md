# Glossário — 01-fundamentos-e-iac-copilot

Termos de agentes já cobertos no [glossário do módulo 04, projeto 01](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/10-glossario.md) (ReAct, tool, trace) e no [projeto 02](../../../modulo04-criacao-agentes-autonomos/02-function-calling-e-tool-use/docs/07-glossario.md) (function calling) não são repetidos aqui. RAG está no [glossário do módulo 02, projeto 06](../../../modulo02-integracao-apis-llms/06-rag-neo4j-students/docs/05-glossario.md).

---

## CrewAI

| Termo | Definição |
| --- | --- |
| **CrewAI** | Framework Python de agentes organizados por papéis: agentes, tarefas e equipes. |
| **`Agent`** | LLM com `role`, `goal`, `backstory`, `tools` e `llm`. |
| **`role` / `goal` / `backstory`** | Papel, objetivo e "currículo" do agente; o CrewAI monta o prompt a partir deles. |
| **`Task`** | Unidade de trabalho: `description`, `expected_output` e o `agent` responsável. |
| **`expected_output`** | Descrição do formato e do conteúdo da entrega; diz ao agente quando parar. |
| **`Crew`** | A equipe: agentes + tarefas + processo. Executa com `kickoff()`. |
| **`Process.sequential`** | As tarefas rodam em ordem; a saída de uma vira contexto da seguinte. |
| **`Process.hierarchical`** | Um agente gerente delega as tarefas aos especialistas (projeto 05). |
| **`@tool`** | Decorator que transforma uma função em ferramenta; a docstring vira a descrição. |
| **`verbose=True`** | Imprime pensamentos, ações e observações do agente no terminal. |
| **`allow_delegation`** | Permite que o agente peça trabalho a outros agentes da crew. |
| **Fábrica de agentes** | Funções (`get_architect`, ...) que criam agentes novos com tools injetadas. |

---

## Modelos e provedores

| Termo | Definição |
| --- | --- |
| **`LLM` (CrewAI)** | Classe que configura o modelo no formato `provedor/modelo`. |
| **LiteLLM** | Biblioteca que traduz uma interface única para as APIs de dezenas de provedores. |
| **Groq** | Provedor de inferência muito rápida para modelos abertos (Llama). |
| **Llama 3.1 8B Instant** | Modelo aberto da Meta, pequeno e rápido; o `nexus_llm`. |
| **`GROQ_API_KEY`** | Variável de ambiente com a chave da Groq, lida do `.env`. |
| **`python-dotenv`** | Lê o arquivo `.env` para o ambiente do processo (`load_dotenv()`). |
| **Transformer / self-attention** | Arquitetura dos LLMs; cada token "olha" para todos os outros do contexto. |
| **Tokenização** | Quebra do texto (ou código) em pedaços que o modelo processa e cobra. |
| **AWS Bedrock** | Serviço da AWS para usar modelos de vários fornecedores dentro da conta AWS. |
| **Chain-of-Thought (CoT)** | Pedir ao modelo o raciocínio/plano antes da resposta ou ação. |
| **Few-shot** | Incluir exemplos do formato desejado no prompt. |

---

## Infraestrutura como código

| Termo | Definição |
| --- | --- |
| **IaC** | Infrastructure as Code: infraestrutura descrita em arquivos versionados. |
| **Terraform** | Ferramenta de IaC da HashiCorp; aplica arquivos `.tf` na nuvem. |
| **HCL** | HashiCorp Configuration Language, a linguagem dos arquivos `.tf`. |
| **`main.tf`** | Arquivo Terraform principal gerado pelo agente. |
| **Provider** | Plugin do Terraform para uma nuvem (`provider "aws"`). |
| **`aws_s3_bucket`** | Recurso Terraform de um bucket S3. |
| **SSE** | Server-Side Encryption: criptografia em repouso do S3 (ex.: `AES256`). |
| **Versionamento (S3)** | Guardar versões anteriores dos objetos do bucket. |
| **Public Access Block** | Configuração que impede qualquer acesso público ao bucket. |
| **Tradução semântica** | Converter um pedido de negócio em recursos técnicos. |

---

## Compliance

| Termo | Definição |
| --- | --- |
| **Compliance as code** | Regras de conformidade escritas como código e checadas automaticamente. |
| **SAST / SCA** | Análise estática de código (e de dependências) sem executá-lo. |
| **Checkov** | Scanner estático open source de IaC (Terraform, Kubernetes, ...). |
| **OPA** | Open Policy Agent: motor de políticas genérico. |
| **Rego** | Linguagem declarativa das políticas do OPA. |
| **Soberania de dados** | Regra de onde os dados podem residir (ex.: só `us-east-1`). |
| **Drift** | Diferença entre o que está no código e o que existe de fato na nuvem. |
| **Feedback loop** | Ciclo gerar → checar → corrigir até passar. |
| **`subprocess.run`** | Função Python que executa um programa externo e captura a saída. |

---

⬅️ Anterior: [04 · Compliance as code: Checkov e OPA](./04-compliance-as-code-checkov-e-opa.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: projeto 02, [Kubernetes, GitOps e troubleshooting](../../02-kubernetes-gitops-e-troubleshooting/docs/00-START-HERE.md)**
