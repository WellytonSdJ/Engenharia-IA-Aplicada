# IaC Copilot: gerar e gravar HCL — do pedido de negócio ao `main.tf`

> Este doc cobre a primeira metade do [`lab02`](../labs/lab02_iac_copilot.py) e a tool [`write_file`](../tools/file_writer.py). Antes, leia [01 · CrewAI](./01-crewai-agentes-tarefas-e-crews.md).
>
> **Em 30 segundos**
>
> - **IaC** (Infrastructure as Code): a infraestrutura é descrita em arquivos versionados. Terraform usa a linguagem **HCL**.
> - O agente arquiteto faz **tradução semântica**: "bucket seguro para dados" vira `resource "aws_s3_bucket"` com criptografia e versionamento.
> - Gerar texto não basta: a tool `write_file` é a **ponte** entre a resposta do modelo e o sistema de arquivos.
> - A tool limpa as cercas de Markdown (` ```hcl `) que o modelo adora colocar.
> - O `main.tf` gerado funciona como exemplo, mas usa uma sintaxe antiga do provider AWS. A IA reproduz o que mais viu no treino.

---

## O que é

**Analogia: o tradutor juramentado que também protocola.** Um tradutor comum devolve o texto traduzido no e-mail. Um tradutor juramentado traduz **e** registra o documento no cartório. Sem o registro, a tradução não vale nada para o processo. O LLM é o tradutor; a `write_file` é o protocolo no cartório.

```text
"bucket S3 seguro chamado nexus-apollo-data em us-east-1"
        │  Arquiteto (LLM): tradução semântica
        ▼
resource "aws_s3_bucket" "nexus-apollo-data" { ... }      ← só texto na resposta
        │  tool write_file(content, filename="main.tf")
        ▼
./main.tf no disco                                        ← agora o terraform enxerga
```

| Gerar texto | Manipular o sistema de arquivos |
| --- | --- |
| A resposta fica no log | O arquivo existe e pode ser versionado, escaneado, aplicado |
| Você copia e cola | O pipeline segue sozinho |
| Erro de cópia é seu | Erro de escrita é da tool (e dá para testar) |

> ✅ **Checkpoint**: o agente só "faz" algo no mundo através de tools. Sem `write_file`, o IaC Copilot seria um gerador de texto bonito.

---

## Como está no projeto

### A tool de escrita

```python
# tools/file_writer.py
@tool("write_file")
def write_file(content: str, filename: str = "main.tf") -> str:
    """Saves the generated code to a physical file on disk."""
    with open(filename, "w", encoding="utf-8") as file:
        file.write(content.replace("```hcl", "").replace("```", "").strip())
    return f"✅ File '{filename}' saved successfully."
```

| Linha-chave | Por quê |
| --- | --- |
| `filename: str = "main.tf"` | Valor padrão: se o modelo esquecer o nome, sai `main.tf` |
| `.replace("```hcl", "").replace("```", "")` | O modelo costuma embrulhar código em Markdown. Sem limpar, o Terraform recebe crases e quebra |
| `return "✅ File ... saved"` | A **observação** que volta para o agente. Ela confirma o sucesso para ele seguir adiante |
| `open(filename, "w")` relativo | O arquivo é criado no **diretório de onde você rodou** o script, não em `labs/` |

### A tarefa do arquiteto

```python
# labs/lab02_iac_copilot.py
architect = get_architect(tools=[write_file])

task_gerar = Task(
    description="Gere um arquivo 'main.tf' para um bucket S3 seguro chamado 'nexus-apollo-data'. Região deve ser us-east-1.",
    expected_output="Arquivo main.tf gerado com sucesso.",
    agent=architect
)
```

O `expected_output` é "arquivo gerado", não "código HCL". Isso empurra o agente a **usar a tool** em vez de só responder com o código.

### O que saiu

```hcl
# main.tf (exemplo de saída do lab02)
provider "aws" {
  region = "us-east-1"
}

resource "aws_s3_bucket" "nexus-apollo-data" {
  bucket = "nexus-apollo-data"
  acl    = "private"

  versioning {
    enabled = true
  }
  server_side_encryption_configuration {
    rule {
      apply_server_side_encryption_by_default {
        sse_algorithm = "AES256"
      }
    }
  }
}
```

O agente entendeu "seguro": bucket privado, versionado e com criptografia em repouso (SSE). Mas repare: `acl`, `versioning` e `server_side_encryption_configuration` **dentro** do `aws_s3_bucket` é o estilo antigo. Desde a versão 4 do provider AWS, cada um virou um recurso separado (`aws_s3_bucket_versioning`, `aws_s3_bucket_server_side_encryption_configuration`, ...). O modelo reproduz o que mais viu no treino.

> ✅ **Checkpoint**: código gerado por IA é um **rascunho plausível**, não a verdade. Por isso o próximo doc existe.

---

## ⚠️ Pegadinhas

- **Rodar de outra pasta.** `python labs/lab02_iac_copilot.py` da raiz grava `./main.tf` na raiz. Rodar de dentro de `labs/` grava em `labs/main.tf`, e o auditor procura no lugar errado.
- **A tool sobrescreve sem perguntar.** `open(..., "w")` apaga o `main.tf` anterior. Num repositório real, prefira gerar em um branch ou em arquivo temporário e revisar o diff.
- **`filename` vem do modelo.** Nada impede o agente de pedir `filename="../../.bashrc"`. Restrinja a escrita a uma pasta e valide o caminho (o mesmo risco aparece no [projeto 05](../../05-runbooks-guardrails-e-orquestracao/docs/01-rag-de-runbooks-e-post-mortem.md#️-pegadinhas)).
- **Sintaxe desatualizada passa batido.** `terraform validate` com o provider atual pode reclamar dos blocos inline. Rode-o no pipeline também.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Ponte texto → arquivo | [`tools/file_writer.py`](../tools/file_writer.py) | Limpeza das cercas, retorno para o agente |
| Tarefa de geração | [`labs/lab02_iac_copilot.py`](../labs/lab02_iac_copilot.py) | `task_gerar`, `expected_output` |
| Saída de exemplo | [`main.tf`](../main.tf) | SSE, versionamento, blocos inline antigos |

---

⬅️ Anterior: [02 · RAG e prompting para infraestrutura](./02-rag-e-prompting-para-infra.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · Compliance as code: Checkov e OPA](./04-compliance-as-code-checkov-e-opa.md)**
