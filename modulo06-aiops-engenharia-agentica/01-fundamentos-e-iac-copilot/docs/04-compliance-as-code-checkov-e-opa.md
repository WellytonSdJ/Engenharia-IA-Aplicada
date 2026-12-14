# Compliance as code: Checkov e OPA — quem confere o que a IA escreveu

> Este doc cobre a segunda metade do [`lab02`](../labs/lab02_iac_copilot.py) e as tools de [`security_scan.py`](../tools/security_scan.py). Antes, leia [03 · IaC Copilot](./03-iac-copilot-gerar-e-gravar-hcl.md).
>
> **Em 30 segundos**
>
> - **Compliance as code**: regras de segurança e de negócio viram programas que rodam em todo pipeline, não checklists em PDF.
> - **Checkov** é um scanner estático (SAST para IaC): procura criptografia faltando, acesso público, versionamento. No Nexus ele roda **de verdade** via `subprocess`.
> - **OPA** (Open Policy Agent) avalia regras que só a sua empresa conhece: região permitida, tamanho máximo de instância, rede aberta. No Nexus ele é **simulado** em Python.
> - A aula promete um **feedback loop** (Checkov reprova → IA corrige → repete). O código não fecha esse laço: o processo é sequencial e só reporta.
> - **Drift detection** (a nuvem divergir do código) fica como conceito.

---

## O que é

**Analogia: vistoria do Detran × regra do condomínio.** O Detran confere o que vale para **todo carro**: freio, farol, cinto. O condomínio tem regras **só dele**: "carro de visitante só na vaga 12", "nada de caminhão". Um carro pode passar no Detran e ser barrado na portaria.

| | Checkov | OPA |
| --- | --- | --- |
| Analogia | Vistoria do Detran | Regra do condomínio |
| Conhece | Boas práticas genéricas (CIS, AWS) | As políticas da **sua** empresa |
| Exemplo | "Bucket sem criptografia" | "Recursos só em `us-east-1`", "nada maior que `t3.medium`" |
| Linguagem das regras | Checks prontos (e customizáveis) | **Rego** |
| No Nexus | Binário real via `subprocess` | Função Python com `if` |

```text
main.tf ─► Auditor ─┬─► run_checkov_scan ─► checkov -f main.tf ─► PASSED / FAILED
                    └─► validate_opa_policies ─► SOBERANIA_DADOS / COST_CONTROL / NO_PUBLIC_INGRESS
                    ─► relatório de conformidade
```

> ✅ **Checkpoint**: Checkov pergunta "isso é seguro?"; OPA pergunta "isso é permitido **aqui**?". Precisa dos dois.

---

## Como está no projeto

### Checkov de verdade

```python
# tools/security_scan.py
@tool("run_checkov_scan")
def run_checkov_scan(filename: str = "main.tf") -> str:
    """Runs the Checkov static analysis security scanner on a target infrastructure file."""
    if not os.path.exists(filename):
        return f"❌ Error: File '{filename}' not found for scanning."

    try:
        # Executes Checkov CLI to scan the target file
        result = subprocess.run(
            ["checkov", "-f", filename, "--quiet", "--compact"],
            capture_output=True,
            text=True,
            check=False
        )

        # Distinguish between scan failures and tool errors
        if result.returncode != 0 and result.stderr.strip():
            return f"⚠️ Checkov execution error:\n{result.stderr.strip()}"

        if "FAILED" in result.stdout:
            return f"❌ Security Failures Detected by Checkov:\n{result.stdout.strip()}"
        
        return "✅ Checkov: No vulnerabilities detected. Infrastructure code is secure."

    except FileNotFoundError:
        return "⚠️ Error: 'checkov' command-line tool not found. Run 'pip install checkov' in the terminal."
```

| Linha-chave | Por quê |
| --- | --- |
| `subprocess.run([...], capture_output=True)` | A tool é um **adaptador**: chama um programa de verdade e devolve a saída em texto para o LLM |
| `--quiet --compact` | Só as falhas, sem o código de cada uma: menos tokens no contexto do agente |
| `check=False` | O Checkov sai com código ≠ 0 quando **acha** problemas; isso não é exceção |
| `except FileNotFoundError` | Sem o binário, a tool explica o que fazer em vez de derrubar o agente |

Toda tool que chama um binário segue esse molde: **rodar, capturar, traduzir o resultado em uma frase que o modelo entende**.

### OPA simulado

```python
# tools/security_scan.py
@tool("validate_opa_policies")
def validate_opa_policies(content: str) -> str:
    """
    Simulates the Open Policy Agent (OPA) policy decision engine.
    Validates custom corporate governance rules not checked by generic scanners.
    """
    content_lower = content.lower()

    # 1. Geographic compliance policy
    if "us-east-1" not in content_lower:
        return "❌ OPA REJECTED: Violation of rule 'SOBERANIA_DADOS'. Nexus resources must reside in us-east-1."

    # 2. Cost control policy
    if "t3.large" in content_lower:
        return "❌ OPA REJECTED: Violation of rule 'COST_CONTROL'. Large instance sizes require manual finance approval."

    # 3. Network boundary policy
    if "0.0.0.0/0" in content:
        return "❌ OPA REJECTED: Violation of rule 'NO_PUBLIC_INGRESS'. Open ingress CIDR ranges are strictly forbidden."

    return "✅ OPA PASSED: Infrastructure code complies with Nexus governance policies."
```

As três regras são as clássicas de governança: **soberania de dados**, **controle de custo** e **perímetro de rede**. Em OPA real, a mesma ideia ficaria em Rego, avaliando o plano do Terraform em JSON:

```rego
# exemplo ilustrativo em Rego (não está no projeto)
package nexus.terraform

deny contains msg if {
  some r in input.resource_changes
  r.change.after.instance_type == "t3.large"
  msg := sprintf("COST_CONTROL: %s usa t3.large", [r.address])
}
```

### A tarefa do auditor

```python
# labs/lab02_iac_copilot.py
auditor = get_auditor(tools=[run_checkov_scan, validate_opa_policies])

task_auditar = Task(
    description="Valide o 'main.tf' usando o run_checkov_scan e o validate_opa_policies. Se houver erro, o arquiteto deve corrigir.",
    expected_output="Relatório de conformidade final.",
    agent=auditor
)

nexus_pipeline = Crew(
    agents=[architect, auditor],
    tasks=[task_gerar, task_auditar],
    process=Process.sequential,
    verbose=True
)
```

---

## O desenho ideal × o que foi feito: o feedback loop

A aula desenha um laço: o Checkov reprova, a IA lê o log, refatora e roda de novo até passar.

```text
ideal:   gerar ─► scan ─► FAILED? ─sim─► corrigir ─► scan ─► ... ─► PASSED ─► entregar
feito:   gerar ─► scan ─► relatório (fim)
```

"Se houver erro, o arquiteto deve corrigir" está só no texto da tarefa. Com `Process.sequential`, a tarefa 2 é a última: ninguém devolve o trabalho para o arquiteto. O auditor também não tem `allow_delegation=True` nem a tool `write_file`, então não consegue nem pedir a correção nem corrigir sozinho.

> ✅ **Checkpoint**: escrever "corrija se falhar" no prompt não cria um laço. Laço é **estrutura**: delegação, um loop em Python ou um processo que volte.

---

## ⚠️ Pegadinhas

- **Regra por substring não é política.** `"t3.large" in content` bloqueia `t3.large`, mas deixa passar `t3.xlarge` e `m5.4xlarge`, que são maiores. E `"us-east-1"` num **comentário** satisfaz a regra de região. Política de verdade avalia a estrutura (o plano do Terraform), não o texto.
- **Checkov ausente vira "aviso", não falha.** Sem o binário, a tool devolve um aviso e o agente pode escrever um relatório "aprovado" mesmo assim. Num pipeline, ausência do scanner deve **reprovar**.
- **Versão fixada de propósito.** O `requirements.txt` pede `checkov<3.0.0`. Atualizar muda os IDs e as saídas dos checks; reveja a tool se for subir a versão.
- **O auditor é um LLM.** Ele lê a saída do Checkov e a resume. Um resumo pode omitir uma falha. Para decisão de bloqueio, use o **código de saída** do scanner, não a interpretação do modelo.

---

## 🧪 Exercício

1. **Feche o laço.** Faça um loop em Python: roda a crew, chama `run_checkov_scan` direto e, se vier `FAILED`, cria uma nova tarefa para o arquiteto com o log do Checkov na `description`. Limite a 3 tentativas.
2. **OPA de verdade.** Instale o `opa`, escreva as três regras em Rego e troque o corpo de `validate_opa_policies` por `subprocess.run(["opa", "eval", ...])` sobre o `terraform show -json` do plano.
3. **Drift detection.** Desenhe (no papel) um agente que roda `terraform plan` todo dia e, quando o plano não está vazio (alguém mexeu no console), abre um alerta explicando a diferença. Qual tool ele precisaria? Quem aprova a correção?

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Scanner real | [`tools/security_scan.py`](../tools/security_scan.py) | `run_checkov_scan`, `subprocess.run`, tratamento de erros |
| Políticas de negócio | [`tools/security_scan.py`](../tools/security_scan.py) | `validate_opa_policies`, as 3 regras |
| Pipeline sequencial | [`labs/lab02_iac_copilot.py`](../labs/lab02_iac_copilot.py) | `task_auditar`, `Process.sequential` |
| Versão do scanner | [`requirements.txt`](../requirements.txt) | `checkov<3.0.0` |

---

⬅️ Anterior: [03 · IaC Copilot: gerar e gravar HCL](./03-iac-copilot-gerar-e-gravar-hcl.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [05 · Glossário](./05-glossario.md)**
